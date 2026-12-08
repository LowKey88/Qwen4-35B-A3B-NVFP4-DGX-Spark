#!/usr/bin/env bash
# Start Qwen4-35B-A3B-NVFP4 on one NVIDIA DGX Spark (GB10 / SM121) with vLLM.
# Override any setting with env vars, e.g.  PORT=8000 MAX_MODEL_LEN=262144 ./start.sh
set -euo pipefail

IMAGE="${IMAGE:-vllm/vllm-openai:qwen4-arm64-cu132}"   # mutable tag; pin with IMAGE=vllm/vllm-openai@sha256:... (README: Tested versions)
MODEL_ID="${MODEL_ID:-HisyamN/Qwen4-35B-A3B-NVFP4}"
MODEL_REV="${MODEL_REV:-}"                           # optional checkpoint revision for the first download
MODEL_DIR="${MODEL_DIR:-$HOME/models/HisyamN-Qwen4-35B-A3B-NVFP4}"
NAME="${NAME:-qwen4}"
PORT="${PORT:-8888}"
SERVED_NAME="${SERVED_NAME:-qwen4-35b-a3b}"
GPU_UTIL="${GPU_UTIL:-0.72}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-8192}"     # prefill chunk size; 8192 = +17-24% cold prefill over default 2048
MTP_TOKENS="${MTP_TOKENS:-2}"                        # 0 disables --speculative-config
MTP_DYNAMIC="${MTP_DYNAMIC:-1}"                      # 1 = K=MTP_TOKENS for 1-4 streams, K=1 for 5-MAX_NUM_SEQS (+8-9% at x16)
ASYNC_DEPTH="${ASYNC_DEPTH:-3}"                      # steps in flight; 3 = +24% aggregate at 8 streams
CACHE_DIR="${CACHE_DIR:-$HOME/.cache/qwen4-vllm}"    # keeps FlashInfer JIT + autotune across restarts
ENGRAM_OFFLOAD="${ENGRAM_OFFLOAD:-gpu}"              # gpu = resident in GPU pool (3.13M KV); cpu = host RAM; disk = SSD
ENGRAM_DISK="${ENGRAM_DISK:-0}"                      # legacy alias: 1 forces ENGRAM_OFFLOAD=disk
BLOCK_CJK="${BLOCK_CJK:-0}"                          # 1 = never emit Chinese/Japanese/Korean characters (extras/cjk_block.py)
PIN_PCORES="${PIN_PCORES:-1}"                        # 1 = pin container to GB10's 10 Cortex-X925 P-cores (33-56% lower TTFT, +3-4% decode); idea: picom-codenv
CPUSET_CPUS="${CPUSET_CPUS:-5-9,15-19}"              # GB10 P-core IDs (applied only when PIN_PCORES=1 and nproc >= 20)
API_KEY="${VLLM_API_KEY:-}"                          # optional; set to require a Bearer key
SKIP_MEM_CHECK="${SKIP_MEM_CHECK:-0}"                # 1 = skip the free-memory and swap warnings
MEMINFO="${MEMINFO:-/proc/meminfo}"

# Resolve legacy aliases and validate options before checking memory / starting.
[ "$ENGRAM_DISK" = 1 ] && ENGRAM_OFFLOAD="disk"

if [ -z "${DRAFT_HEAD_QUANT+x}" ]; then
  if [ "${DRAFT_HEAD_FP8:-}" = 0 ]; then
    DRAFT_HEAD_QUANT="none"
  elif [ "${DRAFT_HEAD_FP8:-}" = 1 ]; then
    DRAFT_HEAD_QUANT="fp8"
  else
    DRAFT_HEAD_QUANT="nvfp4"                         # nvfp4 (default), fp8, or none (BF16); idea: prestonlogan/Qwen4-35B-Single-DGX-Spark
  fi
fi

ENGRAM_ARGS=()
case "$ENGRAM_OFFLOAD" in
  gpu)  ENGRAM_ARGS=(--engram-config '{"cpu_offload":false}') ;;
  cpu)  ENGRAM_ARGS=() ;;
  disk) ENGRAM_ARGS=(--engram-config '{"disk_offload":true}') ;;
  *) echo "Invalid ENGRAM_OFFLOAD='$ENGRAM_OFFLOAD' (expected: gpu, cpu, or disk)" >&2; exit 1 ;;
esac

case "$DRAFT_HEAD_QUANT" in
  nvfp4|fp8) DH=",\"draft_lm_head_quantization\":\"$DRAFT_HEAD_QUANT\"" ;;
  none|"")   DH="" ;;
  *) echo "Invalid DRAFT_HEAD_QUANT='$DRAFT_HEAD_QUANT' (expected: nvfp4, fp8, or none)" >&2; exit 1 ;;
esac

SPEC_ARGS=()
if [ "$MTP_TOKENS" -gt 0 ]; then
  DYN=""
  if [ "$MTP_DYNAMIC" = 1 ] && [ "$MAX_NUM_SEQS" -ge 5 ] && [ "$MTP_TOKENS" -ge 2 ]; then
    DYN=",\"num_speculative_tokens_per_batch_size\":[[1,4,$MTP_TOKENS],[5,$MAX_NUM_SEQS,1]]"
  fi
  SPEC_ARGS=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP_TOKENS,\"index_share_for_mtp_iteration\":true$DH$DYN}")
fi

# Warnings only: nothing here stops the start.
mem_check() {
  [ "$SKIP_MEM_CHECK" = 1 ] && return 0
  [ -r "$MEMINFO" ] || return 0
  local total avail swap extra need
  total=$(awk '/^MemTotal:/{print int($2/1048576)}' "$MEMINFO")
  avail=$(awk '/^MemAvailable:/{print int($2/1048576)}' "$MEMINFO")
  swap=$(awk '/^SwapTotal:/{t=$2} /^SwapFree:/{f=$2} END{print int((t-f)/1048576)}' "$MEMINFO")
  extra=4
  [ "$ENGRAM_OFFLOAD" = "cpu" ] && extra=24          # 20.5 GiB Engram table sits in host RAM outside GPU_UTIL pool
  need=$(awk -v t="$total" -v u="$GPU_UTIL" -v e="$extra" 'BEGIN{print int(t*u)+e}')
  if [ "${avail:-0}" -lt "${need:-0}" ]; then
    echo "WARNING: ${avail} GiB of memory is available, but GPU_UTIL=$GPU_UTIL (ENGRAM_OFFLOAD=$ENGRAM_OFFLOAD) needs about ${need} GiB." >&2
    echo "         Another model may still be loaded: nvidia-smi --query-compute-apps=pid,used_memory --format=csv" >&2
  fi
  if [ "${swap:-0}" -ge 1 ]; then
    echo "NOTE: ${swap} GiB of swap is in use. That made decode and prefill slower here; to clear it first:" >&2
    echo "      sync; echo 3 | sudo tee /proc/sys/vm/drop_caches; sudo swapoff -a && sudo swapon -a" >&2
  fi
}

if [ ! -f "$MODEL_DIR/config.json" ]; then
  echo "Downloading $MODEL_ID to $MODEL_DIR (~41.3 GiB) ..."
  REV_ARGS=(); [ -n "$MODEL_REV" ] && REV_ARGS=(--revision "$MODEL_REV")
  if command -v hf >/dev/null 2>&1; then
    hf download "$MODEL_ID" ${REV_ARGS[@]+"${REV_ARGS[@]}"} --local-dir "$MODEL_DIR"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "$MODEL_ID" ${REV_ARGS[@]+"${REV_ARGS[@]}"} --local-dir "$MODEL_DIR"
  else
    echo "Install the Hugging Face CLI first: pip install -U huggingface_hub" >&2
    exit 1
  fi
fi

mkdir -p "$CACHE_DIR"
if docker rm -f "$NAME" >/dev/null 2>&1; then sleep 3; fi   # let the old container's memory return before checking
mem_check
[ -n "$API_KEY" ] || echo "WARNING: VLLM_API_KEY is empty. The API on 0.0.0.0:$PORT will accept requests from anyone who can reach this host." >&2

KEY_ENV=()
CPUSET_ARGS=()
if [ "$PIN_PCORES" = 1 ] && [ "$(nproc 2>/dev/null || echo 0)" -ge 20 ]; then
  CPUSET_ARGS=(--cpuset-cpus="$CPUSET_CPUS")
fi
CJK_ARGS=(); CJK_MOUNT=()
if [ "$BLOCK_CJK" = 1 ]; then
  CJK_MOUNT=(-v "$(cd "$(dirname "$0")" && pwd)/extras:/opt/extras:ro" -e PYTHONPATH=/opt/extras)
  CJK_ARGS=(--logits-processors cjk_block:CJKBlock)
fi
[ -n "$API_KEY" ] && KEY_ENV=(-e "VLLM_API_KEY=$API_KEY")

docker run -d --name "$NAME" --gpus all ${CPUSET_ARGS[@]+"${CPUSET_ARGS[@]}"} --ipc=host --network host --restart unless-stopped \
  --log-opt max-size=50m --log-opt max-file=3 \
  -v "$MODEL_DIR":/models/qwen4:ro -v "$CACHE_DIR":/root/.cache \
  -e VLLM_USE_RUST_FRONTEND=1 ${KEY_ENV[@]+"${KEY_ENV[@]}"} ${CJK_MOUNT[@]+"${CJK_MOUNT[@]}"} \
  "$IMAGE" /models/qwen4 \
  --served-model-name "$SERVED_NAME" --host 0.0.0.0 --port "$PORT" \
  --trust-remote-code --enable-prefix-caching --enable-prompt-tokens-details --tensor-parallel-size 1 \
  --gpu-memory-utilization "$GPU_UTIL" --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS" \
  --max-num-batched-tokens "$MAX_BATCHED_TOKENS" --async-scheduling-depth "$ASYNC_DEPTH" \
  --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  ${CJK_ARGS[@]+"${CJK_ARGS[@]}"} ${ENGRAM_ARGS[@]+"${ENGRAM_ARGS[@]}"} ${SPEC_ARGS[@]+"${SPEC_ARGS[@]}"} \
  >/dev/null

echo "Container $NAME started. Waiting for the API on :$PORT (first start ~5 min, later ~3 min) ..."
AUTH=(); [ -n "$API_KEY" ] && AUTH=(-H "Authorization: Bearer $API_KEY")
for _ in $(seq 1 90); do
  sleep 10
  if curl -sf -m 3 ${AUTH[@]+"${AUTH[@]}"} "http://127.0.0.1:$PORT/v1/models" >/dev/null; then
    echo "Ready: http://$(hostname -I | awk '{print $1}'):$PORT/v1  (model: $SERVED_NAME)"
    exit 0
  fi
  if [ "$(docker inspect -f '{{.RestartCount}}' "$NAME" 2>/dev/null || echo 0)" != 0 ]; then
    echo "Engine failed to start. Last 25 log lines:" >&2
    docker logs --tail 25 "$NAME" >&2 || true
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    exit 1
  fi
done
echo "Timed out waiting. Check: docker logs -f $NAME" >&2; exit 1
