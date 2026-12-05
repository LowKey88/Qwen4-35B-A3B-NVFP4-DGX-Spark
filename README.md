# Qwen4-35B-A3B-NVFP4 — single DGX Spark

[![GPU: GB10 / SM121](https://img.shields.io/badge/GPU-GB10%20%2F%20SM121-76B900)](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)
[![Model](https://img.shields.io/badge/model-Qwen4--35B--A3B--NVFP4-informational)](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4)
[![vLLM](https://img.shields.io/badge/vLLM-qwen4--arm64--cu132-5B8DEF)](https://hub.docker.com/r/vllm/vllm-openai/tags?name=qwen4)
[![License](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

A tested vLLM recipe for **Qwen4-35B-A3B** on **one NVIDIA DGX Spark (GB10)**: NVFP4 MoE experts, MXFP8 attention, FP8 KV cache, MTP speculative decoding, 256K context, tool calling and vision.

Measured on day one of the Qwen4 release (4 Dec 2026). Going from the official FP8 checkpoint to the NVFP4 checkpoint with 2 MTP draft tokens took single-stream decode from **27 → 47–53 tok/s**, and an FP8 draft head then took it to **~66 tok/s (code ~76)** on the same box.

[![Demo: real-time chat and coding answers from the running server](demo.gif)](demo.mp4)

*Real time, not sped up. Full 30 s demo with sound: [`demo.mp4`](demo.mp4).*

---

## Key features

| Feature | Detail |
|---|---|
| **Model** | [`local-inference-lab/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4) (ModelOpt mixed precision, 42.5 GiB) |
| **Base model** | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B): 35B MoE, 3B active, +20B n-gram (PLE) table, +2B MTP, 1M native context |
| **Docker image** | `vllm/vllm-openai:qwen4-arm64-cu132` (official, no custom build; tested digest under [Tested versions](#tested-versions)) |
| **Routed experts** | NVFP4 (W4A4, group 16), MoE backend `auto` |
| **Attention / DeltaNet** | MXFP8 |
| **KV cache** | FP8 (`--kv-cache-dtype fp8`, indexer KV FP8) |
| **Speculative decoding** | MTP, **2** draft tokens, FP8 draft LM head |
| **Context window** | 262,144 tokens (1.65M KV tokens total, ~6 full-length requests) |
| **API** | OpenAI-compatible `/v1/chat/completions`, `/v1/models` |
| **Tool use** | `qwen4` tool-call parser, auto tool choice |
| **Reasoning** | `qwen4` reasoning parser, `reasoning_effort` none / low / high / xhigh (`medium` is rejected, see Notes) |
| **Vision** | Image input |
| **Hardware** | ARM64 / SM121, NVIDIA DGX Spark (128 GB unified memory) |

---

## Benchmark

One DGX Spark, port `8888`, **500** completion tokens, thinking off, concurrency **1 / 2 / 3 / 4 / 6 / 8** (`bench_decode.py`).

![Decode benchmark: Qwen4-35B-A3B-NVFP4 on one DGX Spark, current recipe with FP8 draft head](benchmark.png)

Current default (`start.sh` as shipped: NVFP4, MTP 2, FP8 draft head, async depth 3). The chart and this table are the same run:

| Load | TTFT | Aggregate (tok/s) | Per-stream (tok/s) |
|:---:|---:|---:|---:|
| ×1 | 110 ms | **65.2** | 66.2 |
| ×2 | 220 ms | **101.3** | 55.0 |
| ×3 | 202 ms | **132.7** | 46.1 |
| ×4 | 202 ms | **164.6** | 43.2 |
| ×6 | 232 ms | **211.5** | 37.1 |
| ×8 | 366 ms | **253.2** | 33.4 |

Numbers move ±10–15% between runs because MTP acceptance depends on the text.

### Tuning history

Each step below was measured on the same Spark. They are kept so you can see what each setting is worth.

**1. NVFP4 + MTP 2** (BF16 draft head, default scheduling):

| Load | TTFT | Aggregate (tok/s) | Per-stream (tok/s) |
|:---:|---:|---:|---:|
| ×1 | 112 ms | **52.4** | 53.0 |
| ×2 | 211 ms | **71.2** | 37.1 |
| ×3 | 205 ms | **91.7** | 32.1 |
| ×4 | 338 ms | **148.7** | 39.1 |
| ×6 | 238 ms | **203.2** | 35.1 |
| ×8 | 330 ms | **196.1** | 26.0 |

**2. `--async-scheduling-depth 3`** (`ASYNC_DEPTH=3`):

| Load | TTFT | Aggregate (tok/s) | Per-stream (tok/s) |
|:---:|---:|---:|---:|
| ×1 | 111 ms | **53.0** | 53.6 |
| ×4 | 263 ms | **153.1** | 40.2 |
| ×8 | 257 ms | **242.4** (+24%) | 31.2 |

Single-stream speed is unchanged; the gain is at higher concurrency, where the GPU no longer waits for the scheduler between steps.

**3. FP8 copy of the MTP draft LM head** (`draft_lm_head_quantization: fp8`, `DRAFT_HEAD_FP8=1`; idea from [prestonlogan](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark)): ×1 53.0 → **65.2** (+23%), ×8 242.4 → **253.2**. This is the table at the top.

Same-session A/B on the same server, MTP 2: draft head BF16 → FP8 took prose ×1 from 52.4 to 66.4 tok/s and a live coding answer from ~62 to ~78 tok/s, with mean acceptance length unchanged (2.37 → 2.41). The draft head is a full-vocabulary matmul run on every draft step; halving its bytes is what the speed comes from. Speculative decoding checks every drafted token against the unchanged target model, so output quality does not depend on the draft head. MTP 3 with the FP8 head was slower (×1 59, code ~74). Cold prefill is unchanged (~5,600 tok/s at 9K).

### Code generation

Five coding prompts (Python, Bash, TypeScript, Go, refactor), 600 tokens each, temperature 0.2, single stream (`bench_code.py`):

| Workload | BF16 draft head (tok/s) | FP8 draft head, default (tok/s) |
|---|---:|---:|
| Prose (English) | ~52 | ~66 |
| **Code** | ~65 (64.3–65.8) | **~76** (median 76.3, range 57–84) |

Code is more predictable, so the MTP drafter is right far more often. Measured with the BF16 head: mean acceptance ~2.5 tokens/step for code vs ~1.8–1.9 for prose (per-position ~0.93 / ~0.55 vs ~0.65 / ~0.20). The FP8-head run was taken on the production server (262K context, `BLOCK_CJK=1`); in it the Bash prompt was the slowest (57) and the refactor prompt the fastest (84).

### Prefill (cold)

Unique prompt per run so the prefix cache cannot help, 1 output token (`bench_prefill.py`).

![Cold prefill: Qwen4-35B-A3B-NVFP4 on one DGX Spark](prefill.png)

| Prompt | TTFT | Prefill (tok/s) |
|---:|---:|---:|
| 1.7K | 0.29 s | 5,916 |
| 9.7K | 1.70 s | 5,700 |
| 26K | 4.76 s | 5,520 |
| 52K | 9.43 s | 5,566 |
| 96K | 17.95 s | 5,352 |
| 160K | 30.3 s | 5,285 |

Prefill stays flat at ~5,300–5,900 tok/s up to 96K tokens. The first request at a new prompt length can be slower once while kernels compile. In agent use, follow-up turns reuse the prefix cache and only prefill the new text.

### What made the difference

Same Spark, same prompts (a shorter Malay prompt set, so absolute numbers are a little lower than the table above):

| Variant | 1 stream | 4 streams | 8 streams |
|---|---:|---:|---:|
| Official FP8 · MoE `auto` (Triton FP8) · MTP 3 | 27 | 62 | 99 |
| Official FP8 · `--moe-backend flashinfer_cutlass` | fails to start (see Notes) | | |
| Official FP8 · `--moe-backend marlin` · MTP 3 | 28 | 91 | 133 |
| NVFP4 · MoE `auto` · MTP 2 | 47 | 104 | 153 |
| **NVFP4 · MTP 2 · async depth 3 · FP8 draft head** | **66**\* | **165**\* | **253**\* |

\* English prose set (`bench_decode.py`), not re-run on the Malay set.

1. **NVFP4 experts.** Decode on GB10 is memory-bandwidth bound (~273 GB/s). NVFP4 experts halve the bytes read per token compared with FP8. This gave the single-stream jump.
2. **MTP 2, not 3.** Measured per-position acceptance was about 0.65 / 0.20 / 0.04. The third draft token is almost never accepted, so it only costs time.
3. **Free the unified memory first.** A forgotten process holding ~22 GB left too little room for the KV cache. With it gone the KV cache grew from 0.6M to 1.4M tokens and concurrency improved.
4. **FP8 draft head.** The MTP head projects to the full 248K vocabulary on every draft step. An FP8 copy halves those bytes: about +25% single stream, no change in acceptance.

### Does NVFP4 cost quality?

Not measurably, according to the checkpoint's own evaluation ([model card](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4), 3 runs averaged, thinking on). These numbers are theirs, not re-measured here:

| Benchmark | BF16 | NVFP4 | Recovery |
|---|---:|---:|---:|
| LiveCodeBench v6 | 77.2 | 78.5 | 101.7% |
| GPQA Diamond | 86.9 (Qwen model card) | 86.0 | 99.0% |

---

## Prerequisites

| Requirement | Notes |
|---|---|
| **Hardware** | NVIDIA DGX Spark / GB10 (SM121), `linux/arm64` |
| **Docker** | 24.0+ with the NVIDIA Container Toolkit |
| **Disk** | ~45 GB for weights + ~2 GB kernel cache; the image is ~38 GB |
| **Free memory** | ~85 GB of the 121 GB unified memory. Stop other models first (`nvidia-smi --query-compute-apps=pid,used_memory --format=csv`) |
| **Hugging Face CLI** | `pip install -U huggingface_hub` (for the first download) |

### Tested versions

The image tag is mutable and may be rebuilt. These are the exact versions behind the numbers above:

| Component | Version |
|---|---|
| Image | `vllm/vllm-openai@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67` (arm64, vLLM `0.1.dev26393+gf247de72b`) |
| Checkpoint | `local-inference-lab/Qwen4-35B-A3B-NVFP4` revision `42496ec4a707b56858943534cf3cd5b5aab93f15` |

To pin them: `IMAGE=vllm/vllm-openai@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67 MODEL_REV=42496ec4a707b56858943534cf3cd5b5aab93f15 ./start.sh`

---

## Quick start

```bash
git clone https://github.com/LowKey88/Qwen4-35B-A3B-NVFP4-DGX-Spark.git
cd Qwen4-35B-A3B-NVFP4-DGX-Spark

./start.sh              # downloads the model on first run, then serves on :8888
python3 smoke_test.py   # chat, tool call, thinking, vision
python3 bench_decode.py # decode benchmark (1/2/3/4/6/8 streams)
./stop.sh
```

`start.sh` binds the API to all interfaces. Set `VLLM_API_KEY` unless the Spark is on a network you trust; the script warns when it is empty. It also warns when less memory is free than the recipe needs, or when swap is in use.

First start takes about 5 minutes (weights load ~50 s, then FlashInfer JIT, autotune and CUDA graphs). The kernel cache is kept in `~/.cache/qwen4-vllm`, so later starts take about 3.5 minutes.

### Settings

All settings are environment variables in `start.sh`:

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | `8888` | API port |
| `MODEL_DIR` | `~/models/Qwen4-35B-A3B-NVFP4` | where the weights live |
| `MODEL_REV` | (latest) | checkpoint revision for the first download |
| `IMAGE` | `vllm/vllm-openai:qwen4-arm64-cu132` | container image; use the digest above to pin |
| `GPU_UTIL` | `0.68` | `--gpu-memory-utilization` |
| `MAX_MODEL_LEN` | `262144` | context per request |
| `MAX_NUM_SEQS` | `16` | max concurrent sequences |
| `MTP_TOKENS` | `2` | MTP draft tokens |
| `DRAFT_HEAD_FP8` | `1` | FP8 copy of the MTP draft LM head (+25% single-stream); `0` = BF16 head |
| `ASYNC_DEPTH` | `3` | `--async-scheduling-depth` |
| `ENGRAM_DISK` | `0` | `1` = keep the 20.5 GB n-gram (Engram) table on SSD (trick from [tonyd2wild](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark)): KV ~1.65M → 4.2M tokens and ~32 GiB freed, but cold prefill ~5,600 → ~4,200 tok/s and decode −4%. Use it when the Spark also runs other models |
| `BLOCK_CJK` | `0` | `1` = never output Chinese/Japanese/Korean characters |
| `VLLM_API_KEY` | (empty) | set it to require a Bearer key |
| `SKIP_MEM_CHECK` | `0` | `1` = skip the free-memory and swap warnings |
| `SERVED_NAME` | `qwen4-35b-a3b` | model name in the API |

### Example request

```bash
curl http://localhost:8888/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Explain MoE models in one paragraph."}],
  "reasoning_effort": "none",
  "temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5
}'
```

Use `reasoning_effort` `low` / `high` / `xhigh` for thinking. Without it the model thinks by default.

---

## Notes and pitfalls

- **NVFP4 KV cache does not start on GB10.** `--kv-cache-dtype nvfp4` fails with `QSA NVFP4 on SM12x requires cake_qsa_nvfp4 kernel sources`. Use FP8 KV.
- **`flashinfer_cutlass` MoE rejects the official FP8 checkpoint.** It does not support the 128×128 block-scaled FP8 weights. If you stay on FP8, `--moe-backend marlin` is the best option measured here.
- **262K context needs the NVFP4 weights.** With the 57 GB FP8 checkpoint at `--gpu-memory-utilization 0.55` there was no KV room. NVFP4 at `0.68` gives 1.65M KV tokens, enough for ~6 full 262K requests.
- **`reasoning_effort: "medium"` returns HTTP 400.** This image accepts only `none`, `low`, `high` and `xhigh`; `minimal`, `medium` and `max` fail with `unsupported Qwen4 reasoning_effort "medium"; expected xhigh, high, low, or off`. Many clients and agent frameworks send `medium` by default, so every request fails until you change the client setting or map the value in your proxy (for example `medium` → `low`, `max` → `xhigh`).
- **Clear page cache and swap before a restart on a busy box.** After other heavy jobs on the same Spark, the same flags measured code 48 tok/s, cold prefill ~3,450 tok/s and ×8 TTFT 23 s. After `sync; echo 3 | sudo tee /proc/sys/vm/drop_caches; sudo swapoff -a && sudo swapon -a` and a restart it was back to normal (prefill ~5,600 tok/s). Treat a slow run right after other tests as memory pressure until you have re-run it clean.
- **Prefix caching matters for agents.** Agent traffic is mostly long prompts with short answers. `--enable-prefix-caching` is on.
- **Language drift.** On very short prompts the model sometimes answers in Indonesian instead of Malay, and in about 4% of Malay chat replies it slipped a Chinese word in (e.g. 下次, "next time"). Pin the language in the system prompt, and if that is not enough start with `BLOCK_CJK=1`: `extras/cjk_block.py` is a vLLM logits processor that masks all 65,681 CJK tokens. Measured cost: none (×1 52 tok/s, ×8 245 tok/s). A request can opt out with `"vllm_xargs": {"allow_cjk": true}`.
- **Sampling.** Qwen's recommended non-thinking settings work well: `temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5`.
- **DFlash2 drafter: faster, but needs a third-party patch.** Stock vLLM refuses `RadixArk/Qwen4-35B-A3B-Dflash2` (`Qwen4Exp speculative decoding supports only its native MTP checkpoint and linear n-gram proposers`). [prestonlogan's recipe](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark) patches this image at container start to make it work. Tried here with this checkpoint and 3 draft tokens: ×1 66 → 76 tok/s, a live coding answer ~78 → 103–118, ×8 ~255 → 277. The costs: the KV cache drops from ~1.65M to ~0.89M tokens, output is no longer identical to the model without a drafter (that recipe's own parity tests show this; the target LM head also becomes FP8), 5 draft tokens fail to start, and the patch is tied to one image build. It is not included here because that repository has no licence; use it from there. SGLang (RadixArk day-0 branch) and a patched TensorFold build support the drafter natively.
- **Day-one image.** `qwen4-arm64-cu132` is a release-day image; expect faster kernels for GB10 in later vLLM releases.

---

## Files

| File | Purpose |
|---|---|
| `start.sh` | download (first run) and start the container |
| `stop.sh` | stop and remove the container |
| `extras/cjk_block.py` | optional logits processor that blocks CJK output |
| `smoke_test.py` | chat, tool call, thinking and vision checks |
| `bench_decode.py` | decode benchmark at several concurrency levels |
| `bench_prefill.py` | cold prefill benchmark (2K–120K tokens) |
| `bench_code.py` | decode speed on coding prompts |
| `demo.mp4` | 30 s demo with music: real-time chat and coding answers + charts |
| `demo.gif` | silent 12 s preview of the same demo (chat + coding), shown at the top |
| `benchmark.png`, `prefill.png` | charts of the results above |

---

## Credits

- [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B
- [local-inference-lab](https://huggingface.co/local-inference-lab) for the NVFP4 checkpoint
- [vLLM](https://github.com/vllm-project/vllm) for the `qwen4` image
- [prestonlogan](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark) for the FP8 MTP draft head idea
- [tonyd2wild](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark) for the Engram-on-SSD option
- Recipe layout inspired by [MiaAI-Lab](https://github.com/MiaAI-Lab)'s DGX Spark recipes

Tested and maintained by **Hisyam Nasir**. Benchmarks are from one DGX Spark at home; your numbers may differ.

## License

MIT for the scripts in this repository. The model weights keep their own license (Apache-2.0).
