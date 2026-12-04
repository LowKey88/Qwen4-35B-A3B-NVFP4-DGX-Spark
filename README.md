# Qwen4-35B-A3B-NVFP4 — single DGX Spark

[![GPU: GB10 / SM121](https://img.shields.io/badge/GPU-GB10%20%2F%20SM121-76B900)](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)
[![Model](https://img.shields.io/badge/model-Qwen4--35B--A3B--NVFP4-informational)](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4)
[![vLLM](https://img.shields.io/badge/vLLM-qwen4--arm64--cu132-5B8DEF)](https://hub.docker.com/r/vllm/vllm-openai/tags?name=qwen4)
[![License](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

A tested vLLM recipe for **Qwen4-35B-A3B** on **one NVIDIA DGX Spark (GB10)**: NVFP4 MoE experts, MXFP8 attention, FP8 KV cache, MTP speculative decoding, 256K context, tool calling and vision.

Measured on day one of the Qwen4 release (4 Dec 2026). Going from the official FP8 checkpoint to the NVFP4 checkpoint with 2 MTP draft tokens took single-stream decode from **27 → 47–53 tok/s**, and an FP8 draft head then took it to **~66 tok/s (code ~78)** on the same box.

---

## Key features

| Feature | Detail |
|---|---|
| **Model** | [`local-inference-lab/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4) (ModelOpt mixed precision, 42.5 GiB) |
| **Base model** | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B): 35B MoE, 3B active, +20B n-gram (PLE) table, +2B MTP, 1M native context |
| **Docker image** | `vllm/vllm-openai:qwen4-arm64-cu132` (official, no custom build) |
| **Routed experts** | NVFP4 (W4A4, group 16), MoE backend `auto` |
| **Attention / DeltaNet** | MXFP8 |
| **KV cache** | FP8 (`--kv-cache-dtype fp8`, indexer KV FP8) |
| **Speculative decoding** | MTP, **2** draft tokens |
| **Context window** | 262,144 tokens (1.65M KV tokens total, ~6 full-length requests) |
| **API** | OpenAI-compatible `/v1/chat/completions`, `/v1/models` |
| **Tool use** | `qwen4` tool-call parser, auto tool choice |
| **Reasoning** | `qwen4` reasoning parser, `reasoning_effort` none / low / high / xhigh |
| **Vision** | Image input |
| **Hardware** | ARM64 / SM121, NVIDIA DGX Spark (128 GB unified memory) |

---

## Benchmark

One DGX Spark, port `8888`, **500** completion tokens, thinking off, concurrency **1 / 2 / 3 / 4 / 6 / 8** (`bench_decode.py`).

![Decode benchmark: Qwen4-35B-A3B-NVFP4 on one DGX Spark, current recipe with FP8 draft head](benchmark.png)

The chart shows the current default (MTP 2 + FP8 draft head). The tables below keep each step of the tuning history.

| Load | TTFT | Aggregate (tok/s) | Per-stream (tok/s) |
|:---:|---:|---:|---:|
| ×1 | 112 ms | **52.4** | 53.0 |
| ×2 | 211 ms | **71.2** | 37.1 |
| ×3 | 205 ms | **91.7** | 32.1 |
| ×4 | 338 ms | **148.7** | 39.1 |
| ×6 | 238 ms | **203.2** | 35.1 |
| ×8 | 330 ms | **196.1** | 26.0 |

With `--async-scheduling-depth 3` (now the default in `start.sh`):

| Load | TTFT | Aggregate (tok/s) | Per-stream (tok/s) |
|:---:|---:|---:|---:|
| ×1 | 111 ms | **53.0** | 53.6 |
| ×4 | 263 ms | **153.1** | 40.2 |
| ×8 | 257 ms | **242.4** (+24%) | 31.2 |

With an **FP8 copy of the MTP draft LM head** (`draft_lm_head_quantization: fp8`, now the default via `DRAFT_HEAD_FP8=1`; idea from [prestonlogan](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark)):

| Load | TTFT | Aggregate (tok/s) | Per-stream (tok/s) |
|:---:|---:|---:|---:|
| ×1 | 110 ms | **65.2** (+25%) | 66.2 |
| ×2 | 220 ms | **101.3** | 55.0 |
| ×4 | 202 ms | **164.6** | 43.2 |
| ×8 | 366 ms | **253.2** | 33.4 |

Same-session A/B on the same server, MTP 2: draft head BF16 → FP8 took prose ×1 from 52.4 to 66.4 tok/s and live code from ~62 to ~78 tok/s, with mean acceptance length unchanged (2.37 → 2.41). The draft head is a full-vocabulary matmul run on every draft step; halving its bytes is what the speed comes from. Speculative decoding verifies every token with the BF16 target model, so output quality does not depend on the draft head. MTP 3 with the FP8 head was slower (×1 59, code ~74). Cold prefill is unchanged (~5,600 tok/s at 9K).

Single-stream speed is unchanged; the gain is at higher concurrency, where the GPU no longer waits for the scheduler between steps. Numbers move ±10–15% between runs because MTP acceptance depends on the text.

### Code generation

Five coding prompts (Python, Bash, TypeScript, Go, refactor), 600 tokens each, temperature 0.2, single stream (`bench_code.py`):

| Workload | Decode (tok/s) | MTP mean acceptance |
|---|---:|---:|
| Prose (English) | ~52 | ~1.8–1.9 tokens/step |
| **Code** | **~65** (64.3–65.8) | **~2.5** tokens/step |

Code is more predictable, so the MTP drafter is right far more often (per-position acceptance ~0.93 / ~0.55 vs ~0.65 / ~0.20 for prose). For a coding-only server, `MTP_TOKENS=3` may be worth testing.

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
| **NVFP4 · MTP 2 · FP8 draft head** | **~78** | | |

1. **NVFP4 experts.** Decode on GB10 is memory-bandwidth bound (~273 GB/s). NVFP4 experts halve the bytes read per token compared with FP8. This gave the single-stream jump.
2. **MTP 2, not 3.** Measured per-position acceptance was about 0.65 / 0.20 / 0.04. The third draft token is almost never accepted, so it only costs time.
3. **Free the unified memory first.** A forgotten process holding ~22 GB left too little room for the KV cache. With it gone the KV cache grew from 0.6M to 1.4M tokens and concurrency improved.

---

## Prerequisites

| Requirement | Notes |
|---|---|
| **Hardware** | NVIDIA DGX Spark / GB10 (SM121), `linux/arm64` |
| **Docker** | 24.0+ with the NVIDIA Container Toolkit |
| **Disk** | ~45 GB for weights + ~2 GB kernel cache; the image is ~38 GB |
| **Free memory** | ~85 GB of the 121 GB unified memory. Stop other models first (`nvidia-smi --query-compute-apps=pid,used_memory --format=csv`) |
| **Hugging Face CLI** | `pip install -U huggingface_hub` (for the first download) |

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

First start takes about 5 minutes (weights load ~50 s, then FlashInfer JIT, autotune and CUDA graphs). The kernel cache is kept in `~/.cache/qwen4-vllm`, so later starts take about 3.5 minutes.

### Settings

All settings are environment variables in `start.sh`:

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | `8888` | API port |
| `MODEL_DIR` | `~/models/Qwen4-35B-A3B-NVFP4` | where the weights live |
| `GPU_UTIL` | `0.68` | `--gpu-memory-utilization` |
| `MAX_MODEL_LEN` | `262144` | context per request |
| `MAX_NUM_SEQS` | `16` | max concurrent sequences |
| `MTP_TOKENS` | `2` | MTP draft tokens |
| `DRAFT_HEAD_FP8` | `1` | FP8 copy of the MTP draft LM head (+25% single-stream); `0` = BF16 head |
| `ASYNC_DEPTH` | `3` | `--async-scheduling-depth` |
| `ENGRAM_DISK` | `0` | `1` = keep the 20.5 GB n-gram (Engram) table on SSD (trick from [tonyd2wild](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark)): KV 1.70M → 4.2M tokens and ~32 GiB freed, but cold prefill ~5,600 → ~4,200 tok/s and decode −4%. Use it when the Spark also runs other models |
| `BLOCK_CJK` | `0` | `1` = never output Chinese/Japanese/Korean characters |
| `VLLM_API_KEY` | (empty) | set it to require a Bearer key |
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

Use `reasoning_effort` `low` / `high` for thinking. Without it the model thinks by default.

---

## Notes and pitfalls

- **NVFP4 KV cache does not start on GB10.** `--kv-cache-dtype nvfp4` fails with `QSA NVFP4 on SM12x requires cake_qsa_nvfp4 kernel sources`. Use FP8 KV.
- **`flashinfer_cutlass` MoE rejects the official FP8 checkpoint.** It does not support the 128×128 block-scaled FP8 weights. If you stay on FP8, `--moe-backend marlin` is the best option measured here.
- **262K context needs the NVFP4 weights.** With the 57 GB FP8 checkpoint at `--gpu-memory-utilization 0.55` there was no KV room. NVFP4 at `0.68` gives 1.65M KV tokens, enough for ~6 full 262K requests.
- **Prefix caching matters for agents.** Agent traffic is mostly long prompts with short answers. `--enable-prefix-caching` is on.
- **Language drift.** On very short prompts the model sometimes answers in Indonesian instead of Malay, and in about 4% of Malay chat replies it slipped a Chinese word in (e.g. 下次, "next time"). Pin the language in the system prompt, and if that is not enough start with `BLOCK_CJK=1`: `extras/cjk_block.py` is a vLLM logits processor that masks all 65,681 CJK tokens. Measured cost: none (×1 52 tok/s, ×8 245 tok/s). A request can opt out with `"vllm_xargs": {"allow_cjk": true}`.
- **Sampling.** Qwen's recommended non-thinking settings work well: `temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5`.
- **DFlash2 drafter is not usable in vLLM yet.** `RadixArk/Qwen4-35B-A3B-Dflash2` fails with `Qwen4Exp speculative decoding supports only its native MTP checkpoint and linear n-gram proposers`. SGLang (RadixArk day-0 branch) and a patched TensorFold build support it.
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
