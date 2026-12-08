# Qwen4-35B-A3B-NVFP4 — single DGX Spark

[![GPU: GB10 / SM121](https://img.shields.io/badge/GPU-GB10%20%2F%20SM121-76B900)](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)
[![Model](https://img.shields.io/badge/model-HisyamN%2FQwen4--35B--A3B--NVFP4-informational)](https://huggingface.co/HisyamN/Qwen4-35B-A3B-NVFP4)
[![vLLM](https://img.shields.io/badge/vLLM-qwen4--arm64--cu132-5B8DEF)](https://hub.docker.com/r/vllm/vllm-openai/tags?name=qwen4)
[![License](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

A tested vLLM recipe for **Qwen4-35B-A3B** on **one NVIDIA DGX Spark (GB10)**: NVFP4 MoE experts, MXFP8 attention & shared experts, quantized MTP draft layer, FP8 KV cache, dynamic MTP speculative decoding, 256K context, tool calling and vision.

Measured on stock `vllm/vllm-openai:qwen4-arm64-cu132` (no patches). Going from the official FP8 checkpoint to NVFP4 with 2 MTP draft tokens took single-stream decode from **27 → 53 tok/s**; an FP8 draft head took it to **~66 tok/s** (v1.1); **v1.2** (NVFP4 draft head, dynamic MTP `2→1`, 8K prefill chunks, GPU-resident Engram) reached **68.5–71.1 tok/s** prose / **393–397 tok/s** at 16 streams; **v1.3** switched to our mixed-precision checkpoint [`HisyamN/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/HisyamN/Qwen4-35B-A3B-NVFP4) (quantizing all 40 `mlp.shared_expert` blocks and `mtp.layers.0`); and **v1.4** (524K-token recalibrated `v2` checkpoint with per-layer max `input_scale` + GB10 Cortex-X925 P-core pinning `--cpuset-cpus="5-9,15-19"`) reaches **73.8 tok/s** prose (**67 ms TTFT**), **89.2–89.3 tok/s** median (**91.6 tok/s** peak) code, **412.4 tok/s** aggregate at 16 streams (**33–56% lower TTFT** across all concurrencies), **7,031 tok/s** cold prefill, and **3.13M** KV tokens (**11.92×** 262K).

[![Demo: real-time chat and coding answers from the running server](demo.gif)](demo.mp4)

*Real time, not sped up. Full 30 s demo with sound: [`demo.mp4`](demo.mp4).*

---

## Key features

| Feature | Detail |
|---|---|
| **Model** | [`HisyamN/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/HisyamN/Qwen4-35B-A3B-NVFP4) (ModelOpt-compatible mixed precision, 41.27 GiB, 299 quantized layers) |
| **Base model** | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B): 35B MoE, 3B active, +20B n-gram (PLE) table, +2B MTP, 1M native context |
| **Docker image** | `vllm/vllm-openai:qwen4-arm64-cu132` (official, no custom build; tested digest under [Tested versions](#tested-versions)) |
| **Routed experts** | NVFP4 (W4A4, group 16), MoE backend `auto` (CUTLASS NVFP4) — both main 40 layers and `mtp.layers.0` |
| **Attention / Shared experts** | MXFP8 (group 32, `FlashInferCutlassMxfp8LinearKernel`) — 30× DeltaNet, 10× QSA, 40× `shared_expert`, and `mtp.layers.0` |
| **KV cache** | FP8 (`--kv-cache-dtype fp8`, indexer KV FP8, calibrated per-layer scales) |
| **Speculative decoding** | Quantized MTP (`mtp.layers.0` MXFP8 + NVFP4) with **NVFP4** draft LM head, dynamic draft length (**2** for 1–4 streams, **1** for 5–16 streams) |
| **Engram (PLE) table** | FP8 E4M3 (global scale, byte-identical to `local-inference-lab`'s FP8 table), GPU-resident on unified memory (`cpu_offload=false`); optional `cpu` or `disk` offload |
| **Context window** | 262,144 tokens (**3.13M** KV tokens total, **~11.96×** full-length requests) |
| **API** | OpenAI-compatible `/v1/chat/completions`, `/v1/models` |
| **Tool use** | `qwen4` tool-call parser, auto tool choice |
| **Reasoning** | `qwen4` reasoning parser, `reasoning_effort` none / low / high / xhigh (`medium` is rejected, see Notes) |
| **Vision** | Image input |
| **Hardware** | ARM64 / SM121, NVIDIA DGX Spark (128 GB unified memory) |

---

## Benchmark

One DGX Spark, port `8888`, **500** completion tokens, thinking off, concurrency **1 / 2 / 3 / 4 / 6 / 8 / 16** (`bench_decode.py --conc 1,2,3,4,6,8,16`).

![Decode benchmark: Qwen4-35B-A3B-NVFP4 on one DGX Spark, v1.4 recipe](benchmark.png)

Current default (`start.sh` as shipped, **v1.4**: [`HisyamN/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/HisyamN/Qwen4-35B-A3B-NVFP4) v2 recalibrated on 524K tokens + GB10 P-core pinning `--cpuset-cpus="5-9,15-19"`, dynamic MTP `2→1`, NVFP4 draft head, async depth 3, 8K prefill chunks, GPU-resident Engram). Measured with `BLOCK_CJK=1` active, 5 runs/level at ×1–×4 and 3 runs/level at ×6–×16 (`bench_decode.py`). The chart matches this table:

| Load | TTFT | Aggregate (tok/s) | Per-stream (tok/s) | vs v1.2 (fresh A/B) |
|:---:|---:|---:|---:|---:|
| ×1 | **67 ms** | **73.8** *(70.5–77.7)* | **74.6** | +3.8% |
| ×2 | **80 ms** | **117.8** *(111.3–123.2)* | **61.6** | +5.0% (−52% TTFT) |
| ×3 | **85 ms** | **154.8** *(151.9–158.9)* | **53.8** | +8.1% (−49% TTFT) |
| ×4 | **151 ms** | **185.7** *(182.5–191.8)* | **49.2** | +8.1% (−36% TTFT) |
| ×6 | **167 ms** | **235.4** *(235.1–239.2)* | **40.6** | +7.6% (−50% TTFT) |
| ×8 | **177 ms** | **281.4** *(279.7–285.1)* | **36.8** | +5.7% (−48% TTFT) |
| ×16 | **255 ms** | **412.4** *(408.4–413.2)* | **26.8** | +4.9% (−15% TTFT) |

*Numbers move ±5–10% between prompts because MTP acceptance depends on text predictability. Same-weights unpinned comparison (`HisyamN v2` + `BLOCK_CJK=1`, no P-core pinning): ×1 `71.5` (71 ms), ×2 `112.7` (183 ms), ×3 `149.3` (194 ms), ×4 `180.3` (276 ms), ×6 `229.2` (285 ms), ×8 `273.0` (286 ms), ×16 `407.2` (383 ms) — pinning the container to GB10's 10 Cortex-X925 P-cores cuts TTFT by 33–56% and adds +1.3–4.5% throughput across every concurrency.*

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

**3. FP8 copy of the MTP draft LM head** (v1.1: `draft_lm_head_quantization: fp8`; idea from [prestonlogan](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark)): ×1 53.0 → **65.2** (+23%), ×2 **101.3**, ×3 **132.7**, ×4 **164.6**, ×6 **211.5**, ×8 242.4 → **253.2**.

Same-session A/B on the same server, MTP 2: draft head BF16 → FP8 took prose ×1 from 52.4 to 66.4 tok/s and a live coding answer from ~62 to ~78 tok/s, with mean acceptance length unchanged (2.37 → 2.41). The draft head is a full-vocabulary matmul run on every draft step; halving its bytes is what the speed comes from. Speculative decoding checks every drafted token against the unchanged target model, so output quality does not depend on the draft head. MTP 3 with the FP8 head was slower (×1 59, code ~74). Cold prefill was unchanged (~5,600 tok/s at 9K).

**4. v1.2: NVFP4 draft head + dynamic MTP `2→1` + 8K prefill chunks + GPU-resident Engram** (on `local-inference-lab/Qwen4-35B-A3B-NVFP4`):

- **NVFP4 draft LM head** (`draft_lm_head_quantization: nvfp4`, `MarlinNvFp4LinearKernel`): halves the 248K-vocab draft head again (~508 MB → ~254 MB), beating FP8 at every concurrency in same-session A/B (×1 65.7 → 71.3, ×4 142.5 → 150.4, ×8 259.6 → 269.8, ×16 386.6 → 392.2 tok/s) with unchanged acceptance length (2.07–2.10 prose, 2.48–2.53 code).
- **Dynamic MTP `2→1`** (`num_speculative_tokens_per_batch_size: [[1,4,2],[5,16,1]]`): keeps `K=2` for 1–4 streams and drops to `K=1` for 5–16 streams, adding **+7.6% to +8.9%** at ×16 (`364.5 → 392.2–396.9 tok/s`, ~73–76% position-0 acceptance).
- **8K prefill chunks** (`--max-num-batched-tokens 8192`): lifts cold prefill **+17–24%** from 6.6K to 96K tokens (5,520–5,607 → **6,580–6,839 tok/s**) with no decode penalty.
- **GPU-resident Engram** (`--engram-config '{"cpu_offload":false}'` at `GPU_UTIL=0.72`): keeps the 20.5 GiB n-gram table inside the CUDA allocator instead of pinned host RAM, avoiding double-counting in unified-memory profiling — KV cache nearly doubles from **1.60M → 3.01M tokens** (39.5 GiB, **11.50×** 262K) while leaving ~27–28 GiB host RAM free.
- v1.2 decode table (`local-inference-lab`): ×1 **68.5** (98 ms), ×2 **112.3**, ×3 **140.8**, ×4 **174.2** (median of 5 warm runs), ×6 **225.4**, ×8 **272.8**, ×16 **396.9** tok/s.

**5. v1.3 / v1.4: Custom mixed-precision checkpoint [`HisyamN/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/HisyamN/Qwen4-35B-A3B-NVFP4) + GB10 P-core pinning** (current default, table at the top):

- **v1.3 (`4bac945...`):** Produced by a custom layer-by-layer PyTorch/CUDA PTQ script writing ModelOpt-compatible tensors directly from official `Qwen/Qwen4-35B-A3B` (BF16). Quantizes all 40× `mlp.shared_expert` blocks (`MXFP8` group 32) and `mtp.layers.0` (`self_attn` + `shared_expert` `MXFP8`, `mlp.experts` `NVFP4`, plus calibrated FP8 KV scales). Every one of the 299 quantized layers loads natively on stock `vllm/vllm-openai:qwen4-arm64-cu132` with zero fallback.
- **v1.4 (`99bb3c1...` + `PIN_PCORES=1`):** Recalibrated on **512 × 1024 = 524,288 tokens** (8× larger: 35% English Wikipedia + FineWeb-Edu, 25% Code, 20% Bahasa Melayu, 20% GSM8K/UltraChat/JSON/LaTeX/log/Unicode OOD stress) with unified per-layer max `input_scale` (expanding deep-layer `L39 down_proj` activation headroom **3.44×** to `0.80×` of reference and tying `v1.2` on Code PPL at `1.7820`), plus **`--cpuset-cpus="5-9,15-19"`** pinning vLLM to GB10's 10 Cortex-X925 P-cores (cutting TTFT 33–56% across every concurrency and lifting Code to **89.2–89.3 tok/s** median / **91.6 tok/s** peak).

#### What we tested and dropped

- **`b12x` and `marlin` MoE backends** (with draft `"moe_backend":"auto"` because the MTP layer's experts are unquantized BF16): default CUTLASS NVFP4 (`FlashInferExperts`) beat both (`b12x` W4A4 was 2–3% slower on decode and hit a CuTeDSL JIT spike on 77K prefill; `marlin` W4A16 was 7–8% slower on prefill).
- **`b12x` MXFP8 linear** (`linear_backend_per_quant: {"mxfp8":"b12x"}`): ~5% slower decode step rate and ~2% slower prefill than default CUTLASS MXFP8.
- **16K prefill chunks** (`--max-num-batched-tokens 16384`): 14–16% slower than `8192` at 26K–77K prompts and cost ~76K KV tokens.
- **`-O3` / `torch.compile`** (requires `VLLM_USE_BREAKABLE_CUDAGRAPH=0`, otherwise Qwen4 silently overrides `-O3` to `mode=0`): doubled TTFT (220 ms vs ~90 ms) and trailed default breakable CUDA graphs on decode and prefill.
- **Dynamic MTP `K=0` at ×11–×16** (`[[1,4,2],[5,10,1],[11,16,0]]`): regressed ×16 aggregate by **−25.6%** (`291.9` vs `392.2 tok/s`); `K=1` remains profitable through 16 streams.
- **`--async-scheduling-depth 4`** and **`--stream-interval 4`**: slight `+0.4–1.1%` at ×16, but dipped at ×4/×8 (`async=4`) or ×1 (−4.6% with `stream-interval=4`).

### Code generation

Five coding prompts (Python, Bash, TypeScript, Go, refactor), 600 tokens each, temperature 0.2, single stream (`bench_code.py`):

| Workload | BF16 draft head | FP8 draft (v1.1) | NVFP4 draft (v1.2) | HisyamN NVFP4 (v1.3) | **v1.4 (+ P-cores)** |
|---|---:|---:|---:|---:|---:|
| Prose (English) | ~52 | ~66 | 69–71 | 70.2–72.2 | **73.8** *(67 ms TTFT)* |
| **Code** | ~65 | ~76 | 83.7 *(pk 87.2)* | 86.0–87.6 *(pk 90.8)* | **88.8–89.3** *(peak **91.6**)* |

Three consecutive v1.4 `bench_code.py` runs on `HisyamN/Qwen4-35B-A3B-NVFP4` v2 with `PIN_PCORES=1` and `BLOCK_CJK=1` measured medians of **89.2**, **88.8**, and **89.3 tok/s** (range 85.5–91.6 tok/s).

### Prefill (cold)

Unique prompt per run so the prefix cache cannot help, 1 output token (`bench_prefill.py --sizes 2048,8192,32768,65536,120000 --repeat 2`).

![Cold prefill: Qwen4-35B-A3B-NVFP4 on one DGX Spark](prefill.png)

| Prompt | TTFT | Prefill (tok/s) | vs v1.2 |
|---:|---:|---:|---:|
| 1.7K | 0.27 s | **6,406** | +0.7% |
| 6.6K | 0.94 s | **7,031** *(7,003 w/ CJK)* | +3.9% |
| 26.3K | 3.80 s | **6,919** *(6,867 w/ CJK)* | +4.0% |
| 52.5K | 7.63 s | **6,882** *(6,832 w/ CJK)* | +3.9% |
| 96.1K | 14.40 s | **6,670** | +3.2% |

Prefill stays flat at **~6,406–7,031 tok/s** up to 96K tokens (+3–4% over v1.2 and +20–27% over v1.1's 2K default chunks). The first request at a new prompt length can be slower once while kernels compile. In agent use, follow-up turns reuse the prefix cache and only prefill the new text.

### What made the difference

Same Spark, same prompts (the first four rows used a shorter Malay prompt set, so absolute numbers are a little lower than the English set):

| Variant | 1 stream | 4 streams | 8 streams | 16 streams |
|---|---:|---:|---:|---:|
| Official FP8 · MoE `auto` (Triton FP8) · MTP 3 | 27 | 62 | 99 | — |
| Official FP8 · `--moe-backend flashinfer_cutlass` | fails to start (see Notes) | | | |
| Official FP8 · `--moe-backend marlin` · MTP 3 | 28 | 91 | 133 | — |
| NVFP4 · MoE `auto` · MTP 2 | 47 | 104 | 153 | — |
| NVFP4 · MTP 2 · async depth 3 · FP8 draft head (v1.1) | 66\* | 165\* | 253\* | — |
| NVFP4 · dynamic MTP 2→1 · NVFP4 draft head · 8K · GPU Engram (v1.2) | 69\* | 174\*† | 273\* | 397\* |
| HisyamN NVFP4 (MXFP8 SE + quantized MTP) · v1.3 | 70–72\* | 183–184\* | 280\* | 409–415\* |
| **HisyamN NVFP4 v2 + GB10 P-core pinning · v1.4** | **74**\* *(89 code)* | **186**\* | **281**\* | **412**\* |

\* English prose set (`bench_decode.py`), not re-run on the Malay set. † Median of 5 warm runs; the first v1.2 run read 148 because of a single 2.1 s first-token delay (see the Benchmark table note).

1. **NVFP4 experts.** Decode on GB10 is memory-bandwidth bound (~273 GB/s). NVFP4 experts halve the bytes read per token compared with FP8. This gave the single-stream jump.
2. **Dynamic MTP (`2→1`), not fixed 3.** The third draft token was accepted only ~4% of the time, so `K=2` beats `K=3` at low concurrency; dropping to `K=1` at 5–16 streams keeps ~73–76% position-0 acceptance and adds +8–9% at 16 streams.
3. **Free the unified memory first.** A forgotten process holding ~22 GB left too little room for the KV cache. With it gone, KV capacity and concurrency improved immediately.
4. **NVFP4 draft head.** The MTP head projects to the full 248K vocabulary on every draft step. Going BF16 → FP8 halved those bytes (+23% single-stream); going FP8 → NVFP4 halves them again (~254 MB) for another +3–8% across all concurrencies with zero acceptance loss.
5. **8K prefill chunks and GPU-resident Engram.** Raising `--max-num-batched-tokens` from 2048 to 8192 lifts cold prefill +17–24%. Keeping the 20.5 GiB Engram table inside the GPU memory pool (`cpu_offload=false` at `GPU_UTIL=0.72`) avoids double-counting unified memory and nearly doubles KV capacity to **3.01M tokens** (11.5× 262K).

6. **MXFP8 shared experts + quantized MTP (v1.3).** Earlier NVFP4 checkpoints kept all 40 `mlp.shared_expert` blocks and the entire `mtp.layers.0` draft layer in BF16 even though they execute on every decode step (and 2× per step for MTP at `K=2`). Quantizing both in [`HisyamN/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/HisyamN/Qwen4-35B-A3B-NVFP4) lifts multi-stream throughput from ×3 through ×16 (**409–415 tok/s** at ×16), code (**87.6 tok/s** median / **90.7–91.3 tok/s** peak), and cold prefill (**6,983 tok/s** at 6.6K), while ×1 and ×2 remain within run-to-run range; it also frees ~1.2 GiB of weights for **3.11M–3.13M KV tokens** (~11.9× 262K).

7. **GB10 P-core pinning (`--cpuset-cpus="5-9,15-19"`, v1.4).** GB10 pairs 10 fast Cortex-X925 P-cores (`5-9,15-19`) with 10 Cortex-A725 E-cores. Pinning the vLLM container to the 10 P-cores (idea from [picom-codenv](https://github.com/picom-codenv/qwen4-35b-dgx-spark-sglang)) eliminates E-core scheduler dispatch jitter, cutting TTFT by **33–56%** across every concurrency (**67 ms** at ×1, **80 ms** at ×2, **151 ms** at ×4, **177 ms** at ×8) and lifting decode **+1.3–4.5%** (**73.8** prose, **89.3** median / **91.6** peak code, **412.4** at ×16).

### Does NVFP4 cost quality?

**Summary:** No functional regression was found relative to the v1.2 NVFP4 checkpoint. With the 524K-token `v2` recalibration (`99bb3c1...`), held-out perplexity ties v1.2 on **Code** (`1.7820` vs `1.7820`, +0.00% to +0.03%) and sits within **+0.19%–1.00%** on **Bahasa Melayu** (`11.2186–11.3087` vs `11.1968`) and **+0.89%–0.97%** on **English** (`5.0924–5.0967` vs `5.0475`), near or within same-weights run-to-run noise.

1. **22-item regression suite (`eval_quality.py`, included in this repo):** covers coding with unit tests, math, logic reasoning, strict JSON & parallel tool calling, Bahasa Melayu tasks, 8K & 32K needle recall, and vision. Both checkpoints sit at the ceiling of this suite, so passing 22/22 is a regression check rather than proof of zero quality difference:

| Suite (`eval_quality.py`) | `local-inference-lab` (v1.2) | **`HisyamN/Qwen4-35B-A3B-NVFP4` (v1.3)** |
|---|---:|---:|
| Coding / Math / Reasoning | 11/11 | 11/11 |
| Strict JSON & Parallel Tool Calling | 3/3 | 3/3 |
| Bahasa Melayu (tech, formal, idiom, logic) | 4/4 | 4/4 *(one unfiltered run scored 3/4 due to 2 CJK chars)* |
| Needle Recall (8K & 32K) + Vision | 4/4 | 4/4 |
| **Total** | **22/22** | **22/22** *(21/22 on 1 of 3 unfiltered runs)* |

2. **Harder independent quality checks (7 Dec 2026 review, same Spark, fresh starts):**
   - **100 exact-answer items (temperature 0):** v1.2 scored **59/100**; v1.3 scored **54/100** and **58/100** across two server starts (the same v1.3 weights produced identical answer text on only 54/100 items across two starts due to GPU reduction non-determinism).
   - **Held-out perplexity (lower is better):** English `5.1003` vs `5.0475` (**+1.05%**, same-weights noise floor `0.2%`); Bahasa Melayu `11.3577` vs `11.1968` (**+1.44%**, noise floor `1.0%`); Code `1.7835` vs `1.7820` (**+0.08%**, noise floor `0.15%`).
   - **CJK leakage in casual Malay replies (120 prompts, no filter):** v1.2 leaked Chinese characters in **10/120** replies; v1.3 leaked in **9/120** and **7/120** replies across two runs. With `BLOCK_CJK=1`, leakage dropped to **0/120** with no measurable speed cost. This leakage is a property of the base `Qwen/Qwen4-35B-A3B` model; enable `BLOCK_CJK=1` for Malay or English-only deployments.

For broader academic benchmarks on NVFP4+MXFP8 mixed precision for Qwen4-35B-A3B, see the upstream `local-inference-lab` evaluation (LiveCodeBench v6: 77.2 BF16 → 78.5 NVFP4; GPQA Diamond: 86.9 → 86.0).

---

## Prerequisites

| Requirement | Notes |
|---|---|
| **Hardware** | NVIDIA DGX Spark / GB10 (SM121), `linux/arm64` |
| **Docker** | 24.0+ with the NVIDIA Container Toolkit |
| **Disk** | ~45 GB for weights + ~2 GB kernel cache; the image is ~38 GB |
| **Free memory** | ~91 GB of the 121 GB unified memory (~27–28 GB stays free). Stop other models first (`nvidia-smi --query-compute-apps=pid,used_memory --format=csv`) |
| **Hugging Face CLI** | `pip install -U huggingface_hub` (`hf` or `huggingface-cli`, for the first download) |

### Tested versions

The image tag is mutable and may be rebuilt. These are the exact versions behind the numbers above:

| Component | Version |
|---|---|
| Image | `vllm/vllm-openai@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67` (arm64, vLLM `0.1.dev26393+gf247de72b`) |
| Checkpoint | `HisyamN/Qwen4-35B-A3B-NVFP4` revision `99bb3c1bcabb054af4c1673b5a896e140554e699` (v2, 524K calibration) |

To pin them: `IMAGE=vllm/vllm-openai@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67 MODEL_REV=99bb3c1bcabb054af4c1673b5a896e140554e699 ./start.sh`

---

## Quick start

```bash
git clone https://github.com/LowKey88/Qwen4-35B-A3B-NVFP4-DGX-Spark.git
cd Qwen4-35B-A3B-NVFP4-DGX-Spark

./start.sh              # downloads the model on first run, then serves on :8888
python3 smoke_test.py   # chat, tool call, thinking, vision
python3 bench_decode.py # decode benchmark, median of 3 runs per level (add --conc 1,2,3,4,6,8,16 for 16 streams)
./stop.sh
```

`start.sh` binds the API to all interfaces. Set `VLLM_API_KEY` unless the Spark is on a network you trust; the script warns when it is empty. It also warns when less memory is free than the recipe needs, or when swap is in use.

First start takes about 5 minutes (weights load ~47 s, then FlashInfer JIT, autotune and CUDA graphs). The kernel cache is kept in `~/.cache/qwen4-vllm`, so later starts take about 3 minutes.

### Settings

All settings are environment variables in `start.sh`:

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | `8888` | API port |
| `MODEL_DIR` | `~/models/HisyamN-Qwen4-35B-A3B-NVFP4` | where the weights live |
| `MODEL_REV` | (latest) | checkpoint revision for the first download |
| `IMAGE` | `vllm/vllm-openai:qwen4-arm64-cu132` | container image; use the digest above to pin |
| `GPU_UTIL` | `0.72` | `--gpu-memory-utilization` |
| `MAX_MODEL_LEN` | `262144` | context per request |
| `MAX_NUM_SEQS` | `16` | max concurrent sequences |
| `MAX_BATCHED_TOKENS` | `8192` | `--max-num-batched-tokens` (prefill chunk size; +17–24% cold prefill over 2048) |
| `MTP_TOKENS` | `2` | MTP draft tokens (`0` omits `--speculative-config`) |
| `MTP_DYNAMIC` | `1` | `1` = `MTP_TOKENS` draft tokens for 1–4 streams, `1` for 5–`MAX_NUM_SEQS`; `0` = fixed `MTP_TOKENS` |
| `DRAFT_HEAD_QUANT` | `nvfp4` | MTP draft LM head quantization: `nvfp4`, `fp8`, or `none` (BF16). Legacy `DRAFT_HEAD_FP8=0\|1` is still accepted |
| `ASYNC_DEPTH` | `3` | `--async-scheduling-depth` |
| `ENGRAM_OFFLOAD` | `gpu` | where the 20.5 GB n-gram (Engram) table lives: `gpu` (3.13M KV, fastest), `cpu` (host RAM, ~1.60M KV), or `disk` (SSD, idea from [tonyd2wild](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark): ~4.2M KV and ~32 GiB freed, ~20–25% slower cold prefill and −4% decode). Legacy `ENGRAM_DISK=1` still forces `disk` |
| `BLOCK_CJK` | `0` | `1` = never output Chinese/Japanese/Korean characters |
| `PIN_PCORES` | `1` | `1` = pin container to GB10's 10 Cortex-X925 P-cores (`CPUSET_CPUS`, auto-skipped if host has <20 CPUs); cuts TTFT 33–56% |
| `CPUSET_CPUS` | `5-9,15-19` | CPU core list used when `PIN_PCORES=1` |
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
- **262K context needs the NVFP4 weights.** With the 57 GB FP8 checkpoint at `--gpu-memory-utilization 0.55` there was no KV room. `HisyamN/Qwen4-35B-A3B-NVFP4` at `GPU_UTIL=0.72` with GPU-resident Engram (`ENGRAM_OFFLOAD=gpu`) gives **3.13M KV tokens** (39.97 GiB), enough for **~11.96 full 262K requests** (vs ~3.01M in v1.2 and ~1.60M with host-RAM Engram).
- **`reasoning_effort: "medium"` returns HTTP 400.** This image accepts only `none`, `low`, `high` and `xhigh`; `minimal`, `medium` and `max` fail with `unsupported Qwen4 reasoning_effort "medium"; expected xhigh, high, low, or off`. Many clients and agent frameworks send `medium` by default, so every request fails until you change the client setting or map the value in your proxy (for example `medium` → `low`, `max` → `xhigh`).
- **Clear page cache and swap before a restart on a busy box.** After other heavy jobs on the same Spark, the same flags measured code 48 tok/s, cold prefill ~3,450 tok/s and ×8 TTFT 23 s. After `sync; echo 3 | sudo tee /proc/sys/vm/drop_caches; sudo swapoff -a && sudo swapon -a` and a restart it was back to normal (~6,600–6,840 tok/s prefill in v1.2). Treat a slow run right after other tests as memory pressure until you have re-run it clean.
- **Dynamic MTP has a step between 4 and 5 streams.** `[[1,4,2],[5,16,1]]` drops from two draft tokens to one when a fifth request is in the batch. Four benchmark streams measured ~174 tok/s alone and 142–156 tok/s while one unrelated request was also running; in the server log the second draft position's acceptance fell from ~36% to under 10% in those seconds. Aggregate throughput still rises with load (×6 ~225, ×8 ~273); only the per-stream speed of the first four steps down. If your load sits at 4–6 streams, A/B a different boundary (for example `[[1,6,2],[7,16,1]]`); that was not tested here.
- **Let the server settle before benchmarking, and repeat each level.** A level measured once right after a restart can carry a one-off first-token delay that distorts its aggregate. `bench_decode.py` now runs every level 3 times and reports the median.
- **Prefix caching matters for agents.** Agent traffic is mostly long prompts with short answers. `--enable-prefix-caching` is on.
- **Language drift and CJK leakage.** On very short prompts the model sometimes answers in Indonesian instead of Malay, and without a filter it leaks occasional Chinese characters in casual Malay replies (7 Dec independent review across 120 casual Malay prompts: **10/120** on v1.2, **9/120** and **7/120** on v1.3 — a base-model behavior, not specific to quantization). Pin the language in the system prompt, and for Malay or English-only deployments start with **`BLOCK_CJK=1`**: `extras/cjk_block.py` masks all 65,681 CJK tokens and cut leakage to **0/120** with no measurable speed penalty (default stays `BLOCK_CJK=0` so Chinese users are not blocked). A request can opt out with `"vllm_xargs": {"allow_cjk": true}`.
- **Sampling.** Qwen's recommended non-thinking settings work well: `temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5`.
- **DFlash2 drafter: faster, but needs a third-party patch.** Stock vLLM refuses `RadixArk/Qwen4-35B-A3B-Dflash2` (`Qwen4Exp speculative decoding supports only its native MTP checkpoint and linear n-gram proposers`). [prestonlogan's recipe](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark) patches this image at container start to make it work. Tried here with this checkpoint and 3 draft tokens: ×1 66 → 76 tok/s, a live coding answer ~78 → 103–118, ×8 ~255 → 277. The costs: the KV cache drops from 3.01M (v1.2 default) to ~0.89M tokens, output is no longer identical to the model without a drafter (that recipe's own parity tests show this; the target LM head also becomes FP8), 5 draft tokens fail to start, and the patch is tied to one image build. It is not included here because that repository has no licence; use it from there. SGLang (RadixArk day-0 branch) and a patched TensorFold build support the drafter natively.
- **Day-one image.** `qwen4-arm64-cu132` is a release-day image; expect faster kernels for GB10 in later vLLM releases.

---

## Files

| File | Purpose |
|---|---|
| `start.sh` | download (first run) and start the container |
| `stop.sh` | stop and remove the container |
| `extras/cjk_block.py` | optional logits processor that blocks CJK output |
| `smoke_test.py` | chat, tool call, thinking and vision checks |
| `eval_quality.py` | 22-item regression suite (coding, math, reasoning, JSON/tools, Malay, 8K/32K needle, vision) |
| `bench_decode.py` | decode benchmark at several concurrency levels |
| `bench_prefill.py` | cold prefill benchmark (2K–120K tokens) |
| `bench_code.py` | decode speed on coding prompts |
| `demo.mp4` | 30 s demo with music: real-time chat and coding answers + charts |
| `demo.gif` | silent 13.5 s preview of the same demo (live chat + coding), shown at the top |
| `benchmark.png`, `prefill.png` | charts of the results above |

---

## Credits

- [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B
- [HisyamN/Qwen4-35B-A3B-NVFP4](https://huggingface.co/HisyamN/Qwen4-35B-A3B-NVFP4) — our mixed-precision NVFP4 + MXFP8 checkpoint (v1.3 default)
- [local-inference-lab](https://huggingface.co/local-inference-lab) for the original NVFP4 reference checkpoint (used through v1.2)
- [vLLM](https://github.com/vllm-project/vllm) for the `qwen4` image
- [picom-codenv](https://github.com/picom-codenv/qwen4-35b-dgx-spark-sglang) for the GB10 Cortex-X925 P-core pinning (`--cpuset-cpus="5-9,15-19"`) optimization
- [prestonlogan](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark) for the quantized MTP draft head idea
- [tonyd2wild](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark) for the Engram-on-SSD option
- Recipe layout inspired by [MiaAI-Lab](https://github.com/MiaAI-Lab)'s DGX Spark recipes

Tested and maintained by **Hisyam Nasir**. Benchmarks are from one DGX Spark at home; your numbers may differ.

## License

MIT for the scripts in this repository. The model weights keep their own license (Apache-2.0).
