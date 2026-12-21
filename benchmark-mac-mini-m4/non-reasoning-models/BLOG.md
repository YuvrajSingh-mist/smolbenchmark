---
title: '[DRAFT] Dense LLM Benchmark: Mac Mini M4 16GB'
date: 2026-10-08
permalink: /posts/mac-mini-m4-non-reasoning-benchmark/
author_profile: false
excerpt: "8 dense instruction-tuned LLMs on a Mac Mini M4 16GB across llama.cpp, Ollama, and MLX-LM. Gemma-3-4B hits 38.43 tok/s and 3.23 tok/J under MLX-LM at 4K context; Qwen3-4B holds ~30–31 tok/s with near-zero early stopping."
header:
  image: /images/blogs/mac-mini-m4-non-reasoning-benchmark/preview.png
  teaser: /images/blogs/mac-mini-m4-non-reasoning-benchmark/preview.png
  og_image: /images/blogs/mac-mini-m4-non-reasoning-benchmark/preview.png
  og_image_width: 1200
  og_image_height: 1855
  og_image_alt: "Mac Mini M4 used for the dense LLM inference benchmark"
tags:
  - Apple Silicon
  - Benchmark
  - LLM Inference
  - Edge AI
  - llama.cpp
  - MLX
  - Ollama
  - Energy Efficiency
  - Mac Mini
---

## [DRAFT] Three Backends × Eight Models: llama.cpp vs Ollama vs MLX-LM

**Platform:** Mac Mini M4 16GB  
**CPU:** 10-core Apple M4 · **GPU:** 10-core Apple M4 (Metal) · **Neural Engine:** 16-core (unused by any backend under test)  
**Memory:** 16 GB unified LPDDR5 shared CPU+GPU+ANE · **OS:** macOS Sequoia  
**Backends:** llama.cpp Metal (`-ngl 99 --parallel 1 -fa 1 --no-cache-prompt --cache-ram 0`, no `--ignore-eos`) · Ollama (same GGUFs) · MLX-LM (`mlx_lm.server`, 4-bit, `--prompt-cache-size 0 --decode-concurrency 1`)  
**Runs:** llama.cpp — **8 models, 117 cells** · Ollama — **8 models, 117 cells** · MLX-LM — **7 models, 105 cells** (**339 cells total**)  
**Sweep:** prompt ∈ {256, 512, 1024, 2048, **4096**} tok × gen ∈ {256, 512, **1024**} tok × **20 reqs/combo**  
**Concurrency:** 1 (single-user)  
**Canonical cell:** ctx=4096, gen=1024 — longest prompt and longest generation in this sweep  
**Key metric:** **[output tok/J](#appendix-i3)** = [`OSL`](#appendix-i1) ÷ ([`decode_power_W`](#appendix-i2) × [`p50_decode_s`](#appendix-i1)) — decode-phase energy only

**Raw data on Hugging Face** — complete per-cell exports (`profile_export_aiperf.json`, `profile_export.jsonl`, `powermetrics.log`, `rss.log`, server logs, and `report.md`):

| Backend | Dataset | Models | Cells |
|---------|---------|-------:|------:|
| llama.cpp | [`YuvrajSingh9886/mac-mini-m4-non-reasoning-benchmark-llamacpp`](https://huggingface.co/datasets/YuvrajSingh9886/mac-mini-m4-non-reasoning-benchmark-llamacpp) | 8 | 117 |
| Ollama | [`YuvrajSingh9886/mac-mini-m4-non-reasoning-benchmark-ollama`](https://huggingface.co/datasets/YuvrajSingh9886/mac-mini-m4-non-reasoning-benchmark-ollama) | 8 | 117 |
| MLX-LM | [`YuvrajSingh9886/mac-mini-m4-non-reasoning-benchmark-mlxlm`](https://huggingface.co/datasets/YuvrajSingh9886/mac-mini-m4-non-reasoning-benchmark-mlxlm) | 7 | 105 |

<a id="table-s1"></a>
**Table S.1: Local artifact coverage by backend**

| Backend | Artifact dir | Models | Cells |
|---------|-------------|-------:|------:|
| llama.cpp | [`artifacts/mac-m4-20260620-0914/llamacpp`](artifacts/mac-m4-20260620-0914/llamacpp) | 8 | 117 |
| Ollama | [`artifacts/mac-m4-20260621-2153/ollama`](artifacts/mac-m4-20260621-2153/ollama) | 8 | 117 |
| MLX-LM | [`artifacts/mac-m4-20260713-2315/mlxlm`](artifacts/mac-m4-20260713-2315/mlxlm) | 7 | 105 |

> Code and report scripts live in [`benchmark-mac-mini-m4/non-reasoning-models`](.).

<a id="backend-caveats"></a>
> **Coverage / data-quality caveats:**
> - **Nemotron-Mini-4B** uses a 4096-token model context in the harness, so `ctx=4096` cells are skipped under llama.cpp and Ollama (12 cells each instead of 15 → 117/120).
> - **Nemotron-Mini-4B and Nemotron-Nano-8B** have no published 4-bit MLX conversions for these checkpoints, so they are absent from MLX-LM.
> - **Qwen2.5-7B-Instruct** appears only in the MLX-LM dataset (15 cells).
> - **No `--ignore-eos` on llama.cpp** (unlike the Mac MoE suite). Models that emit EOS early (notably Granite-4.1 and Nemotron) report `tok/s` and `tok/J` over shorter generations than requested.
> - **Ollama Peak RAM** from `ps` on the parent PID stays around ~51–63 MB and does not reflect model memory; Ollama RSS is excluded from memory comparisons.

---

## Executive Summary

Eight dense instruction-tuned models (3B–12B, Q4_K_M / 4-bit) were benchmarked on a 16 GB Mac Mini M4 across **llama.cpp (Metal)**, **Ollama**, and **MLX-LM** over 15 `prompt × gen` combinations (20 single-user requests per cell). All 339 cells have exact per-request prefill/decode power separation from `profile_export.jsonl` and 50 ms `powermetrics` logs.

**Key finding: MLX-LM is the energy-efficiency winner on every shared model, while throughput depends on model family.** MLX-LM draws **~1.5–2.6 W less decode power** than llama.cpp (11.6–12.3 W vs 13.8–14.9 W sweep average) and beats llama.cpp on `output tok/J` across all six shared models (`0.73×–0.97×` llama.cpp ÷ MLX-LM at `ctx=4096, gen=1024`). On `tok/s`, MLX-LM is faster on Gemma-3 and Qwen3 (`38.43` vs `35.21 tok/s` for Gemma-3-4B), while llama.cpp is faster on Granite-4.1 (`38.90` vs `34.16 tok/s` for Granite-4.1-3B).

**Backend finding: Ollama tracks llama.cpp Metal within 0.4–2.6% on decode `tok/s`** across every model at `ctx=4096, gen=1024`. Choosing between llama.cpp and Ollama on M4 comes down to packaging and prefill behavior on edge cases (Ollama prefills Granite-4.1-3B and Nemotron-Nano-8B faster at 4K), not decode speed.

**Near-full-OSL standouts at `ctx=4096, gen=1024`:**
- **Gemma-3-4B** leads on both speed and efficiency under MLX-LM (**38.43 tok/s**, **3.2287 tok/J**, OSL=935.8, −8.61% mismatch) and hits **35.21 tok/s** / **2.4644 tok/J** under llama.cpp.
- **Qwen3-4B** delivers the cleanest full-length outputs across all three backends (**30.25 tok/s** llama.cpp, **29.85** Ollama, **30.99** MLX-LM, with OSL mismatch within −0.39% to −2.82%).
- **Granite-4.1-3B** posts higher raw `tok/s` (**38.90** llama.cpp, **38.34** Ollama), but stops early at **533.6** and **363.7** tokens (−47.89% and −64.48% mismatch).

<a id="table-1"></a>
**Table 1: Canonical cell comparison across backends (ctx=4096, gen=1024)**

**llama.cpp (Metal):**

| Model | [`Output Tok/s`](#appendix-i1) | [`Output Tok/J`](#appendix-i3) | OSL | OSL mis% | Peak RAM (MB) |
|-------|-------------:|-------------:|-----:|---------:|--------------:|
| granite41-3b | 38.90† | 2.6238† | 533.6 | −47.89 | 2592 |
| gemma3-4b | **35.21** | **2.4644** | 925.4 | −9.63 | 3079 |
| qwen3-4b | 30.25 | 2.0186 | 1019.9 | −0.40 | 3370 |
| nemotron-nano-8b | 19.31† | 1.3908† | 195.6 | −80.90 | 5604 |
| qwen3-8b | 18.46 | 1.2555 | 976.2 | −4.67 | 5790 |
| granite41-8b | 16.93† | 1.0960† | 729.8 | −28.73 | 6176 |
| gemma3-12b | 12.21 | 0.7648 | 1024.0 | −0.00 | 8568 |

**Ollama:**

| Model | [`Output Tok/s`](#appendix-i1) | [`Output Tok/J`](#appendix-i3) | OSL | OSL mis% |
|-------|-------------:|-------------:|-----:|---------:|
| granite41-3b | 38.34† | 2.6370† | 363.7 | −64.48 |
| gemma3-4b | **34.33** | **2.5200** | 859.4 | −16.07 |
| qwen3-4b | 29.85 | 1.9845 | 1020.0 | −0.39 |
| nemotron-nano-8b | 19.08† | 1.2960† | 282.2 | −72.44 |
| qwen3-8b | 18.37 | 1.1970 | 986.4 | −3.68 |
| granite41-8b | 16.89† | 1.1611† | 692.7 | −32.35 |
| gemma3-12b | 12.12 | 0.8233 | 985.3 | −3.78 |

**MLX-LM (4-bit):**

| Model | [`Output Tok/s`](#appendix-i1) | [`Output Tok/J`](#appendix-i3) | OSL | OSL mis% | Peak RAM (MB) |
|-------|-------------:|-------------:|-----:|---------:|--------------:|
| gemma3-4b | **38.43** | **3.2287** | 935.8 | −8.61 | 2928 |
| granite41-3b | 34.16† | 2.7140† | 494.2 | −51.73 | 2276 |
| qwen3-4b | 30.99 | 2.3974 | 995.1 | −2.82 | 2481 |
| qwen2.5-7b | 22.16† | 1.7758† | 495.9 | −51.57 | 4355 |
| qwen3-8b | 19.17 | 1.3776 | 1022.1 | −0.19 | 4716 |
| granite41-8b | 15.86† | 1.1918† | 582.2 | −43.14 | 5144 |
| gemma3-12b | 13.09 | 1.0471 | 1011.0 | −1.26 | 2752 |

† Early-EOS models: `tok/s` and `tok/J` reflect shorter actual generations than the 1024-token target.

---

## 1. Test Setup

### 1.1 Hardware

<a id="table-2"></a>
**Table 2: Hardware configuration**

| Component | Detail |
|-----------|--------|
| Board | Mac Mini M4 (Apple Silicon Desktop) |
| CPU | Apple M4, 10-core |
| GPU | Apple M4, 10-core, Metal 3 |
| Neural Engine | 16-core (unused by any backend under test) |
| Memory | 16 GB unified LPDDR5, shared CPU + GPU + ANE |
| Storage | NVMe SSD |
| Cooling | Active internal fan; zero thermal throttling observed in any run |

### 1.2 Software Stack

<a id="table-3"></a>
**Table 3: Software stack**

| Layer | Version / Detail |
|-------|-----------------|
| Host | Mac Mini M4 16 GB, macOS Sequoia |
| llama.cpp | Metal backend (`llama-server`), `-ngl 99 --parallel 1 -c 6144 -t 1 -fa 1 --prio 2 --mlock --no-cache-prompt --cache-ram 0` (no `--ignore-eos`) |
| Ollama | Local OpenAI-compatible endpoint against matched Q4_K_M GGUFs |
| MLX-LM | `mlx_lm.server`, 4-bit MLX weights, `--prompt-cache-size 0 --decode-concurrency 1 --prompt-concurrency 1` |
| Load generator | `aiperf`, synthetic prompts (`stddev=0`, `--endpoint-type chat`, `--random-seed 42`, 20 reqs/combo) |
| Power telemetry | `sudo powermetrics --samplers cpu_power,gpu_power,thermal -i 50` (≈56 ms achieved), `Combined Power (CPU + GPU + ANE)` rail |
| RAM telemetry | `ps -o rss=` on the server PID sampled every 50 ms (`rss.log`) |
| Concurrency | **1 user, 1 request at a time** |
| Context size | `6144` tokens (`max_prompt 4096 + max_gen 1024 + 1024` headroom), except Nemotron-Mini-4B (`4096`) |

### 1.3 Models Under Test

<a id="table-4"></a>
**Table 4: Models under test**

| Model | Quant | Params | Peak RAM @ ctx=256, gen=256 (MB, llama.cpp) | Notes |
|-------|-------|-------:|--------------------------------------------:|-------|
| Granite-4.1-3B | Q4_K_M | 3B | 2582 | Dense; frequent early EOS at gen=1024 |
| Gemma-3-4B | Q4_K_M | 4B | 2898 | Dense |
| Nemotron-Mini-4B | Q4_K_M | 4B | 3450 | Dense; ctx capped at 4096; no MLX-LM |
| Qwen3-4B | Q4_K_M | 4B | 3359 | Dense; near-zero OSL mismatch |
| Qwen2.5-7B-Instruct | 4-bit | 7B | — (4355 MB @ 4K on MLX-LM) | Dense; MLX-LM dataset only |
| Nemotron-Nano-8B | Q4_K_M | 8B | 5594 | Dense; severe early EOS; no MLX-LM |
| Granite-4.1-8B | Q4_K_M | 8B | 6166 | Dense; early EOS at long gen |
| Qwen3-8B | Q4_K_M | 8B | 5778 | Dense |
| Gemma-3-12B | Q4_K_M | 12B | 8261 | Dense; largest llama.cpp footprint |

> **Quantization note:** llama.cpp and Ollama use **Q4_K_M** GGUFs; MLX-LM uses published **4-bit** MLX conversions.

### 1.4 Benchmark Methodology

- For each `model × prompt × gen` combo, `aiperf` sends 20 single-concurrency requests with synthetic prompts at the exact target token count (`stddev=0`, seed 42).
- `powermetrics` writes whole-second wall-clock timestamps on each block. Before phase classification, `generate_report.py` reconstructs sub-second sample timestamps (~56 ms resolution) by accumulating each block's `elapsed` field so decode power does not bleed into short prefill windows.
- Per-request nanosecond windows from `profile_export.jsonl` (`request_start_ns` → first token = **prefill**; first token → `request_end_ns` = **decode**) classify every `powermetrics` sample. All 339 cells across all three backends used exact per-request windows with zero fallback to combo averages.
- Each server was launched once per model, smoke-tested, and swept across all combos with prompt/KV caching disabled (`--no-cache-prompt --cache-ram 0` / `--prompt-cache-size 0`).
- **Latency percentile used throughout:** [`TTFT`](#appendix-i11), [`ITL`](#appendix-i11), and [`RL`](#appendix-i11) use **p50** over the 20 requests per combo. `p90` and `p99` are recorded in each backend's `report.md`.

---

## 2. Results: Charts

All charts overlay **llama.cpp (solid)** and **MLX-LM (dashed)** where both exist; Ollama is included in the canonical and average-power bars.

### 2.1 Throughput vs Prompt Length

`Output tok/s` at *gen=1024* across prompt lengths from 256 to 4096 tokens:

<a id="figure-1"></a>
**Figure 1: Output tok/s vs prompt length — llama.cpp (solid) vs MLX-LM (dashed) (gen=1024)**

![Tok/s vs prompt gen=1024](artifacts/charts/1_tok_s_vs_prompt_gen1024.png)

Canonical cell (`ctx=4096, gen=1024`) side-by-side comparison across all three backends:

<a id="figure-2"></a>
**Figure 2: Canonical cell: output tok/s and tok/J side by side (ctx=4096, gen=1024)**

![Canonical Cell Comparison](artifacts/charts/11_canonical_cell_comparison_ctx4096_gen1024.png)

---

### 2.2 Energy Efficiency

<a id="figure-3"></a>
**Figure 3: Output tok/J vs prompt length — llama.cpp (solid) vs MLX-LM (dashed) (gen=1024)**

![Output Tok/J vs prompt](artifacts/charts/2_tok_j_vs_prompt_gen1024.png)

Best `output tok/J` achieved per model across the 15-cell sweep (annotated with winning `ctx/gen`):

<a id="figure-4"></a>
**Figure 4: Best output tok/J per model across all combinations — llama.cpp vs MLX-LM**

![Best Output Tok/J Bar](artifacts/charts/3_best_tok_j_bar.png)

<a id="table-5"></a>
**Table 5: Canonical cell ratios — llama.cpp ÷ Ollama (ctx=4096, gen=1024)**

Values > 1.00× mean llama.cpp is higher; < 1.00× mean Ollama is higher.

| Model | `tok/s` | `tok/J` | Prefill TPS | `TTFT` | `ITL` | Decode W |
|-------|--------:|--------:|------------:|-------:|------:|---------:|
| granite41-3b | 1.01× | 0.99× | 0.57× | 1.77× | 0.99× | 1.02× |
| gemma3-4b | 1.03× | 0.98× | 1.11× | 0.90× | 0.97× | 1.05× |
| qwen3-4b | 1.01× | 1.02× | 1.02× | 0.98× | 0.99× | 1.00× |
| nemotron-nano-8b | 1.01× | 1.07× | 0.61× | 1.63× | 0.99× | 0.97× |
| qwen3-8b | 1.00× | 1.05× | 1.00× | 1.00× | 0.99× | 0.96× |
| granite41-8b | 1.00× | 0.94× | 1.01× | 0.99× | 1.00× | 1.07× |
| gemma3-12b | 1.01× | 0.93× | 1.03× | 0.97× | 0.99× | 1.08× |

<a id="table-6"></a>
**Table 6: Canonical cell ratios — llama.cpp ÷ MLX-LM (ctx=4096, gen=1024)**

Values > 1.00× mean llama.cpp is higher; < 1.00× mean MLX-LM is higher.

| Model | `tok/s` | `tok/J` | Prefill TPS | `TTFT` | `ITL` | Decode W |
|-------|--------:|--------:|------------:|-------:|------:|---------:|
| granite41-3b | **1.14×** | 0.97× | 1.00× | 1.00× | 0.88× | 1.18× |
| gemma3-4b | 0.92× | **0.76×** | 1.05× | 0.95× | 1.09× | 1.20× |
| qwen3-4b | 0.98× | **0.84×** | 1.01× | 0.99× | 1.02× | 1.16× |
| qwen3-8b | 0.96× | **0.91×** | 0.98× | 1.02× | 1.04× | 1.06× |
| granite41-8b | **1.07×** | 0.92× | 1.00× | 1.00× | 0.94× | 1.16× |
| gemma3-12b | 0.93× | **0.73×** | 1.04× | 0.96× | 1.07× | 1.28× |

> Full ratio breakdowns are in [**Appendix C**](#appendix-c).

---

### 2.3 Latency

`TTFT` p50, `ITL` p50, and total request latency (`RL` p50) at `ctx=4096, gen=1024`:

<a id="figure-5"></a>
**Figure 5: TTFT p50 vs prompt length — llama.cpp vs MLX-LM**

![TTFT vs Prompt](artifacts/charts/5_ttft_vs_prompt.png)

<a id="figure-6"></a>
**Figure 6: ITL p50 comparison — llama.cpp vs MLX-LM (ctx=4096, gen=1024)**

![ITL Comparison](artifacts/charts/8_itl_compare.png)

<a id="figure-7"></a>
**Figure 7: Request latency (E2E) p50 — llama.cpp vs MLX-LM (ctx=4096, gen=1024)**

![Request Latency Comparison](artifacts/charts/10_request_latency_compare.png)

---

### 2.4 Prefill Throughput

Prefill throughput saturates around 1024–2048 prompt tokens (~430 tok/s on Gemma-3-4B, ~359 tok/s on Qwen3-4B, ~199 tok/s on Qwen3-8B, ~131 tok/s on Gemma-3-12B under llama.cpp) and stays flat through 4096:

<a id="figure-8"></a>
**Figure 8: Prefill throughput vs prompt length — llama.cpp (gen=1024)**

![Prefill tok/s vs prompt gen=1024](artifacts/charts/EI_prefill_tput_vs_prompt_gen1024.png)

---

### 2.5 Power Draw

Average Combined (`CPU + GPU + ANE`) power across the full sweep, and peak RSS at `ctx=4096, gen=1024`:

<a id="figure-9"></a>
**Figure 9: Average Combined power draw per model across the full sweep**

![Avg Power Bar](artifacts/charts/4_avg_power_bar.png)

<a id="figure-10"></a>
**Figure 10: Peak RSS (MB) at canonical cell — llama.cpp vs MLX-LM**

![Peak RSS bar](artifacts/charts/rss_peak_canonical.png)

<a id="table-7"></a>
**Table 7: Sweep-average Total Power and Decode Power (W) across all three backends**

| Model | llama.cpp Total W | Ollama Total W | MLX-LM Total W | llama.cpp Decode W | Ollama Decode W | MLX-LM Decode W |
|-------|------------------:|---------------:|---------------:|-------------------:|----------------:|----------------:|
| gemma3-4b | 14.46 | 14.01 | **12.96** | 13.81 | 13.63 | **11.64** |
| qwen3-4b | 15.01 | 14.58 | **13.41** | 14.35 | 14.26 | **12.00** |
| qwen3-8b | 15.00 | 14.74 | **13.60** | 14.21 | 14.30 | **12.11** |
| granite41-3b | 15.32 | 14.59 | **13.58** | 14.59 | 14.48 | **11.88** |
| granite41-8b | 15.22 | 14.89 | **13.41** | 14.35 | 14.32 | **11.73** |
| gemma3-12b | 15.33 | 14.86 | **13.53** | 14.85 | 14.24 | **12.30** |
| nemotron-mini-4b | 15.74 | 14.32 | — | 14.13 | 14.48 | — |
| nemotron-nano-8b | 15.82 | 15.22 | — | 14.01 | 14.17 | — |
| qwen2.5-7b | — | — | 13.78 | — | — | 11.96 |

- During **prefill**, all three backends pull ~18.5–19.6 W on the Combined rail because prompt evaluation is compute-bound and saturates the M4 GPU.
- During **decode**, inference is memory-bandwidth-bound: MLX-LM drops to **11.64–12.30 W**, saving **~1.5–2.7 W** over llama.cpp (**13.81–14.85 W**) and Ollama (**13.63–14.48 W**).
- No model triggered thermal throttling in any of the 339 runs (verified via mid-run vs early-run p50 decode comparison).

---

## 3. Analysis

### 3.1 Higher tok/sec != efficient model (tok/J)

Peak `output tok/J` never happens at the `ctx=4096, gen=1024` canonical cell. Shorter prompt and output combinations run cooler on decode power and avoid KV-cache bandwidth overhead. Restricting llama.cpp to cells with `|OSL mismatch| < 15%`:

<a id="table-8"></a>
**Table 8: Best decode tok/J vs canonical tok/J — llama.cpp (|OSL mismatch| < 15%)**

| Model | Best `tok/J` | Best cell (`ctx / gen`) | `tok/s` at best | Canonical `tok/J` (`4096 / 1024`) |
|-------|-------------:|------------------------|----------------:|-----------------------------------:|
| granite41-3b | **3.0434** | 1024 / 256 | 43.52 | 2.6238† |
| gemma3-4b | **2.6802** | 512 / 256 | 37.09 | 2.4644 |
| qwen3-4b | **2.5961** | 256 / 512 | 37.16 | 2.0186 |
| qwen3-8b | **1.4927** | 512 / 256 | 20.84 | 1.2555 |
| granite41-8b | **1.3535** | 512 / 256 | 19.02 | 1.0960† |
| gemma3-12b | **0.9273** | 256 / 256 | 13.10 | 0.7648 |

Nemotron-Mini-4B and Nemotron-Nano-8B have zero cells with `|OSL mismatch| < 15%` in either llama.cpp or Ollama, so their `tok/J` figures (up to `2.9990` and `1.5429`) are always measured on truncated generations.

### 3.2 Best use cases for each backend

<a id="table-9"></a>
**Table 9: Recommended backend by use case**

| Use case | Recommended backend | Why |
|----------|---------------------|-----|
| Best efficiency and lowest RAM (Gemma-3 / Qwen3) | **MLX-LM** | 10–37% higher `tok/J`, 2–8% faster `tok/s`, and cuts Gemma-3-12B peak RSS from 8,568 MB to 2,752 MB |
| Maximum throughput on Granite-4.1 | **llama.cpp** | 7–14% faster `tok/s` than MLX-LM (`38.90` vs `34.16` on 3B; `16.93` vs `15.86` on 8B) |
| Broadest GGUF compatibility / drop-in CLI | **Ollama** | Within 0.4–2.6% of llama.cpp Metal on decode `tok/s` at 4K context |

### 3.3 Throughput & Context-Length Retention Summary

<a id="figure-11"></a>
**Figure 11: Context-length retention from ctx=256 to ctx=4096 at gen=1024 (llama.cpp)**

![Retention](artifacts/charts/7_retention.png)

<a id="table-10"></a>
**Table 10: Context-length retention = tok/s(ctx=4096, gen=1024) ÷ tok/s(ctx=256, gen=1024)**

| Model | llama.cpp @256 | llama.cpp @4096 | llama.cpp Ret | Ollama Ret | MLX-LM Ret |
|-------|---------------:|----------------:|--------------:|-----------:|-----------:|
| gemma3-12b | 12.81 | 12.21 | **95.3%** | **95.5%** | **95.8%** |
| gemma3-4b | 36.94 | 35.21 | **95.3%** | **95.4%** | **96.2%** |
| nemotron-nano-8b | 21.35† | 19.31† | 90.4%† | 90.1%† | — |
| qwen3-8b | 20.68 | 18.46 | 89.3% | 89.6% | 87.6% |
| granite41-8b | 19.05† | 16.93† | 88.9%† | 89.0%† | 88.7%† |
| granite41-3b | 44.40† | 38.90† | 87.6%† | 87.9%† | 81.4%† |
| qwen3-4b | 36.59 | 30.25 | 82.7% | 82.8% | 79.8% |
| qwen2.5-7b | — | — | — | — | 92.4%† |

- Across `256 → 4096`, all three backends retain **~80–96%** of short-context decode speed. Gemma-3 models hold up best (~95–96%), while Qwen3-4B drops to ~80–83%.

### 3.4 Latency Characteristics

At `ctx=4096, gen=1024` under llama.cpp:

| Model | `TTFT` p50 (ms) | `ITL` p50 (ms) | `RL` p50 (ms) | Prefill share of E2E |
|-------|----------------:|---------------:|--------------:|---------------------:|
| gemma3-4b | 9,487.3 | 28.40 | 36,672.2 | 25.9% |
| qwen3-4b | 12,095.4 | 33.06 | 45,785.3 | 26.4% |
| qwen3-8b | 21,195.9 | 54.16 | 76,377.2 | 27.8% |
| gemma3-12b | 31,328.7 | 81.89 | 115,103.4 | 27.2% |

- `TTFT` scales linearly with prompt length across all models (~2.4 s at 256 tokens → ~31.3 s at 4096 tokens for Gemma-3-12B; ~0.73 s → ~9.5 s for Gemma-3-4B).
- `ITL` scales primarily with active parameter size (~26–33 ms for 3B–4B, ~52–59 ms for 8B, ~76–82 ms for 12B) and edges up only slightly from 256 to 4096 context.

### 3.5 Best Total tok/J per Model - Ranked by model size (llama.cpp)

Using `total_tok_J = (ISL + OSL) ÷ (Total_W × RL_p50_s)`:

<a id="table-11"></a>
**Table 11: Best Total tok/J per model across all 15 combos — llama.cpp**

| Model | Params | Best Total `tok/J` | At `ctx / gen` | OSL (mis%) |
|-------|-------:|-------------------:|----------------|-----------:|
| gemma3-4b | 4B | **16.3** | 4096 / 256 | 255.9 (−0.02%) |
| granite41-3b | 3B | **15.4** | 4096 / 256 | 228.0 (−10.94%) |
| qwen3-4b | 4B | **13.2** | 4096 / 256 | 254.0 (−0.78%) |
| qwen3-8b | 8B | **7.6** | 4096 / 256 | 253.9 (−0.80%) |
| granite41-8b | 8B | **6.8** | 4096 / 256 | 256.1 (+0.02%) |
| gemma3-12b | 12B | **5.0** | 4096 / 256 | 256.0 (0.00%) |
| nemotron-nano-8b | 8B | 10.1† | 4096 / 256 | 125.4 (−51.02%) |
| nemotron-mini-4b | 4B | 29.9† | 2048 / 1024 | 91.1 (−91.10%) |

Every full-output model peaks on `total tok/J` at `ctx=4096, gen=256`, because prefill processes 4,096 tokens at ~131–430 tok/s while decode runs at 12–39 tok/s — so long prompts with shorter outputs maximize total `(ISL + OSL)` tokens per joule.

### 3.6 Energy Efficiency: Decode tok/J and Total tok/J

At `ctx=4096, gen=1024`, energy per output token (`mJ_per_output_tok = 1000 ÷ decode_tok_J`) shows the MLX-LM efficiency gap clearly:
- **Gemma-3-4B:** `309.7 mJ/tok` (MLX-LM) vs `405.8 mJ/tok` (llama.cpp) and `396.8 mJ/tok` (Ollama).
- **Qwen3-4B:** `417.1 mJ/tok` (MLX-LM) vs `495.4 mJ/tok` (llama.cpp) and `503.9 mJ/tok` (Ollama).
- **Qwen3-8B:** `725.9 mJ/tok` (MLX-LM) vs `796.5 mJ/tok` (llama.cpp) and `835.4 mJ/tok` (Ollama).
- **Gemma-3-12B:** `955.0 mJ/tok` (MLX-LM) vs `1307.5 mJ/tok` (llama.cpp) and `1214.6 mJ/tok` (Ollama).

### Key findings:

1. **MLX-LM cuts decode power by ~1.5–2.7 W** across every shared model, raising `decode tok/J` by **3–37%** at `ctx=4096, gen=1024`.
2. **Model size drives decode energy cost:** 3B–4B models need ~310–504 mJ per output token at 4K context; 8B–12B models need ~726–1308 mJ per output token.
3. **llama.cpp and Ollama are functionally tied on decode:** every shared model sits within `1.00×–1.03×` on `tok/s` at `ctx=4096, gen=1024`.

### The MLX-LM Efficiency Sweet Spot

On Gemma-3-4B (`ctx=4096, gen=1024`), MLX-LM combines **9% higher throughput** (`38.43` vs `35.21 tok/s`) with **17% lower decode power** (`11.88 W` vs `14.28 W`), compounding into a **31% `tok/J` advantage** (`3.2287` vs `2.4644`). On Gemma-3-12B, MLX-LM adds **7% higher throughput** (`13.09` vs `12.21 tok/s`) and **22% lower decode power** (`12.53 W` vs `15.98 W`), yielding **37% higher `tok/J`** (`1.0471` vs `0.7648`) while holding peak RSS at **2,752 MB** instead of **8,568 MB**.

---

## 4. Backend Comparison: llama.cpp vs Ollama vs MLX-LM

### 4.1 Throughput and Efficiency Head-to-Head

<a id="table-12"></a>
**Table 12: Three-backend comparison at ctx=4096, gen=1024 (shared models)**

| Model | llama.cpp `tok/s` | Ollama `tok/s` | MLX-LM `tok/s` | llama.cpp `tok/J` | Ollama `tok/J` | MLX-LM `tok/J` |
|-------|------------------:|---------------:|---------------:|------------------:|---------------:|---------------:|
| granite41-3b | **38.90**† | 38.34† | 34.16† | 2.6238† | 2.6370† | **2.7140**† |
| gemma3-4b | 35.21 | 34.33 | **38.43** | 2.4644 | 2.5200 | **3.2287** |
| qwen3-4b | 30.25 | 29.85 | **30.99** | 2.0186 | 1.9845 | **2.3974** |
| qwen3-8b | 18.46 | 18.37 | **19.17** | 1.2555 | 1.1970 | **1.3776** |
| granite41-8b | **16.93**† | 16.89† | 15.86† | 1.0960† | 1.1611† | **1.1918**† |
| gemma3-12b | 12.21 | 12.12 | **13.09** | 0.7648 | 0.8233 | **1.0471** |

### 4.2 Key Observations

1. **Early-EOS / OSL Mismatch Caveat:**

<a id="figure-12"></a>
**Figure 12: OSL mismatch % heatmap at gen=1024 — llama.cpp**

![OSL mismatch](artifacts/charts/osl_mismatch_llamacpp_gen1024.png)

Because this harness did not pass `--ignore-eos`, Granite-4.1-3B (`−47.9%` to `−67.5%` mismatch at gen=1024), Granite-4.1-8B (`−28.7%` to `−45.5%`), Nemotron-Mini-4B (`−91.1%` to `−96.9%`), and Nemotron-Nano-8B (`−80.9%` to `−93.9%`) stop far short of 1,024 tokens. Qwen3-4B (`−0.34%` to `−0.40%`), Qwen3-8B (`−0.37%` to `−4.67%`), and Gemma-3-12B (`0.00%` to `−4.21%`) reliably generate the full target.

2. **Ollama prefill anomaly on Granite-4.1-3B and Nemotron-Nano-8B:** At `ctx=4096`, Ollama prefills Granite-4.1-3B at `698.9 tok/s` (`5.86 s` TTFT) vs llama.cpp's `395.7 tok/s` (`10.35 s` TTFT), and Nemotron-Nano-8B at `316.5 tok/s` (`12.94 s`) vs `194.6 tok/s` (`21.05 s`). All other models are within `1.00×–1.11×`.

3. **Memory footprint:** MLX-LM uses **16–68% less peak RSS** than llama.cpp at `ctx=4096, gen=1024` across every shared model (most dramatically on Gemma-3-12B: `2,752 MB` vs `8,568 MB`).

---

## 5. Conclusion

### What These Numbers Mean for Local Inference on Apple Silicon

- **Qwen3-4B** is the most reliable all-rounder across all three backends: ~30–31 tok/s at 4K context with virtually zero early stopping (`−0.4%` to `−2.8%` mismatch).
- **Gemma-3-4B** is the fastest and most efficient near-full-output 4B model, reaching **38.43 tok/s** and **3.23 tok/J** under MLX-LM (`35.21 tok/s` / `2.46 tok/J` under llama.cpp).
- **Gemma-3-12B** runs comfortably inside 16 GB unified memory at ~12–13 tok/s, with MLX-LM shrinking peak RSS to **2.75 GB** (vs **8.57 GB** on llama.cpp).

### The Clear Winner: MLX-LM on Efficiency, Model-Dependent on Speed

MLX-LM wins **output tok/J** on every shared model and **tok/s** on Gemma-3 and Qwen3. llama.cpp holds the speed edge on Granite-4.1 (`1.07×–1.14×`).

### Backend: When to Choose Ollama vs llama.cpp vs MLX-LM

- Choose **MLX-LM** for Apple Silicon efficiency, lower memory usage, and Gemma-3 / Qwen3 throughput.
- Choose **llama.cpp** for Granite-4.1 throughput, GGUF parity across platforms, or exact `--ignore-eos` control.
- Choose **Ollama** when you want simple model management without giving up meaningful decode speed (within 1–3% of llama.cpp).

### What Is Not Yet Benchmarked

- Multi-user concurrency (`--parallel > 1` / `decode-concurrency > 1`)
- Apple Neural Engine offload (unused by all three stacks)
- Forced exact OSL on llama.cpp (`--ignore-eos`) for strict parity with the Mac MoE suite
- Nemotron checkpoints on MLX-LM (no matching 4-bit MLX weights available)

---

<a id="appendix-a"></a>
## Appendix A: Full 3-Backend Comparison (ctx=4096, gen=1024)

All 7 models with `ctx=4096, gen=1024` runs are summarized in [Table 1](#table-1) and [Table 12](#table-12). Full 15-cell per-backend tables are stored in each dataset's `report.md` on Hugging Face.

---

<a id="appendix-b"></a>
## Appendix B: Thermal & Memory (RSS) Summary - All Backends

macOS `powermetrics` on M4 does not expose per-core junction temperature (°C), so throttling is evaluated by comparing second-half vs first-half p50 decode throughput within each combo. **Zero cells throttled** across all 339 runs. Sweep-average Combined power and Peak RAM (RSS) are listed in [Table 7](#table-7) and [Figure 10](#figure-10).

---

<a id="appendix-c"></a>
## Appendix C: llama.cpp vs Ollama vs MLX-LM - Backend Ratio Tables

### C.1 Prefill throughput ratio - llama.cpp ÷ Ollama and llama.cpp ÷ MLX-LM

See the `Prefill TPS` columns in [Table 5](#table-5) and [Table 6](#table-6). At `ctx=4096, gen=1024`, llama.cpp and MLX-LM are within `0.98×–1.05×` on every shared model; llama.cpp and Ollama are within `1.00×–1.11×` except Granite-4.1-3B (`0.57×`) and Nemotron-Nano-8B (`0.61×`).

### C.2 TTFT, ITL and Power ratios - llama.cpp ÷ Ollama and llama.cpp ÷ MLX-LM

See `TTFT`, `ITL`, and `Decode W` in [Table 5](#table-5) and [Table 6](#table-6). `ITL` ratios mirror `1 / tok/s` ratios (`0.97×–1.00×` vs Ollama; `0.88×–1.09×` vs MLX-LM), while `Decode W` is `1.06×–1.28×` higher on llama.cpp than MLX-LM.

---

<a id="appendix-d"></a>
## Appendix D: Prefill / Decode / Total tok/J: Summary

### D.1 Prefill tok/J

At `ctx=4096, gen=1024` (llama.cpp), prefill efficiency scales with prefill throughput because `Prefill W` stays nearly constant (~18.5–18.7 W): Gemma-3-4B hits ~23.3 input tok/J (`431.7 tok/s ÷ 18.51 W`), Qwen3-4B ~18.1, Qwen3-8B ~10.4, and Gemma-3-12B ~7.0.

### D.2 Decode tok/J

Full decode `tok/J` curves across prompt lengths (`gen=1024`) and per-model peaks are shown in [Figure 3](#figure-3), [Figure 4](#figure-4), and [Table 8](#table-8).

### D.3 Total tok/J

Per-model peak `total tok/J = (ISL + OSL) ÷ (Total_W × RL_p50_s)` is listed in [Table 11](#table-11).

---

<a id="appendix-e"></a>
## Appendix E: Request Latency (E2E): Summary

End-to-end `RL` p50 at `ctx=4096, gen=1024` is charted in [Figure 7](#figure-7) and tabulated in §3.4 (`36.7 s` Gemma-3-4B, `45.8 s` Qwen3-4B, `76.4 s` Qwen3-8B, `115.1 s` Gemma-3-12B on llama.cpp; `35.7 s`, `45.2 s`, `74.1 s`, `110.6 s` on MLX-LM).

---

<a id="appendix-f"></a>
## Appendix F: TTFT: Summary

`TTFT` p50 across prompt lengths is charted in [Figure 5](#figure-5) and scales linearly with prompt length.

---

<a id="appendix-g"></a>
## Appendix G: ITL: Summary

`ITL` p50 at `ctx=4096, gen=1024` is charted in [Figure 6](#figure-6) (`28.40–81.89 ms` llama.cpp; `26.02–76.39 ms` MLX-LM for full-output models).

---

<a id="appendix-h"></a>
## Appendix H: Prefill Throughput: Summary

Prefill throughput across prompt lengths (`gen=1024`) is charted in [Figure 8](#figure-8).

---

<a id="appendix-i"></a>
## Appendix I: All Metrics, Formulas, and Calculation Methods

<a id="appendix-i1"></a>
### I.1 Raw inputs from aiperf and powermetrics

| Symbol | Source | Definition |
|--------|--------|------------|
| `ISL` | aiperf `input_sequence_length.avg` | Input tokens processed per request |
| `OSL` | aiperf `output_sequence_length.p50` | Median output tokens generated per request |
| `TTFT` | aiperf `time_to_first_token.p50` (ms) | Median time from request sent to first output token |
| `ITL` | aiperf `inter_token_latency.p50` (ms) | Median time between consecutive output tokens |
| `RL` | aiperf `request_latency.p50` (ms) | Median total wall time per request |
| `tok_s` | aiperf `output_token_throughput_per_user.p50` | Output tokens/sec, single user |
| `prefill_tps` | aiperf `prefill_throughput_per_user.p50` | Input tokens/sec during prefill |
| `p50_decode_s` | computed | `(RL - TTFT) / 1000` (or per-request `profile_export.jsonl` decode window) |
| `Combined_mW` | `powermetrics` | `Combined Power (CPU + GPU + ANE)` in mW, sampled at `-i 50` (≈56 ms achieved) |

<a id="appendix-i2"></a>
### I.2 Power

`Prefill W` and `Decode W` are the medians of `powermetrics` samples (`Combined_mW / 1000`) whose reconstructed sub-second timestamps fall inside per-request prefill (`request_start_ns` → first token) and decode (first token → `request_end_ns`) windows from `profile_export.jsonl`.

<a id="appendix-i3"></a>
### I.3 Output tok/J (main efficiency metric)

```
output_tok_J = OSL_p50 / (Decode_W × p50_decode_s)
```

<a id="appendix-i4"></a>
### I.4 Request latency energy

```
total_J = Total_W × (RL_p50 / 1000)
```

<a id="appendix-i5"></a>
### I.5 Prefill and decode energy

```
prefill_J = Prefill_W × (TTFT_p50 / 1000)
decode_J  = Decode_W  × p50_decode_s
```

<a id="appendix-i6"></a>
### I.6 Phase tok/J metrics

```
prefill_tok_J = ISL / prefill_J
decode_tok_J  = OSL_p50 / decode_J
total_tok_J   = (ISL + OSL_p50) / total_J
```

<a id="appendix-i7"></a>
### I.7 mJ per output token

```
mJ_per_output_tok = 1000 / decode_tok_J
```

<a id="appendix-i8"></a>
### I.8 Prefill throughput

Direct aiperf `prefill_throughput_per_user.p50`.

<a id="appendix-i9"></a>
### I.9 Context-length retention ratios

```
retention_% = tok_s(ctx=4096, gen=1024) / tok_s(ctx=256, gen=1024) × 100
```

<a id="appendix-i10"></a>
### I.10 Best total tok/J per model

Maximum `total_tok_J` observed across all 15 `(ctx, gen)` cells per model.

<a id="appendix-i11"></a>
### I.11 TTFT, ITL, RL percentiles

Direct aiperf `p50` (with `p90` and `p99` stored in each backend's `report.md`).

<a id="appendix-i12"></a>
### I.12 Energy caveat: sub-second powermetrics reconstruction

Because `powermetrics` stamps blocks with whole-second wall-clock times, `generate_report.py` reconstructs ~56 ms sample timestamps using each block's `elapsed` field before matching against `profile_export.jsonl` windows. All 339 cells had exact window matches.

<a id="appendix-i13"></a>
### I.13 Power, temperature, and Peak RAM (RSS)

`Peak RAM (MB)` is the maximum `ps -o rss=` sample (50 ms interval) during the combo window. Ollama parent-PID RSS (~51–63 MB) does not capture runner memory and is omitted.

---

## Power Measurement Methodology Note

All **tok/J** and power figures use the **Combined (CPU + GPU + ANE)** rail from macOS `powermetrics` (`-i 50`, ≈56 ms achieved).

> **Method:** `tok/J = OSL_p50 ÷ (Decode_W × p50_decode_s)` — decode-phase energy only, using per-request windows from `profile_export.jsonl` across all 339 cells (`llamacpp` 117, `ollama` 117, `mlxlm` 105).
