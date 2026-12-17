---
title: 'Tiny LLM Benchmark: Raspberry Pi 5'
date: 2026-07-14
permalink: /posts/raspberry-pi-5-tiny-llm-benchmark/
author_profile: false
published: false
excerpt: "8 small dense LLMs on a Raspberry Pi 5 under llama.cpp and Ollama. LFM2.5-350M leads the long cell at 7.45 tok/s; llama.cpp is ~1.7–2.4× faster than Ollama where both have ≥18 valid requests."
header:
  image: /images/blogs/raspberry-pi-5-tiny-llm-benchmark/preview.png
  teaser: /images/blogs/raspberry-pi-5-tiny-llm-benchmark/preview.png
  og_image: /images/blogs/raspberry-pi-5-tiny-llm-benchmark/preview.png
  og_image_width: 1200
  og_image_height: 1855
  og_image_alt: "Raspberry Pi 5 used for the tiny LLM inference benchmark"
tags:
  - Raspberry Pi
  - Benchmark
  - LLM Inference
  - Edge AI
  - llama.cpp
  - Ollama
  - Energy Efficiency
  - ARM
---

## Eight Tiny Dense Models × Two Backends on Raspberry Pi 5

**Platform:** Raspberry Pi 5  
**CPU:** 4-core Arm Cortex-A76 @ 2.4 GHz (force_turbo / performance governor for the run) · **GPU:** VideoCore VII (unused for GGUF decode here)  
**Memory:** 8 GB LPDDR4X (board class used for this run) · **OS:** Raspberry Pi OS  
**Backends:** llama.cpp (CPU, BLIS/FLAME build, 4 ggml threads) · Ollama **v0.24.0** (same GGUFs)  
**Runs:** llama.cpp - **8 models**, **96 cells**. Ollama - **8 models**, **96 cells** (Gemma-3-4B attempted under llama.cpp but produced no complete cell tree; see [caveats](#backend-caveats))  
**Sweep:** prompt ∈ {128, 512, 1024, **2048**} tok × gen ∈ {64, 128, **256**} tok × **20 reqs/combo**  
**Concurrency:** 1 (single-user)  
**Canonical cell:** ctx=2048, gen=256 - the longest-context, longest-generation point in this sweep  
**Key metric:** **[output tok/J](#appendix-i3)** = [`tok/s`](#appendix-i1) ÷ [`avg_power_W`](#appendix-i2) - whole-combo average PMIC rail-sum power (not Mac-style decode-phase energy)

**Raw data on Hugging Face:**

| Backend | Dataset | Models | Cells |
|---------|---------|-------:|------:|
| llama.cpp | [`YuvrajSingh9886/raspberry-pi5-benchmark-llamacpp`](https://huggingface.co/datasets/YuvrajSingh9886/raspberry-pi5-benchmark-llamacpp) | 8 | 96 |
| Ollama | [`YuvrajSingh9886/raspberry-pi5-benchmark-ollama`](https://huggingface.co/datasets/YuvrajSingh9886/raspberry-pi5-benchmark-ollama) | 8 | 96 |

[Table S.1](#table-s1) lists the local artifact dirs used for this report.

<a id="table-s1"></a>
**Table S.1: Benchmark artifact coverage by backend**

| Backend | Artifact dir | Models | Cells |
|---------|-------------|-------:|------:|
| llama.cpp | [`artifacts/blog-all-20260608-0153/llamacpp`](artifacts/blog-all-20260608-0153/llamacpp) | 8 | 96 |
| Ollama | [`artifacts/blog-all-20260712-1705/ollama`](artifacts/blog-all-20260712-1705/ollama) | 8 | 96 |

> Code lives in [`benchmark-raspberrypi5`](.). Chart PNGs used below are under [`artifacts/charts/`](artifacts/charts/).

<a id="backend-caveats"></a>
> **Coverage / data-quality caveats:**
> - **Gemma-3-4B** left a `gemma3-4b-server.log` under the llama.cpp run but **no** `gemma3-4b/` cell tree in the final 96-cell set. It is not ranked below.
> - **tok/J formula differs from Mac Mini blogs.** Here `tok/J = tok/s ÷ avg_power_W` over the whole aiperf window (Pi PMIC rail sum). Mac MoE / Mac non-reasoning use decode-phase energy. **Do not cross-compare tok/J across those formulas.**
> - **Ollama under-sampled cells** (request count &lt; 18) are excluded from rankings and dual-backend charts: `gemma3-1b` gen256/ctx2048 (n=1), `qwen3-0.6b` gen256/ctx2048 (n=1), `llama3.2-1b` gen256/ctx2048 (n=2), plus two near-miss cells (`qwen3-0.6b` gen256/ctx1024 n=15; `smollm2-360m` gen128/ctx2048 n=16). Their report rows still exist in the HF dataset.
> - **OSL mismatch** is common on short models (early EOS). Prefer near-zero mismatch when quoting a gen=256 result.


## Executive Summary

Eight tiny dense instruction-tuned models were swept on a clock-locked Raspberry Pi 5 under **llama.cpp (CPU)** and **Ollama v0.24.0**, for **12** prompt × generation combinations each (target 20 requests per combo). The longest cell is **ctx=2048, gen=256**.

On complete llama.cpp cells, **LFM2.5-350M** leads the canonical cell at **7.45 [tok/s](#appendix-i1)** / **0.843 [tok/J](#appendix-i3)**. SmolLM2-135M is second there (**6.72 [tok/s](#appendix-i1)**, **0.774 [tok/J](#appendix-i3)**) and has the best short-context [tok/J](#appendix-i3) in the suite (**1.157** at ctx=128, gen=64). LFM2.5-1.2B is the cleanest near-full-OSL mid-size model at the canonical cell (**4.85 [tok/s](#appendix-i1)**, OSL mismatch **−0.04 %**).

Where both canonical cells have ≥18 requests, llama.cpp ÷ Ollama [tok/s](#appendix-i1) ratios at ctx=2048, gen=256 are: LFM2.5-350M **2.38×**, LFM2.5-1.2B **2.24×**, Qwen2.5-0.5B **1.83×**, SmolLM2-135M **1.82×**, SmolLM2-360M **1.67×**. Ollama draws less average PMIC power (~6.8–7.6 W vs ~8.7–9.5 W), which does not close the [tok/J](#appendix-i3) gap on those pairs.

**Short-context standouts (llama.cpp, ctx=128, gen=256):**
- **SmolLM2-135M** - **9.18 [tok/s](#appendix-i1)**, [tok/J](#appendix-i3)=1.057 (OSL mis −18.7 %)
- **LFM2.5-350M** - **8.79 [tok/s](#appendix-i1)**, [tok/J](#appendix-i3)=0.993 (OSL mis −8.3 %)
- **LFM2.5-1.2B** - **5.51 [tok/s](#appendix-i1)** with a smaller OSL miss (−3.9 %)

Canonical-cell tables: [Table 1](#table-1) llama.cpp (all 8, n=20), [Table 2](#table-2) Ollama (valid n≥18 only).

<a id="table-1"></a>
**Table 1: Throughput and efficiency at the canonical cell (ctx=2048, gen=256) - llama.cpp (n=20)**

| Model | <a href="#appendix-i1" style="color:inherit;text-decoration:none"><code>Output Tok/s</code></a> | <a href="#appendix-i3" style="color:inherit;text-decoration:none"><code>Output Tok/J</code></a> | Power (W) | OSL | OSL mis% | TTFT p50 (ms) | ITL p50 (ms) |
|-------|-------------:|-------------:|----------:|-----:|---------:|--------------:|-------------:|
| lfm2.5-350m  | **7.45** | **0.843** | 8.85 | 235.8 | −7.87 | 14109.4 | 151.01 |
| smollm2-135m | 6.72 | 0.774 | 8.68 | 229.6 | −10.33 | 33557.6 | 199.06 |
| qwen2.5-0.5b | 4.86 | 0.535 | 9.09 | 178.5 | −30.27 | 47535.1 | 237.06 |
| lfm2.5-1.2b  | 4.85 | 0.515 | 9.43 | 255.9 | −0.04 | 47206.1 | 216.81 |
| smollm2-360m | 3.97 | 0.454 | 8.74 | 181.5 | −29.10 | 19950.3 | 290.20 |
| llama3.2-1b  | 3.97 | 0.420 | 9.45 | 256.1 | +0.04 | 49892.8 | 262.58 |
| gemma3-1b    | 3.69 | 0.397 | 9.29 | 255.9 | −0.04 | 64485.3 | 292.31 |
| qwen3-0.6b   | 2.48 | 0.283 | 8.78 | 254.0 | −0.78 | 30034.5 | 422.16 |

<a id="table-2"></a>
**Table 2: Same cell, Ollama (n≥18 only)**

| Model | <a href="#appendix-i1" style="color:inherit;text-decoration:none"><code>Output Tok/s</code></a> | <a href="#appendix-i3" style="color:inherit;text-decoration:none"><code>Output Tok/J</code></a> | Power (W) | OSL | OSL mis% | n |
|-------|-------------:|-------------:|----------:|-----:|---------:|--:|
| smollm2-135m | **3.70** | **0.526** | 7.03 | 237.8 | −7.11 | 20 |
| lfm2.5-350m  | 3.13 | 0.455 | 6.87 | 219.9 | −14.08 | 20 |
| qwen2.5-0.5b | 2.65 | 0.354 | 7.49 | 226.8 | −11.39 | 20 |
| smollm2-360m | 2.38 | 0.339 | 7.02 | 204.5 | −20.12 | 20 |
| lfm2.5-1.2b  | 2.17 | 0.297 | 7.31 | 247.6 | −3.30 | 20 |

> Excluded from Table 2 (n&lt;18): gemma3-1b, qwen3-0.6b, llama3.2-1b at this cell. Their HF JSON still records the incomplete runs.

‡ [Output tok/J](#appendix-i3) = [`tok/s`](#appendix-i1) ÷ [`avg_power_W`](#appendix-i2).

## 1. Test Setup

### 1.1 Hardware

<a id="table-3"></a>
**Table 3: Hardware configuration**

| Component | Detail |
|-----------|--------|
| Board | Raspberry Pi 5 |
| CPU | Broadcom BCM2712, 4× Cortex-A76 |
| Clock | `arm_freq=2400`, `force_turbo=1`, `scaling_governor=performance` (see README) |
| Memory | 8 GB LPDDR4X class board used for this run |
| Storage | NVMe / SD as configured on the host |
| Cooling | Active cooling recommended; throttling checked via `vcgencmd get_throttled` |

### 1.2 Software Stack

<a id="table-4"></a>
**Table 4: Software stack**

| Layer | Version / Detail |
|-------|-----------------|
| OS | Raspberry Pi OS |
| llama.cpp | CPU build with BLIS (`GGML_BLAS_VENDOR=FLAME`), `LLAMA_ARG_THREADS=4`, BLIS/OpenBLAS/OMP thread caps = 1 |
| Ollama | **v0.24.0** (required; 0.30.x rejects several of these GGUFs) |
| Load generator | `aiperf`, synthetic prompts at exact token counts, 20 requests/combo target |
| Power | `vcgencmd pmic_read_adc` every 500 ms → per-combo `power.log` (rail-sum; EXT5V current not sensed) |
| Concurrency | 1 |

> PMIC logging undercounts wall power by roughly regulator losses (~10–15%). Relative model/backend comparisons stay valid; treat absolute watts as approximate.

### 1.3 Models Under Test

<a id="table-5"></a>
**Table 5: Models under test (complete 96-cell sets)**

| Model | Quant | Notes |
|-------|-------|-------|
| SmolLM2-135M-Instruct | Q4_K_M | Smallest; best short-context [tok/J](#appendix-i3) under llama.cpp |
| SmolLM2-360M-Instruct | Q8_0 | |
| Qwen2.5-0.5B-Instruct | Q4_K_M | Frequent early EOS at gen=256 |
| Qwen3-0.6B | Q8_0 | Slowest canonical llama.cpp cell |
| LFM2.5-350M | Q4_K_M | Canonical llama.cpp leader |
| LFM2.5-1.2B-Instruct | Q4_K_M | Near-full OSL at canonical |
| Llama-3.2-1B-Instruct | Q4_K_M | Full OSL at canonical under llama.cpp |
| Gemma-3-1B-it | Q4_K_M | Full OSL at canonical under llama.cpp |

Gemma-3-4B is in the harness model table but not in the completed llama.cpp/Ollama 96-cell trees for these artifact dirs.

<a id="section-14"></a>
### 1.4 Benchmark Methodology

- Each combo: 20 single-concurrency aiperf requests (unless the server dropped requests; see [caveats](#backend-caveats)).
- Power: average PMIC rail-sum watts over the combo window from that combo's `power.log` (fallback: run-wide log + timing windows for older layouts).
- [`tok/J`](#appendix-i3) = [`tok/s`](#appendix-i1) / [`avg_power_W`](#appendix-i2).
- Latency charts use **p50** TTFT / ITL / RL from aiperf.
- Clocks locked per README before the run; `vcgencmd get_throttled` recorded in the harness logs.

<a id="section-2"></a>
## 2. Results: Charts

Dual-backend charts omit Ollama cells with n&lt;18 so a one-request outlier cannot invent a ranking.

<a id="section-21"></a>
### 2.1 Throughput vs Prompt Length

<a id="figure-1"></a>
**Figure 1: [Output tok/s](#appendix-i1) vs prompt length - llama.cpp (solid) vs Ollama (dashed) (gen=256, n≥18)**

![Tok/s vs prompt gen=256](artifacts/charts/1_tok_s_vs_prompt_gen256.png)

<a id="figure-2"></a>
**Figure 2: [Prefill tok/s](#appendix-i8) vs prompt length - llama.cpp (gen=256)**

![Prefill tok/s](artifacts/charts/EI_prefill_tput_vs_prompt_gen256.png)

<a id="figure-3"></a>
**Figure 3: Canonical cell [tok/s](#appendix-i1) and [tok/J](#appendix-i3), llama.cpp vs Ollama (ctx=2048, gen=256, n≥18)**

![Canonical comparison](artifacts/charts/11_canonical_cell_comparison_ctx2048_gen256.png)

---

<a id="section-22"></a>
### 2.2 Energy Efficiency

<a id="figure-4"></a>
**Figure 4: [Output tok/J](#appendix-i3) vs prompt length (gen=256, n≥18)**

![Tok/J vs prompt](artifacts/charts/2_tok_j_vs_prompt_gen256.png)

<a id="figure-4b"></a>
**Figure 4b: Best [output tok/J](#appendix-i3) per model across valid cells**

![Best tok/J](artifacts/charts/3_best_tok_j_bar.png)

<a id="table-6"></a>
**Table 6: llama.cpp ÷ Ollama ratios at the canonical cell (both n≥18)**

| Model | [Tok/s](#appendix-i1) ratio | [Tok/J](#appendix-i3) ratio |
|-------|--------:|--------:|
| lfm2.5-350m  | **2.38×** | **1.85×** |
| lfm2.5-1.2b  | 2.24× | 1.73× |
| qwen2.5-0.5b | 1.83× | 1.51× |
| smollm2-135m | 1.82× | 1.47× |
| smollm2-360m | 1.67× | 1.34× |

<a id="figure-12"></a>
**Figure 12: Backend [tok/s](#appendix-i1) ratio at the canonical cell**

![Backend ratio](artifacts/charts/12_backend_ratio_canonical.png)

---

<a id="section-23"></a>
### 2.3 Latency

<a id="figure-8"></a>
**Figure 8: [`TTFT`](#appendix-i11) p50 @ ctx=2048, gen=256**

![TTFT](artifacts/charts/5_ttft_compare.png)

<a id="figure-9"></a>
**Figure 9: [`ITL`](#appendix-i11) p50 @ ctx=2048, gen=256**

![ITL](artifacts/charts/8_itl_compare.png)

<a id="figure-10"></a>
**Figure 10: [Request latency](#appendix-i11) p50 @ ctx=2048, gen=256**

![RL](artifacts/charts/10_request_latency_compare.png)

At ctx=2048 under llama.cpp, Gemma-3-1B already spends **~64.5 s** in TTFT p50; E2E is prefill-dominated for the larger models.

---

<a id="section-25"></a>
### 2.5 Power Draw

<a id="figure-power"></a>
**Figure: Average PMIC rail-sum power across valid cells**

![Avg power](artifacts/charts/4_avg_power_bar.png)

<a id="table-7"></a>
**Table 7: Average power (W) across valid cells**

| Model | llama.cpp | Ollama |
|-------|----------:|-------:|
| smollm2-135m | 8.68 | 6.89 |
| smollm2-360m | 8.74 | 6.87 |
| qwen3-0.6b   | 8.78 | 6.97 |
| lfm2.5-350m  | 8.85 | 6.83 |
| qwen2.5-0.5b | 9.09 | 7.32 |
| gemma3-1b    | 9.29 | 7.57 |
| lfm2.5-1.2b  | 9.43 | 7.20 |
| llama3.2-1b  | 9.45 | 7.22 |

Ollama sits ~1.7–2.2 W lower on average. Combined with much lower [tok/s](#appendix-i1), its [tok/J](#appendix-i3) still trails llama.cpp on the fair canonical pairs.

## 3. Analysis

<a id="section-31"></a>
### 3.1 [Tok/s](#appendix-i1) and [tok/J](#appendix-i3) track closely on this board

Power under llama.cpp only spans ~8.7–9.5 W across these models, so the faster cells also tend to win on whole-window [tok/J](#appendix-i3). Best llama.cpp [tok/J](#appendix-i3) cells:

| Model | Best [tok/J](#appendix-i3) | Cell | [Tok/s](#appendix-i1) |
|-------|--------------------------:|------|----------------------:|
| smollm2-135m | 1.157 | ctx=128, gen=64 | 10.05 |
| lfm2.5-350m  | 1.014 | ctx=128, gen=64 | 8.97 |
| qwen2.5-0.5b | 0.620 | ctx=128, gen=128 | 5.64 |
| lfm2.5-1.2b  | 0.591 | ctx=128, gen=64 | 5.58 |
| llama3.2-1b  | 0.564 | ctx=128, gen=64 | 5.33 |

Restricting to |[OSL mismatch](#appendix-i12)| &lt; 5 % under llama.cpp, LFM2.5-350M's best is **0.996** at ctx=128, gen=128; SmolLM2-135M's best low-mismatch cell is **0.972** at ctx=512, gen=64.

<a id="section-32"></a>
### 3.2 [Context-Length Retention](#appendix-i9)

<a id="figure-7"></a>
**Figure 7: Retention tok/s(ctx=2048)/tok/s(ctx=128) at gen=256, llama.cpp**

![Retention](artifacts/charts/7_retention.png)

<a id="table-8"></a>
**Table 8: Retention (gen=256, llama.cpp)**

| Model | Tok/s @128 | Tok/s @2048 | Retention |
|-------|----------:|------------:|----------:|
| gemma3-1b    | 3.80 | 3.69 | **97.1 %** |
| lfm2.5-1.2b  | 5.51 | 4.85 | 88.0 % |
| qwen2.5-0.5b | 5.52 | 4.86 | 88.0 % |
| lfm2.5-350m  | 8.79 | 7.45 | 84.8 % |
| smollm2-360m | 5.10 | 3.97 | 77.8 % |
| llama3.2-1b  | 5.22 | 3.97 | 76.1 % |
| smollm2-135m | 9.18 | 6.72 | 73.2 % |
| qwen3-0.6b   | 3.98 | 2.48 | 62.3 % |

Gemma-3-1B barely slows from 128→2048 on decode tok/s. Qwen3-0.6B drops the most (62.3 % retention).

### 3.3 OSL Mismatch

<a id="figure-osl"></a>
**Figure: [OSL mismatch](#appendix-i12) % heatmap, gen=256 target, llama.cpp**

![OSL mismatch](artifacts/charts/osl_mismatch_llamacpp_gen256.png)

Qwen2.5-0.5B and SmolLM2-360M often stop 20–30 % early at gen=256. Llama-3.2-1B, Gemma-3-1B, LFM2.5-1.2B, and Qwen3-0.6B stay near the target at the canonical cell.

## 4. Backend Comparison: llama.cpp vs Ollama

### 4.1 Throughput

On fair canonical pairs, llama.cpp is **1.67–2.38×** the Ollama [tok/s](#appendix-i1). The LFM models show the largest gap; SmolLM2-360M the smallest among valid pairs.

### 4.2 Power and Efficiency

Ollama's lower average watts do not close the throughput gap: [tok/J](#appendix-i3) ratios still favor llama.cpp by **1.34–1.85×** on those same pairs.

<a id="section-43"></a>
### 4.3 Data-Quality Caveat: Incomplete Ollama Cells

Three Ollama canonical cells finished with n=1 or n=2 requests. Their aiperf percentiles collapse to a single sample (e.g. gemma3-1b reporting 9.40 [tok/s](#appendix-i1) at ctx=2048). Those rows remain in the dataset but are **not** used in Table 2, dual-backend charts, or ratio tables.

## 5. Conclusion

### What These Numbers Mean on a Pi 5

Across the 128–2048 prompt sweep on this locked Pi 5 (CPU-only):

- **LFM2.5-350M** leads the canonical cell under llama.cpp (**7.45 [tok/s](#appendix-i1)**, **0.843 [tok/J](#appendix-i3)**).
- **SmolLM2-135M** has the best short-context efficiency (**1.157 [tok/J](#appendix-i3)** at ctx=128, gen=64) and is second at the long cell.
- **LFM2.5-1.2B** is the best mid-size pick when you need near-full generations at ctx=2048 (OSL mis **−0.04 %**, **4.85 [tok/s](#appendix-i1)**).
- **llama.cpp** is **1.67–2.38×** Ollama v0.24.0 on fair pairs; use Ollama for packaging, not peak [tok/s](#appendix-i1) on this board.

### Practical Takeaways

1. Prefer llama.cpp for throughput and [tok/J](#appendix-i3) on Pi 5 with these GGUFs.
2. Check [OSL mismatch](#appendix-i12) and request count before quoting a cell, especially under Ollama at long context.

### What Is Not Yet Benchmarked

- Gemma-3-4B complete cells on this board
- Re-runs of the three under-sampled Ollama canonical cells
- Vulkan / GPU-assisted paths on Pi 5
- Decode-phase tok/J (Mac-style) for a shared formula across devices
- Multi-user concurrency

---

<a id="appendix-i1"></a>
## Appendix I: Metric Definitions

### I.1 Output tok/s and OSL

From aiperf `report.md` / `profile_export_aiperf.json` (suite `Tok/s` column and `output_sequence_length`).

<a id="appendix-i2"></a>
### I.2 Average power

Mean PMIC rail-sum watts over the combo window (`power.log` / legacy `tegrastats.log` naming in older layouts).

<a id="appendix-i3"></a>
### I.3 Output tok/J

```
tok_J = tok_s / avg_power_W
```

Whole-window. Not equal to Mac Mini decode-phase tok/J.

<a id="appendix-i8"></a>
### I.8 Prefill throughput

Report column Prefill p50.

<a id="appendix-i9"></a>
### I.9 Context-length retention

```
retention_% = tok_s(ctx=2048, gen=256) / tok_s(ctx=128, gen=256) × 100
```

<a id="appendix-i11"></a>
### I.11 TTFT, ITL, RL

aiperf p50 (p90/p99 in `report.md`).

<a id="appendix-i12"></a>
### I.12 OSL mismatch

```
OSL_mismatch_% = (OSL_actual - OSL_target) / OSL_target × 100
```

---

## Power Measurement Methodology Note

Power comes from `vcgencmd pmic_read_adc` every 500 ms, summed across measurable rails (dominated by `VDD_CORE`). The 5 V input rail has no current sensor, so absolute watts undercount wall draw by regulator losses. All models/backends in this post use the same method.

> **tok/J = tok/s ÷ avg_power_W** over the aiperf combo window.
>
> For decode-only energy accounting, see the Mac Mini MoE / non-reasoning blogs; those numbers are not interchangeable with this suite.
