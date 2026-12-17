---
title: 'Dense LLM Benchmark: Mac Mini M4 16GB'
date: 2026-10-08
permalink: /posts/mac-mini-m4-non-reasoning-benchmark/
author_profile: false
published: false
excerpt: "8 dense instruction-tuned LLMs on a Mac Mini M4 16GB across llama.cpp, Ollama, and MLX-LM. Qwen3-4B holds ~30–37 tok/s with near-full generations; MLX-LM wins tok/J on the shared models."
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

## Dense Non-Reasoning Models × Three Backends on Apple Silicon

**Platform:** Mac Mini M4 16GB  
**CPU:** 10-core Apple M4 · **GPU:** 10-core Apple M4 (Metal) · **Neural Engine:** 16-core (not used by any backend under test)  
**Memory:** 16 GB unified LPDDR5 shared CPU+GPU+ANE · **OS:** macOS Sequoia  
**Backends:** llama.cpp (Metal, `-ngl 99 --parallel 1 -fa 1 --no-cache-prompt --cache-ram 0`) · Ollama · MLX-LM (`mlx_lm.server`, 4-bit, `--prompt-cache-size 0 --decode-concurrency 1`)  
**Runs:** llama.cpp and Ollama - **8 models**, **117 cells** each (Nemotron-Mini-4B has no ctx=4096 cells; see [caveats](#backend-caveats)). MLX-LM - **7 models**, **105 cells** (Nemotron Mini/Nano have no published 4-bit MLX conversion; Qwen2.5-7B is MLX-only in this artifact set)  
**Sweep:** prompt ∈ {256, 512, 1024, 2048, **4096**} tok × gen ∈ {256, 512, 1024} tok × **20 reqs/combo**  
**Concurrency:** 1 (single-user)  
**Canonical cell:** ctx=4096, gen=1024 - the longest-context, longest-generation point in this sweep  
**Key metric:** **[output tok/J](#appendix-i3)** = [`OSL`](#appendix-i1) ÷ ([`decode_power_W`](#appendix-i5) × [<code>p50_decode_s</code>](#appendix-i1)) - decode-phase energy only

**Raw data:** full per-cell JSON exports (`profile_export_aiperf.json` + `powermetrics.log` + server logs) are on Hugging Face:

| Backend | Dataset |
|---------|---------|
| llama.cpp | [`YuvrajSingh9886/mac-mini-m4-non-reasoning-benchmark-llamacpp`](https://huggingface.co/datasets/YuvrajSingh9886/mac-mini-m4-non-reasoning-benchmark-llamacpp) |
| Ollama | [`YuvrajSingh9886/mac-mini-m4-non-reasoning-benchmark-ollama`](https://huggingface.co/datasets/YuvrajSingh9886/mac-mini-m4-non-reasoning-benchmark-ollama) |
| MLX-LM | [`YuvrajSingh9886/mac-mini-m4-non-reasoning-benchmark-mlxlm`](https://huggingface.co/datasets/YuvrajSingh9886/mac-mini-m4-non-reasoning-benchmark-mlxlm) |

[Table S.1](#table-s1) lists the local artifact dirs used for this report.

<a id="table-s1"></a>
**Table S.1: Benchmark artifact coverage by backend**

| Backend | Artifact dir | Models | Cells |
|---------|-------------|-------:|------:|
| llama.cpp | [`artifacts/mac-m4-20260620-0914/llamacpp`](artifacts/mac-m4-20260620-0914/llamacpp) | 8 | 117 |
| Ollama    | [`artifacts/mac-m4-20260621-2153/ollama`](artifacts/mac-m4-20260621-2153/ollama) | 8 | 117 |
| MLX-LM    | [`artifacts/mac-m4-20260713-2315/mlxlm`](artifacts/mac-m4-20260713-2315/mlxlm) | 7 | 105 |

> Code and plotting live in this repo under [`benchmark-mac-mini-m4/non-reasoning-models`](.).

<a id="backend-caveats"></a>
> **Coverage caveats:**
> - **Nemotron-Mini-4B** is configured with a 4096-token model context in the harness, so **ctx=4096 × any gen** cells are absent under llama.cpp and Ollama (3 missing cells each → 117/120).
> - **Nemotron-Mini-4B / Nemotron-Nano-8B** have no published 4-bit MLX conversion for these exact checkpoints, so they have no MLX-LM rows.
> - **Qwen2.5-7B** appears only in the MLX-LM artifact dir in this dataset (no matching llama.cpp/Ollama cells here).
> - **No `--ignore-eos` on llama.cpp** in this harness (unlike the Mac MoE suite). Models that emit EOS early show large negative [OSL mismatch](#appendix-i12). Rankings that ignore mismatch will crown early-stoppers. See [§4.3](#section-43).
> - **Ollama Peak RAM** from `ps` on the parent PID is stuck near ~50–65 MB and is **not a usable model footprint**; Ollama RSS is omitted from tables below.


## Executive Summary

Eight dense instruction-tuned models were swept on Mac Mini M4 under **llama.cpp (Metal)** and **Ollama**, and seven under **MLX-LM**, for **15** prompt × generation combinations each (20 requests per combo). The longest cell is **ctx=4096, gen=1024**.

Among models that actually keep generating near the requested length, **Qwen3-4B** and **Gemma-3-4B** lead on throughput. Granite-4.1-3B looks faster in raw [tok/s](#appendix-i1) but stops early. At ctx=256, gen=1024 under llama.cpp, Granite-4.1-3B prints **44.30 [tok/s](#appendix-i1)** with [OSL](#appendix-i1)=390.4 (**−23.7 %** vs target 1024). Qwen3-4B holds **36.59 [tok/s](#appendix-i1)** at OSL=1020.5 (**−0.35 %**). At the canonical cell (ctx=4096, gen=1024), Gemma-3-4B is the fastest near-full-OSL model under llama.cpp (**35.21 [tok/s](#appendix-i1)**, OSL=925.4, **−9.6 %**); Qwen3-4B sits at **30.25 [tok/s](#appendix-i1)** with OSL mismatch **−0.40 %**.

**Ollama** tracks llama.cpp within ~1–3 % on [tok/s](#appendix-i1) at the canonical cell. **MLX-LM** is model-dependent and usually better on [tok/J](#appendix-i3). For the six models shared by llama.cpp and MLX-LM, canonical [tok/s](#appendix-i1) ratios (llama.cpp ÷ MLX-LM) land between **0.92× and 1.14×**: Gemma-3-4B / Gemma-3-12B / Qwen3-4B / Qwen3-8B are faster under MLX-LM; Granite-4.1-3B / Granite-4.1-8B are faster under llama.cpp. On [tok/J](#appendix-i3), every shared model is more efficient under MLX-LM at that cell (ratios **0.73×–0.97×**).

**Smaller models under llama.cpp** (preferring |OSL mismatch| &lt; 15 % where possible):
- **Qwen3-4B** - **36.59 [tok/s](#appendix-i1)** at ctx=256, gen=1024 with near-full OSL; best low-mismatch [tok/J](#appendix-i3) **2.5961** at ctx=256, gen=512
- **Gemma-3-4B** - **37.09 [tok/s](#appendix-i1)** and **2.6802 [tok/J](#appendix-i3)** at ctx=512, gen=256 (OSL mismatch 0.00 %); **35.21 [tok/s](#appendix-i1)** at the canonical cell
- **Granite-4.1-3B** - highest raw short-context [tok/s](#appendix-i1) (**44.30**) but early EOS, so that figure is an upper bound on short generations, not a completed 1024-token run

**Canonical cell (ctx=4096, gen=1024), llama.cpp**, near-full OSL first:
- **Gemma-3-4B** - **35.21 [tok/s](#appendix-i1)**, [tok/J](#appendix-i3)=2.4644
- **Qwen3-4B** - **30.25 [tok/s](#appendix-i1)**, OSL mismatch **−0.40 %**, [tok/J](#appendix-i3)=2.0186
- **Gemma-3-12B** - **12.21 [tok/s](#appendix-i1)**, peak [RSS](#appendix-i13) **8568 MB**, OSL exact

Canonical-cell tables: [Table 1](#table-1) llama.cpp, [Table 2](#table-2) Ollama, [Table 3](#table-3) MLX-LM.

<a id="table-1"></a>
**Table 1: Throughput and efficiency at the canonical cell (ctx=4096, gen=1024) - llama.cpp**

| Model | <a href="#appendix-i1" style="color:inherit;text-decoration:none"><code>Output Tok/s</code></a> | <a href="#appendix-i3" style="color:inherit;text-decoration:none"><code>Output Tok/J</code></a> | OSL | OSL mis% | [Peak RAM](#appendix-i13) (MB) |
|-------|-------------:|-------------:|-----:|---------:|-------------:|
| granite41-3b     | 38.90† | 2.6238† | 533.6 | −47.89 | 2592 |
| gemma3-4b        | **35.21** | **2.4644** | 925.4 | −9.63 | 3079 |
| qwen3-4b         | 30.25 | 2.0186 | 1019.9 | −0.40 | 3370 |
| nemotron-nano-8b | 19.31† | 1.4047† | 125.4 | −51.02 | 5604 |
| qwen3-8b         | 18.46 | 1.2555 | 976.2 | −4.67 | 5790 |
| granite41-8b     | 16.93† | 1.0960† | 729.8 | −28.73 | 6176 |
| gemma3-12b       | 12.21 | 0.7648 | 1024.0 | −0.00 | 8568 |

† Large early-EOS; [tok/s](#appendix-i1) / [tok/J](#appendix-i3) are over a shorter generation than the requested 1024 tokens.

<a id="table-2"></a>
**Table 2: Same cell, Ollama**

| Model | <a href="#appendix-i1" style="color:inherit;text-decoration:none"><code>Output Tok/s</code></a> | <a href="#appendix-i3" style="color:inherit;text-decoration:none"><code>Output Tok/J</code></a> | OSL | OSL mis% |
|-------|-------------:|-------------:|-----:|---------:|
| granite41-3b     | 38.34† | 2.6370† | 363.7 | −64.48 |
| gemma3-4b        | **34.33** | **2.5200** | 859.4 | −16.07 |
| qwen3-4b         | 29.85 | 1.9845 | 1020.0 | −0.39 |
| nemotron-nano-8b | 19.13† | 1.3711† | 137.3 | −46.37 |
| qwen3-8b         | 18.37 | 1.1970 | 986.4 | −3.68 |
| granite41-8b     | 16.89† | 1.1611† | 692.7 | −32.35 |
| gemma3-12b       | 12.12 | 0.8233 | 985.3 | −3.78 |

Peak RAM omitted for Ollama (unreliable PID sampling; see [caveats](#backend-caveats)).

<a id="table-3"></a>
**Table 3: Same cell, MLX-LM**

| Model | <a href="#appendix-i1" style="color:inherit;text-decoration:none"><code>Output Tok/s</code></a> | <a href="#appendix-i3" style="color:inherit;text-decoration:none"><code>Output Tok/J</code></a> | OSL | OSL mis% | [Peak RAM](#appendix-i13) (MB) |
|-------|-------------:|-------------:|-----:|---------:|-------------:|
| gemma3-4b      | **38.43** | **3.2287** | 935.8 | −8.61 | 2928 |
| granite41-3b   | 34.16† | 2.7140† | 494.2 | −51.73 | 2276 |
| qwen3-4b       | 30.99 | 2.3974 | 995.1 | −2.82 | 2481 |
| qwen2.5-7b     | 22.19† | 1.7739† | 431.8 | −15.66 | 4354 |
| qwen3-8b       | 19.17 | 1.3776 | 1022.1 | −0.19 | 4716 |
| granite41-8b   | 15.86† | 1.1918† | 582.2 | −43.14 | 5144 |
| gemma3-12b     | 13.09 | 1.0471 | 1011.0 | −1.26 | 2752 |

† Large early-EOS.

‡ [Output tok/J](#appendix-i3) = [`OSL`](#appendix-i1) ÷ ([`decode_power_W`](#appendix-i5) × [<code>p50_decode_s</code>](#appendix-i1)) - decode-phase energy only, using per-request timestamps from `profile_export.jsonl`.

## 1. Test Setup

### 1.1 Hardware

The benchmark host is specified in [Table 4](#table-4).

<a id="table-4"></a>
**Table 4: Hardware configuration**

| Component | Detail |
|-----------|--------|
| Board | Mac Mini M4 (Apple Silicon Desktop) |
| CPU | Apple M4, 10-core |
| GPU | Apple M4, 10-core, Metal 3 |
| Neural Engine | 16-core (unused by backends under test) |
| Memory | 16 GB unified LPDDR5, shared CPU + GPU + ANE |
| Storage | NVMe SSD |
| Cooling | Active (internal fan); no throttling observed in any run (see [Thermal Summary](#section-25)) |

### 1.2 Software Stack

The exact runtime details are listed in [Table 5](#table-5).

<a id="table-5"></a>
**Table 5: Software stack**

| Layer | Version / Detail |
|-------|-----------------|
| Board | Mac Mini M4 16 GB |
| OS | macOS Sequoia |
| llama.cpp | Metal backend (`llama-server`), `-ngl 99 --parallel 1 -c <ctx> -t 1 -fa 1 --prio 2 --mlock --no-cache-prompt --cache-ram 0` (no `--ignore-eos`) |
| Ollama | Same aiperf sweep against the local Ollama OpenAI-compatible endpoint |
| MLX-LM | `mlx_lm.server`, 4-bit MLX weights, `--prompt-cache-size 0 --decode-concurrency 1 --prompt-concurrency 1` |
| Load generator | `aiperf`, synthetic prompts at exact target token counts, 20 requests/combo |
| Power telemetry | `powermetrics --samplers cpu_power,gpu_power,thermal -i 50`, **[Combined (CPU+GPU+ANE)](#appendix-i2)** rail |
| RAM telemetry | `ps -o rss=` on the server PID, sampled every 50 ms; report uses the peak (unreliable for Ollama; see [caveats](#backend-caveats)) |
| Concurrency | **1 user, 1 request at a time** |
| Context size | 6144 (`max_prompt(4096) + max_gen(1024) + 1024` headroom), except Nemotron-Mini-4B model ctx=4096 |

> **Flag parity note:** llama.cpp here does **not** pass `--ignore-eos`, so early EOS shortens OSL the same way MLX-LM / Ollama can. The Mac MoE blog's llama.cpp runs *did* force exact gen length; treat that suite and this one as methodologically different on OSL.

### 1.3 Models Under Test

<a id="table-6"></a>
**Table 6: Models under test**

| Model | Quant | Params | Peak [RSS](#appendix-i13) @ ctx=256, gen=256 (MB, llama.cpp) | Notes |
|-------|-------|-------:|----------:|-------|
| Granite-4.1-3B | Q4_K_M | 3B | 2582 | Dense; early EOS common at gen=1024 |
| Gemma-3-4B | Q4_K_M | 4B | 2898 | Dense |
| Nemotron-Mini-4B | Q4_K_M | 4B | 3450 | Dense; no ctx=4096 cells; no MLX-LM |
| Qwen3-4B | Q4_K_M | 4B | 3359 | Dense; near-full OSL on most cells |
| Qwen2.5-7B-Instruct | Q4_K_M | 7B | — (MLX only here) | Dense; MLX-LM artifact only |
| Nemotron-Nano-8B | Q4_K_M | 8B | 5594 | Dense; severe early EOS; no MLX-LM |
| Granite-4.1-8B | Q4_K_M | 8B | 6166 | Dense; early EOS at long gen |
| Qwen3-8B | Q4_K_M | 8B | 5778 | Dense |
| Gemma-3-12B | Q4_K_M | 12B | 8261 | Dense; largest footprint under llama.cpp |

> **Quantization note:** llama.cpp / Ollama use **Q4_K_M** GGUFs; MLX-LM uses the published **4-bit** MLX conversion where one exists.

<a id="section-14"></a>
### 1.4 Benchmark Methodology

- For each `model` × `prompt` × `gen` combo, `aiperf` sends 20 single-concurrency requests with synthetic prompts at the exact target token count.
- Power is computed from `powermetrics`' **[Combined (CPU+GPU+ANE)](#appendix-i2)** rail (mW → W) at 50 ms intervals. Per-request nanosecond timestamps from `profile_export.jsonl` classify each sample as **prefill** or **decode**. [`decode_power_W`](#appendix-i5) is the median of decode-window samples. [`output_tok_J`](#appendix-i3) = [`OSL`](#appendix-i1) ÷ ([`decode_power_W`](#appendix-i5) × [<code>p50_decode_s</code>](#appendix-i1)).
- Each server was launched once per model, smoke-tested, then swept through all combos before restart. `--no-cache-prompt --cache-ram 0` / `--prompt-cache-size 0` disable KV-cache reuse across requests.
- **Latency percentile used throughout:** [`TTFT`](#appendix-i11), [`ITL`](#appendix-i11), and [request latency](#appendix-i11) use **p50** over the 20 requests. p90/p99 are in each run's `report.md`.
- **[RSS](#appendix-i13)** is sampled every 50 ms; tables keep the peak for llama.cpp / MLX-LM.

<a id="section-2"></a>
## 2. Results: Charts

Charts below overlay **llama.cpp (solid)** and **MLX-LM (dashed)** where both exist. Ollama is included in the canonical and power bars. Chart PNGs live under [`artifacts/charts/`](artifacts/charts/).

<a id="section-21"></a>
### 2.1 Throughput vs Prompt Length

[Figure 1](#figure-1) plots [output tok/s](#appendix-i1) at *gen=1024*. Throughput falls as context grows. Over 256→4096 the drop is mild next to the MoE suite's 30k-token cell.

<a id="figure-1"></a>
**Figure 1: [Output tok/s](#appendix-i1) vs prompt length - llama.cpp (solid) vs MLX-LM (dashed) (gen=1024)**

![Tok/s vs prompt gen=1024](artifacts/charts/1_tok_s_vs_prompt_gen1024.png)

[Figure 2](#figure-2) plots [prefill tok/s](#appendix-i8) at *gen=1024* under llama.cpp:

<a id="figure-2"></a>
**Figure 2: [Prefill tok/s](#appendix-i8) vs prompt length - llama.cpp (gen=1024)**

![Prefill tok/s vs prompt gen=1024](artifacts/charts/EI_prefill_tput_vs_prompt_gen1024.png)

[Figure 3](#figure-3) compares [output tok/s](#appendix-i1) and [output tok/J](#appendix-i3) at the canonical cell across all three backends:

<a id="figure-3"></a>
**Figure 3: Canonical cell: [output tok/s](#appendix-i1) and [tok/J](#appendix-i3), llama.cpp / Ollama / MLX-LM (ctx=4096, gen=1024)**

![Canonical Cell Comparison](artifacts/charts/11_canonical_cell_comparison_ctx4096_gen1024.png)

---

<a id="section-22"></a>
### 2.2 Energy Efficiency

[Figure 4](#figure-4) plots [output tok/J](#appendix-i3) vs prompt length at *gen=1024*:

<a id="figure-4"></a>
**Figure 4: [Output tok/J](#appendix-i3) vs prompt length - llama.cpp (solid) vs MLX-LM (dashed) (gen=1024)**

![Output Tok/J vs prompt](artifacts/charts/2_tok_j_vs_prompt_gen1024.png)

[Figure 4b](#figure-4b) shows the best [output tok/J](#appendix-i3) per model across all 15 combos (bars labeled with the winning `ctx/gen`):

<a id="figure-4b"></a>
**Figure 4b: Best [output tok/J](#appendix-i3) per model across all combinations, llama.cpp vs MLX-LM**

![Best Output Tok/J Bar](artifacts/charts/3_best_tok_j_bar.png)

[Table 7](#table-7) reports llama.cpp ÷ MLX-LM ratios at the canonical cell and across the full shared-model sweep. Values &gt; 1× mean llama.cpp is higher; &lt; 1× mean MLX-LM is higher.

<a id="table-7"></a>
**Table 7: llama.cpp vs MLX-LM - [tok/s](#appendix-i1) and [tok/J](#appendix-i3) ratios (llama.cpp ÷ MLX-LM)**

| Model | [Tok/s](#appendix-i1) (canonical) | [Tok/s](#appendix-i1) (full-sweep range) | [Tok/J](#appendix-i3) (canonical) | [Tok/J](#appendix-i3) (full-sweep range) |
|-------|--------:|--------:|--------:|--------:|
| gemma3-4b      | 0.92× | 0.91×–0.93× | 0.76× | 0.76×–0.79× |
| gemma3-12b     | 0.93× | 0.93×–0.95× | 0.73× | 0.73×–0.80× |
| qwen3-4b       | 0.98× | 0.94×–0.98× | 0.84× | 0.76×–0.86× |
| qwen3-8b       | 0.96× | 0.94×–0.96× | 0.91× | 0.77×–0.91× |
| granite41-8b   | **1.07×** | 1.06×–1.07× | 0.92× | 0.84×–0.98× |
| granite41-3b   | **1.14×** | 1.06×–1.14× | 0.97× | 0.84×–0.97× |

> On the Gemma / Qwen shared set, **MLX-LM is faster and more [tok/J](#appendix-i3)-efficient** at the canonical cell. Granite favors llama.cpp on [tok/s](#appendix-i1) but still loses [tok/J](#appendix-i3) to MLX-LM.

---

<a id="section-23"></a>
### 2.3 Latency

[Figure 8](#figure-8)–[Figure 10](#figure-10) show [`TTFT`](#appendix-i11), [`ITL`](#appendix-i11), and [request latency](#appendix-i11) p50 at the canonical cell (llama.cpp vs MLX-LM):

<a id="figure-8"></a>
**Figure 8: [`TTFT`](#appendix-i11) p50 by model, llama.cpp vs MLX-LM (ctx=4096, gen=1024)**

![TTFT by model](artifacts/charts/5_ttft_vs_prompt.png)

<a id="figure-9"></a>
**Figure 9: [`ITL`](#appendix-i11) p50 by model, llama.cpp vs MLX-LM (ctx=4096, gen=1024)**

![ITL Comparison](artifacts/charts/8_itl_compare.png)

<a id="figure-10"></a>
**Figure 10: [Request latency](#appendix-i11) (E2E) p50 by model, llama.cpp vs MLX-LM (ctx=4096, gen=1024)**

![Request Latency Comparison](artifacts/charts/10_request_latency_compare.png)

At ctx=4096, [TTFT](#appendix-i11) already dominates E2E for the larger models (Gemma-3-12B llama.cpp TTFT p50 = **31328.7 ms**; RL p50 grows with both TTFT and decode length).

---

<a id="section-25"></a>
### 2.5 Power Draw and Thermal Summary

[Figure 12](#figure-12) compares average Combined power per model across the full sweep:

<a id="figure-12"></a>
**Figure 12: Average Combined power draw per model, averaged across the full sweep**

![Avg Power Bar](artifacts/charts/4_avg_power_bar.png)

<a id="table-8"></a>
**Table 8: Average Combined power (W) across the full sweep**

| Model | llama.cpp | Ollama | MLX-LM |
|-------|----------:|-------:|-------:|
| gemma3-4b        | 14.46 | 14.01 | **12.96** |
| qwen3-4b         | 15.01 | 14.58 | **13.41** |
| qwen3-8b         | 15.00 | 14.74 | **13.60** |
| granite41-3b     | 15.32 | 14.59 | **13.58** |
| granite41-8b     | 15.22 | 14.89 | **13.41** |
| gemma3-12b       | 15.33 | 14.86 | **13.53** |
| nemotron-nano-8b | 15.82 | 15.22 | — |
| nemotron-mini-4b | 15.74 | 14.32 | — |
| qwen2.5-7b       | — | — | 13.78 |

> No model showed mid-run decode collapse that would indicate thermal throttling. MLX-LM sits **~1–2 W lower** than llama.cpp on every shared model.

---

<a id="section-28"></a>
### 2.8 [RSS](#appendix-i13) (Memory) Usage

[Figure 19](#figure-19) compares peak [RSS](#appendix-i13) at the canonical cell for llama.cpp vs MLX-LM (Ollama omitted):

<a id="figure-19"></a>
**Figure 19: Peak [RSS](#appendix-i13) at the canonical combo, llama.cpp vs MLX-LM**

![Peak RSS bar](artifacts/charts/rss_peak_canonical.png)

At ctx=4096, gen=1024 under llama.cpp, Gemma-3-12B peaks at **8568 MB**; under MLX-LM the same cell peaks at **2752 MB**. All measured llama.cpp / MLX-LM footprints stay inside the 16 GB unified pool at this sweep's longest cell.

## 3. Analysis

<a id="section-31"></a>
### 3.1 Higher [tok/sec](#appendix-i1) != higher [tok/J](#appendix-i3)

[Figure 3](#figure-3) and [Figure 4b](#figure-4b) put the two metrics side by side. Restricting to llama.cpp cells with |[OSL mismatch](#appendix-i12)| &lt; 15 %:

| Model | Best [tok/J](#appendix-i3) | Cell | [Tok/s](#appendix-i1) at that cell |
|-------|--------------------------:|------|----------------------------------:|
| granite41-3b | 3.0434 | ctx=1024, gen=256 | 43.52 |
| gemma3-4b    | 2.6802 | ctx=512, gen=256  | 37.09 |
| qwen3-4b     | 2.5961 | ctx=256, gen=512  | 37.16 |
| qwen3-8b     | 1.4927 | ctx=512, gen=256  | 20.84 |
| granite41-8b | 1.3535 | ctx=512, gen=256  | 19.02 |
| gemma3-12b   | 0.9273 | ctx=256, gen=256  | 13.10 |

Nemotron Mini/Nano have **no** llama.cpp cell with |mismatch| &lt; 15 % in this dataset; their [tok/J](#appendix-i3) numbers are always measured on early-stopped generations.

<a id="section-32"></a>
### 3.2 [Context-Length Retention](#appendix-i9)

<a id="figure-7"></a>
**Figure 7: [Tok/s](#appendix-i1) retention from ctx=256 to ctx=4096 at gen=1024 (llama.cpp)**

![Retention](artifacts/charts/7_retention.png)

<a id="table-9"></a>
**Table 9: Retention = tok/s(ctx=4096, gen=1024) / tok/s(ctx=256, gen=1024) - llama.cpp**

| Model | Tok/s @256 | Tok/s @4096 | Retention |
|-------|----------:|------------:|----------:|
| gemma3-12b       | 12.81 | 12.21 | **95.3 %** |
| gemma3-4b        | 36.94 | 35.21 | **95.3 %** |
| nemotron-nano-8b | 21.47† | 19.31† | 89.9 %† |
| qwen3-8b         | 20.68 | 18.46 | 89.3 % |
| granite41-8b     | 19.05† | 16.93† | 88.9 %† |
| granite41-3b     | 44.30† | 38.90† | 87.8 %† |
| qwen3-4b         | 36.59 | 30.25 | 82.7 % |

† Early-EOS cells; retention still compares the same requested gen target, but both ends are short generations.

Over 256→4096 this dense suite keeps **~83–95 %** of short-context decode speed. The MoE blog's 256→30720 sweep is steeper (SmallThinker retained 43.5 % there).

### 3.3 Latency Characteristics

At the canonical cell under llama.cpp:

| Model | TTFT p50 (ms) | ITL p50 (ms) | RL p50 (ms) |
|-------|--------------:|-------------:|------------:|
| gemma3-4b  | 9487.3 | 28.40 | 36672.2 |
| qwen3-4b   | 12095.4 | 33.06 | 45785.3 |
| qwen3-8b   | 21195.9 | 54.16 | 76377.2 |
| gemma3-12b | 31328.7 | 81.89 | 115103.4 |

Prefill cost scales with prompt length; decode ITL scales with model size. Full p90/p99 columns are in each artifact `report.md`.

<a id="section-43-pre"></a>
### 3.4 OSL Mismatch Map (llama.cpp, gen=1024)

<a id="figure-osl"></a>
**Figure: [OSL mismatch](#appendix-i12) % heatmap, gen=1024 target, llama.cpp**

![OSL mismatch](artifacts/charts/osl_mismatch_llamacpp_gen1024.png)

Qwen3-4B / Qwen3-8B / Gemma-3-12B stay near 0 %. Granite and Nemotron go deeply negative as gen length increases. Any headline that quotes Granite-4.1-3B's **44 tok/s** without the OSL column is incomplete.

## 4. Backend Comparison: llama.cpp vs Ollama vs MLX-LM

### 4.1 Throughput Head-to-Head at the Canonical Cell

llama.cpp vs Ollama [tok/s](#appendix-i1) ratios at ctx=4096, gen=1024 sit between **1.002× and 1.026×** for every model that has both cells. For this single-user sweep, Ollama is on par with llama.cpp Metal.

llama.cpp vs MLX-LM is the wider spread ([Table 7](#table-7)): Gemma/Qwen prefer MLX-LM; Granite prefers llama.cpp on [tok/s](#appendix-i1).

### 4.2 Efficiency and Power

MLX-LM's lower average Combined power ([Table 8](#table-8)) matches its higher [tok/J](#appendix-i3) on every shared model at the canonical cell. Ollama's average power sits slightly below llama.cpp and above MLX-LM on the shared set.

<a id="section-43"></a>
### 4.3 Data-Quality Caveat: Early EOS / OSL Undershoot

This harness does **not** force exact generation length on llama.cpp. Models that stop early (Granite-4.1, Nemotron Mini/Nano, sometimes Gemma-3-4B at long gen) report [tok/s](#appendix-i1) and [tok/J](#appendix-i3) over fewer output tokens than requested. When comparing decode speed at a stated gen length, use cells with |[OSL mismatch](#appendix-i12)| near 0, or shorter gen targets (256/512) where Granite's mismatch shrinks.

MLX-LM and Ollama stop on EOS the same way. Mac MoE llama.cpp runs used `--ignore-eos`, so those OSL figures are not directly comparable to this suite.

## 5. Conclusion

### What These Numbers Mean for Local Inference on Apple Silicon

Across the 256–4096 prompt sweep on this Mac Mini M4 16GB:

- **Qwen3-4B** is the cleanest dense pick here: **~30–37 [tok/s](#appendix-i1)** with near-full generations and strong [tok/J](#appendix-i3).
- **Gemma-3-4B** matches or beats it when OSL is near target; under MLX-LM it hits **38.43 [tok/s](#appendix-i1)** / **3.23 [tok/J](#appendix-i3)** at the canonical cell.
- **Gemma-3-12B** fits under llama.cpp (**~8.6 GB** peak RSS at ctx=4096) at **12.2 [tok/s](#appendix-i1)**. MLX-LM drops that RSS to **~2.8 GB** and raises [tok/J](#appendix-i3) to **1.05**.
- **Ollama** is within a few percent of llama.cpp on [tok/s](#appendix-i1); choose it for packaging, not for a large speed win.
- **MLX-LM** is the efficiency backend on the shared models in this dataset.

### Practical Takeaways

1. Check [OSL mismatch](#appendix-i12) before trusting a [tok/s](#appendix-i1) ranking. Granite-4.1-3B's raw lead at gen=1024 is an early-EOS effect.
2. Pick the backend per model family. Gemma-3 and Qwen3 gain [tok/s](#appendix-i1) and [tok/J](#appendix-i3) under MLX-LM here; Granite-4.1 is the throughput exception.

### What Is Not Yet Benchmarked

- Multi-user concurrency (`--parallel` / decode concurrency &gt; 1)
- ANE offload (unused by all three backends here)
- Forced exact OSL on llama.cpp (`--ignore-eos`) for a strict gen=1024 match to the MoE suite methodology
- Nemotron under MLX-LM (no matching 4-bit conversion for these checkpoints)
- ctx=4096 for Nemotron-Mini-4B (model context limit in the harness)
- GPU / CPU residency charts like the MoE blog's §2.6–2.7 (not regenerated here; raw `powermetrics.log` files are still in the HF datasets)

---

<a id="appendix-i1"></a>
## Appendix I: Metric Definitions

### I.1 Output tok/s and OSL

```
tok_s = aiperf output_token_throughput_per_user.p50   (fallback: output_token_throughput)
OSL   = aiperf output_sequence_length.p50
```

### I.2 Combined power rail

macOS `powermetrics` `Combined Power (CPU + GPU + ANE)` in mW, converted to W.

<a id="appendix-i3"></a>
### I.3 Output tok/J (decode-phase)

```
output_tok_J = OSL / (decode_power_W × p50_decode_s)
```

<a id="appendix-i5"></a>
### I.5 Prefill / decode power

Median Combined-power samples inside per-request prefill (start→ack) and decode (ack→end) windows from `profile_export.jsonl`.

<a id="appendix-i8"></a>
### I.8 Prefill throughput

```
prefill_tput = aiperf prefill throughput p50 (report column "Prefill TPS p50")
```

<a id="appendix-i9"></a>
### I.9 Context-length retention

```
retention_% = tok_s(ctx=4096, gen=1024) / tok_s(ctx=256, gen=1024) × 100
```

<a id="appendix-i11"></a>
### I.11 TTFT, ITL, RL

Direct aiperf p50 (and p90/p99 in `report.md`).

<a id="appendix-i12"></a>
### I.12 OSL mismatch

```
OSL_mismatch_% = (OSL_actual - OSL_target) / OSL_target × 100
```

<a id="appendix-i13"></a>
### I.13 Peak RAM (RSS)

```
peak_ram_MB = max(rss_sample for 50 ms samples in the combo window)
```

---

## Power Measurement Methodology Note

All **tok/J** and power figures use the **Combined (CPU + GPU + ANE)** rail from macOS `powermetrics` at 50 ms intervals.

> **Method:** `tok/J = OSL ÷ (decode_power_W × p50_decode_s)` - output tokens per joule of decode-phase energy.
>
> **All backends:** per-request decode-phase power from each combo's `powermetrics.log` using `profile_export.jsonl` timestamps, with TTFT/RL timeline fallback when needed.
>
> **No Jetson-style 500 ms prefill blind spot:** 50 ms sampling still catches short prefills at low context.
