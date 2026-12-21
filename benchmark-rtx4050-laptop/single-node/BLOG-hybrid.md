---
title: '[DRAFT] Hybrid Offload Benchmark: NVIDIA RTX 4050 Laptop 6 GB'
date: 2026-12-18
permalink: /posts/rtx4050-laptop-hybrid-benchmark/
author_profile: false
excerpt: "Six oversized MoE and dense models split across 6 GB VRAM + ~8 GB RAM via partial -ngl 8 on an RTX 4050 laptop. LFM2.5-8B-A1B leads hybrid decode at 14.1 tok/s at the 30K/1024 canonical cell; llama.cpp and Ollama track within ~1% median across 52 matched full cells, while 35 cells timed out or are missing."
tags:
  - NVIDIA
  - RTX 4050
  - Benchmark
  - LLM Inference
  - Edge AI
  - llama.cpp
  - Ollama
  - MoE
  - Hybrid Offload
  - Energy Efficiency
  - CUDA
---

## [DRAFT] Six Oversized Models Split Across 6 GB VRAM + System RAM on a Laptop

**Platform:** consumer laptop with NVIDIA GeForce RTX 4050 Laptop GPU (6 GB GDDR6, Ada SM_89)  
**System RAM:** ~8 GB available for CPU/RAM offload — **hybrid suite uses partial `-ngl 8` on every model**  
**OS:** Linux (CUDA laptop stack)  
**Backends:** llama.cpp `b13085` (`llama-server`, `-ngl 8`, `-c 32768`, `--ignore-eos`) · Ollama **v0.40.22** (`PARAMETER num_gpu 8`, `num_ctx 32768`, same ggml lineage + ignore-EOS wrapper)  
**Run:** [`artifacts/rtx4050-hybrid-20261218-0609`](artifacts/rtx4050-hybrid-20261218-0609) (`--suite hybrid`)  
**Sweep:** prompt ∈ {4096, 8192, 16384, **30720**} tok × gen ∈ {256, 512, **1024**} tok × **20 reqs/combo**  
**Concurrency:** 1  
**Canonical cell:** ctx=**30720**, gen=**1024** — longest prompt and longest generation in this grid (only **LFM2.5-8B-A1B** has full 20-request rows for both backends; most other canonical cells timed out)  
**Key metric:** **[output tok/J](#appendix-i3)** = [`OSL`](#appendix-i1) ÷ ([`decode_GPU_power_W`](#appendix-i2) × `p50_decode_s`) — GPU-only `nvidia-smi power.draw`, **not** CPU/RAM/wall power

**Raw data:** local artifact tree [`artifacts/rtx4050-hybrid-20261218-0609`](artifacts/rtx4050-hybrid-20261218-0609) (not yet uploaded to Hugging Face).

| Backend | Models | Full cells (20/20) | Partial cells | Missing cells |
|---------|-------:|-------------------:|--------------:|--------------:|
| llama.cpp | 6 | 57 | 1 | 14 |
| Ollama | 6 | 52 | 5 | 15 |
| **Total** | **6** | **109** | **6** | **29** |

> **Coverage caveat:** the nominal grid is **144 cells** (2 backends × 6 models × 12 combos). **115** JSON exports exist; **109** are full 20-request cells and **6** are partial timeout exports (1–8 valid requests) that are **excluded from all tables and charts**. The remaining **29** cells never produced a JSON export. Timeout failures are tracked in [`SKIPPED.md`](SKIPPED.md).

<a id="table-1"></a>
**Table 1: Canonical cell (ctx=30720, gen=1024) — available full cells**

| Model | Backend | [tok/s](#appendix-i1) | [tok/J](#appendix-i3) | OSL | OSL mis% | Peak VRAM (MB) | Decode W |
|-------|---------|-------------:|-------------:|-----:|---------:|-------------:|---------:|
| lfm2.5-8b-a1b | llama.cpp | **14.13** | **0.775** | 1022.0 | −0.20 | 2328 | 18.2 |
| lfm2.5-8b-a1b | Ollama | 14.06 | 0.752 | 1022.0 | −0.20 | 2336 | 18.7 |

All other hybrid models timed out or were not completed at ctx=30720, gen=1024. One Ollama `mellum2.1-12b-a2.5b` canonical export exists with **1/20** valid requests and is excluded.

<a id="table-2"></a>
**Table 2: Common long-context cell (ctx=30720, gen=256) — llama.cpp**

| Model | [tok/s](#appendix-i1) | [tok/J](#appendix-i3) | OSL | OSL mis% | Peak VRAM (MB) | Decode W |
|-------|-------------:|-------------:|-----:|---------:|-------------:|---------:|
| lfm2.5-8b-a1b | **14.34** | **0.363** | 255.0 | −0.39 | 2328 | 39.5† |
| mellum2.1-12b-a2.5b | 6.53 | 0.184 | 256.0 | 0.00 | 2821 | 35.4† |
| ling-mini-2.0 | 5.81 | 0.312 | 256.0 | 0.00 | 4742 | 18.6 |
| gpt-oss-20b | 4.17 | 0.215 | 253.0 | −1.17 | 4362 | 19.4 |
| gemma-4-12b-it | 3.92 | 0.079 | 253.0 | −1.17 | 2189 | 49.4† |
| ministral-3-14b-instruct-2512 | *(missing)* | — | — | — | — | — |

<a id="table-3"></a>
**Table 3: Common long-context cell (ctx=30720, gen=256) — Ollama**

| Model | [tok/s](#appendix-i1) | [tok/J](#appendix-i3) | OSL | OSL mis% | Peak VRAM (MB) | Decode W |
|-------|-------------:|-------------:|-----:|---------:|-------------:|---------:|
| lfm2.5-8b-a1b | **14.22** | **0.762** | 255.0 | −0.39 | 2330 | 18.7 |
| mellum2.1-12b-a2.5b | 6.10 | 0.350 | 254.0 | −0.78 | 2818 | 17.4 |
| ling-mini-2.0 | 5.54 | 0.307 | 256.0 | 0.00 | 4742 | 18.1 |
| gpt-oss-20b | 3.93 | 0.220 | 253.0 | −1.17 | 4352 | 17.9 |
| gemma-4-12b-it | 3.44 | 0.190 | 253.0 | −1.17 | 2186 | 18.1 |
| ministral-3-14b-instruct-2512 | *(missing)* | — | — | — | — | — |

†Those three llama.cpp gen=256 rows have median request-window GPU power of 35–49 W vs ~18–22 W elsewhere, which depresses tok/J. The request window includes prefill, and on hybrid rows with short generation + 30K prefill, prefill can dominate the sampled window. Do not treat those tok/J values as pure decode efficiency.

<a id="table-4"></a>
**Table 4: Short-prompt baseline (ctx=4096, gen=1024) — both backends**

| Model | llama.cpp tok/s | llama.cpp tok/J | Ollama tok/s | Ollama tok/J | llama.cpp W | Ollama W |
|-------|----------------:|----------------:|-------------:|-------------:|------------:|---------:|
| lfm2.5-8b-a1b | 43.62 | 1.982 | **47.63** | **2.071** | 22.0 | 23.0 |
| ling-mini-2.0 | **33.22** | 1.590 | 32.98 | 1.553 | 20.9 | 21.2 |
| mellum2.1-12b-a2.5b | 19.02 | 1.001 | 19.25 | 0.995 | 19.0 | 19.4 |
| gpt-oss-20b | 16.91 | 0.784 | 17.39 | 0.780 | 21.6 | 22.3 |
| gemma-4-12b-it | 6.43 | 0.341 | 6.52 | 0.337 | 18.8 | 19.3 |
| ministral-3-14b-instruct-2512 | *(gen256/512 only)* | — | *(partial only)* | — | — | — |

> Harness: [`benchmark-rtx4050-laptop/single-node`](.). Charts: [`artifacts/charts/`](artifacts/charts/). [Full-GPU suite BLOG](BLOG.md). Live leaderboard: [smolperfleaderboard.vercel.app](https://smolperfleaderboard.vercel.app/).

<a id="backend-caveats"></a>
> **Caveats:**
> - **Hybrid tok/J is GPU-rail only.** CPU and RAM are doing a large share of the work under partial `-ngl 8`, and their energy is not measured. These tok/J numbers are **not total-system efficiency** and must not be ranked against the full-GPU suite, Jetson SoC, Mac powermetrics, or Pi PMIC figures.
> - **Partial cells excluded:** 6 exports contain only 1–8 valid requests (60–95 % request error rate from `TimeoutError`). They are listed in coverage below and never used in tables/charts.
> - **Missing cells:** 29 cells have no export; long-context dense models and `gen=1024` at `ctx=30720` dominate the gaps.
> - **`ministral-3-14b-instruct-2512`:** llama.cpp has 4 full cells only (`gen256/512` × `ctx4096/8192`); Ollama has **0** full cells (2 partial exports at `ctx4096`).
> - **No ExLlamaV3 for hybrid:** TabbyAPI/ExLlamaV3 has no partial GPU offload (`num_gpu` / `-ngl` equivalent), so `--suite hybrid` runs **llama.cpp + Ollama only**.
> - **Weights/quant:** all hybrid rows are `Q4_K_M`; both GGUF backends share the same files.

## Executive Summary

This post is the **hybrid** sweep (`--suite hybrid`, partial `-ngl 8`): six models that do not fit fully on 6 GB VRAM, run across GPU + system RAM with llama.cpp and Ollama. No ternary or ExLlama rows are in this run.

**Throughput at the 4K short-prompt cell (llama.cpp ↔ Ollama):** **LFM2.5-8B-A1B** leads at **43.62 tok/s** (llama.cpp) / **47.63 tok/s** (Ollama), followed by **Ling-mini-2.0** (~33 tok/s), **Mellum2.1-12B-A2.5B** (~19 tok/s), and **gpt-oss-20b** (~17 tok/s). Dense **Gemma-4-12B-it** sits around **6.4–6.5 tok/s**; **Ministral-3-14B** only completed the short 4K/8K cells (~4.6–4.8 tok/s under llama.cpp).

**At the long-context cell that completed for all five non-Ministral models (ctx=30720, gen=256):** **LFM2.5-8B-A1B** still leads at **14.34 tok/s** (llama.cpp) / **14.22 tok/s** (Ollama), followed by **Mellum2.1** (~6.1–6.5), **Ling-mini-2.0** (~5.5–5.8), **gpt-oss-20b** (~3.9–4.2), and **Gemma-4-12B-it** (~3.4–3.9). **Ministral-3-14B** has no full 30K cell on either backend.

**Canonical 30K/1024 cell:** only **LFM2.5-8B-A1B** completed both backends — **14.13 tok/s / 0.775 tok/J** on llama.cpp and **14.06 tok/s / 0.752 tok/J** on Ollama.

**GGUF backend parity:** across **52 matched full cells**, llama.cpp ÷ Ollama tok/s is **0.908×–1.139×** (median **1.007×**). Most rows sit within a few percent; llama.cpp is slightly faster on longer-context Gemma/Ling/gpt-oss rows, while Ollama is ~8–10 % faster on 4K short-prompt LFM2.5-8B-A1B.

**Context retention (30K vs 4K, gen=256):** hybrid offload drops hard as prompt grows. LFM retains **~27–30 %**, Mellum **~30–33 %**, Gemma **~53–61 %**, gpt-oss **~21–24 %**, and Ling only **~15–17 %** of 4K tok/s at 30K.

**Latency:** TTFT at 30K reaches **25 s** for LFM (llama.cpp), **37–44 s** for Ling/Mellum, and **55–78 s** for gpt-oss/Gemma depending on backend. ITL at 30K is **71 ms** for LFM, **151–182 ms** for Mellum/Ling, and **240–291 ms** for gpt-oss/Gemma — tens of milliseconds to hundreds of milliseconds per token because most layers are running on CPU/RAM.

**Power:** median request-window GPU draw is ~**17–23 W** for most full cells (vs 60–72 W in the full-GPU suite), reflecting low GPU duty cycle during partial offload. Exceptions (`llama.cpp` gen256 LFM/Mellum/Gemma at 30K) hit **35–49 W** and lower tok/J because the long prefill dominates the request window.

## 1. Methodology and coverage

The harness pins **llama.cpp `b13085`** and **Ollama `v0.40.22`** so GGUF kernels match. Both backends run the same GGUF files at `Q4_K_M`; hybrid rows use **`HYBRID_NGL_UNIFIED=8`** (same `-ngl` / `num_gpu` on every hybrid model) at **`-c 32768` / `num_ctx 32768`**. Ollama uses `--use-legacy-max-tokens` for aiperf length fairness and a wrapped `llama-server` that injects `--ignore-eos`, mirroring llama.cpp’s `--ignore-eos`. Thinking is off for models that support it (`--chat-template-kwargs '{"enable_thinking":false}'` on llama.cpp; Ollama v0.40.22 rejects `PARAMETER think`).

Telemetry samples **`nvidia-smi`** every ~50 ms (`power.draw`, temperature, SM clock, VRAM) plus process RSS. [`generate_report.py`](generate_report.py) and [`generate_hybrid_charts.py`](generate_hybrid_charts.py) match samples to `profile_export.jsonl` request windows and compute GPU-rail tok/J. All **115/115** exports decode-matched request-window power in the latest report regen; the **109 full cells** are what the blog analyzes.

**Coverage details:**

| Backend | Model | Full | Partial | Missing |
|---------|-------|-----:|--------:|--------:|
| llama.cpp | lfm2.5-8b-a1b | 12 | 0 | 0 |
| llama.cpp | gpt-oss-20b | 11 | 0 | 1 |
| llama.cpp | ling-mini-2.0 | 11 | 0 | 1 |
| llama.cpp | mellum2.1-12b-a2.5b | 11 | 0 | 1 |
| llama.cpp | gemma-4-12b-it | 8 | 0 | 4 |
| llama.cpp | ministral-3-14b-instruct-2512 | 4 | 1 | 7 |
| Ollama | lfm2.5-8b-a1b | 12 | 0 | 0 |
| Ollama | ling-mini-2.0 | 11 | 0 | 1 |
| Ollama | mellum2.1-12b-a2.5b | 11 | 1 | 0 |
| Ollama | gpt-oss-20b | 10 | 1 | 1 |
| Ollama | gemma-4-12b-it | 8 | 1 | 3 |
| Ollama | ministral-3-14b-instruct-2512 | 0 | 2 | 10 |

**Partial exports excluded (all `TimeoutError`):**

| Backend | Model | gen / ctx | Valid reqs | Error rate |
|---------|-------|-----------|-----------:|-----------:|
| llama.cpp | ministral-3-14b-instruct-2512 | 256 / 16384 | 1/20 | 95 % |
| Ollama | gemma-4-12b-it | 1024 / 8192 | 1/20 | 95 % |
| Ollama | gpt-oss-20b | 512 / 30720 | 1/20 | 95 % |
| Ollama | mellum2.1-12b-a2.5b | 1024 / 30720 | 1/20 | 95 % |
| Ollama | ministral-3-14b-instruct-2512 | 256 / 4096 | 8/20 | 60 % |
| Ollama | ministral-3-14b-instruct-2512 | 512 / 4096 | 3/20 | 85 % |

The missing/partial pattern is concentrated in `gen=1024` at `ctx=30720` and in the two dense 12B/14B models. The common timeout mode is aiperf per-request timeout (`180 s` × 20 requests) while waiting on slow CPU/RAM-bound prefill or decode, not context overflow (`ctx=30720 + gen=1024` fits in 32k).

## 2. Throughput vs context length

![Tok/s vs prompt (gen=256) — hybrid facets](artifacts/charts/hybrid_tok_s_vs_prompt_gen256.png)

LFM2.5-8B-A1B is the fastest hybrid model at every prompt length. Every model loses most of its short-prompt throughput by 30K because prefill and decode both scale with the partial CPU/RAM path. gpt-oss-20b, Ling-mini-2.0, and Gemma-4-12B-it show the steepest drops.

![Prefill tok/s vs prompt](artifacts/charts/hybrid_prefill_tput_vs_prompt_gen256.png)

Ollama prefill is often faster than llama.cpp on hybrid rows (sometimes ~1.8–2× at 8K), while at 30K the non-reasoning models converge on prefill-heavy TTFT. This is why 30K dense cells time out first.

## 3. Common 30K cell and backend parity

![Common 30K cell comparison](artifacts/charts/hybrid_30k_gen256_comparison.png)

At the common `ctx=30720, gen=256` cell, llama.cpp is ahead on all five completed models (`1.01×–1.14×`), with LFM2.5-8B-A1B at **14.3 tok/s** on both backends. The GPU-power bars explain the tok/J outlier footnote: three llama.cpp rows record 35–49 W median request-window draw and consequently lower tok/J despite similar tok/s.

![llama.cpp vs Ollama ratio at 30K](artifacts/charts/hybrid_backend_ratio_30k.png)

Across **52 matched full cells** at all context/gen pairs, the llama.cpp/Ollama tok/s ratio ranges **0.908×–1.139×** with median **1.007×**. Ollama is ~8–10 % faster on 4K short-prompt LFM2.5-8B-A1B; llama.cpp is ~4–14 % faster on long-context rows (up to **1.14×** on Gemma at 30K). No uniform backend winner emerges beyond those model/context-specific differences.

## 4. Energy efficiency (GPU rail only)

![Tok/J vs prompt (gen=256) — hybrid facets](artifacts/charts/hybrid_tok_j_vs_prompt_gen256.png)

At 4K/1024, LFM2.5-8B-A1B reaches **1.98 tok/J** (llama.cpp) / **2.07 tok/J** (Ollama); Ling-mini-2.0 is next at **~1.55–1.59 tok/J**. These values are computed from **GPU-only** power and are inflated as system-efficiency metrics for hybrid runs because CPU/RAM energy is omitted. Use them only to compare GPU-rail behavior between the two GGUF backends on the same hybrid setup, not as energy-per-token for the whole laptop.

## 5. Latency

![TTFT](artifacts/charts/hybrid_ttft_vs_prompt_gen256.png)

![ITL](artifacts/charts/hybrid_itl_vs_prompt_gen256.png)

TTFT grows roughly linearly with prompt length on the CPU/RAM-bound path — up to **78.1 s** for Gemma-4-12B-it on Ollama at 30K. ITL at 30K spans **71 ms** (LFM2.5-8B-A1B) to **291 ms** (Gemma-4-12B-it Ollama), versus single-digit-to-low-tens of ms for full-GPU MoE rows in the [GPU-suite blog](BLOG.md).

## 6. Context retention and OSL

![Retention 30K vs 4K at gen=256](artifacts/charts/hybrid_retention_gen256.png)

Retention from ctx=4096 to ctx=30720 at gen=256 is **~27–30 %** for LFM2.5-8B-A1B, **~30–33 %** for Mellum2.1, **~53–61 %** for Gemma-4-12B-it, **~21–24 %** for gpt-oss-20b, and **~15–17 %** for Ling-mini-2.0 (computed per backend from the full 4K and 30K gen=256 cells).

OSL on all **109 full cells** is within **1.17 %** of target (range −1.17 % to 0 %), so the tables are not distorted by early stops. The six partial exports are excluded before any OSL or throughput aggregation.

## 7. Power and thermals

Full-cell median request-window GPU power spans **17.1–49.4 W** (median **19.3 W**); most rows sit around **18–23 W**, far below the 60–72 W of the full-GPU suite. Peak VRAM is **2150–4744 MB** depending on model (`gpt-oss-20b` and `ling-mini-2.0` use the most, ~4.4–4.7 GB). Peak GPU temperature reaches **74.8–92.3 °C** across the run.

## 8. What to run on this hardware

If you have a 6 GB laptop GPU + ~8 GB system RAM and need to run one of these oversized models:

- **Best hybrid choice overall:** **LFM2.5-8B-A1B** — fastest at 4K and 30K, complete 20/20 cells at all 12 combos on both backends, and the only model with a complete canonical 30K/1024 cell.
- **Second pick / MoE alternative:** **Ling-mini-2.0** or **Mellum2.1-12B-A2.5B** for 4K–16K; both lose most throughput at 30K, and Ling has the weakest context retention.
- **Avoid at long context on this setup:** **Gemma-4-12B-it** and **Ministral-3-14B-Instruct-2512** — dense partial offload is slow at 4K (~4.6–6.5 tok/s) and most 16K/30K cells time out.
- **Backend:** either **llama.cpp** or **Ollama** is reasonable; pick per model/context using Table 2/3 and the ratio chart rather than expecting a uniform winner.
- **Full-GPU alternative:** if the model fits at `-ngl 99`, use the [GPU suite](BLOG.md) — full-GPU decode and long-context cells are dramatically faster and actually measure GPU-only tok/J where the GPU does the inference work.

## Appendix — metrics

<a id="appendix-i1"></a>
**I.1 — Output tok/s, OSL, TTFT, ITL:** aiperf p50 export fields in `profile_export_aiperf.json` (20 requests, concurrency 1).

<a id="appendix-i2"></a>
**I.2 — Decode GPU power (W):** median `nvidia-smi power.draw` samples whose timestamps fall inside per-request windows from `profile_export.jsonl`. On hybrid long-prefill rows this window can include prefill.

<a id="appendix-i3"></a>
**I.3 — Output tok/J:** `OSL_p50 / (decode_power_W × p50_decode_s)` with `p50_decode_s = OSL_p50 / tok/s_p50` — **GPU rail only**; CPU/RAM/wall energy excluded.

---

**Reproduce charts:**

```bash
cd benchmark-rtx4050-laptop/single-node
python3 generate_hybrid_charts.py
```

**Cite:**

```bibtex
@misc{singh2026smolperfleaderboard,
      title={smolperfleaderboard: On-Device LLM Leaderboard},
      author={Yuvraj Singh},
      year={2026},
      howpublished={\\url{https://github.com/YuvrajSingh-mist/smolperfleaderboard}},
}
```
