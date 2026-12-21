---
title: '[DRAFT] GPU Suite Benchmark: NVIDIA RTX 4050 Laptop 6 GB'
date: 2026-12-16
permalink: /posts/rtx4050-laptop-gpu-suite-benchmark/
author_profile: false
excerpt: "Thirteen small open models on a 6 GB RTX 4050 laptop under llama.cpp, Ollama v0.40.22, and ExLlamaV3. Ternary-Bonsai-2-2B hits 142 tok/s at the long cell; GGUF backends track within ~3% except Granite-4.1-3B on Ollama at 30K context."
tags:
  - NVIDIA
  - RTX 4050
  - Benchmark
  - LLM Inference
  - Edge AI
  - llama.cpp
  - Ollama
  - ExLlamaV3
  - Energy Efficiency
  - CUDA
---

## [DRAFT] Thirteen Models × Three GPU Backends on a 6 GB Laptop

**Platform:** consumer laptop with NVIDIA GeForce RTX 4050 Laptop GPU (6 GB GDDR6, Ada SM_89)  
**System RAM:** ~8 GB available for RSS offload (full `-ngl 99` GPU suite — no partial offload in this run)  
**OS:** Linux (CUDA laptop stack)  
**Backends:** llama.cpp `b13085` (`llama-server`, `-ngl 99`, `--ignore-eos`) · Ollama **v0.40.22** (same ggml lineage + ignore-EOS wrapper) · **ExLlamaV3** 1.7.x via TabbyAPI (`EXL3-4bpw`)  
**Run:** [`artifacts/rtx4050-gpu-20261216-0318`](artifacts/rtx4050-gpu-20261216-0318) (`--suite gpu`)  
**Sweep:** prompt ∈ {4096, 8192, 16384, **30720**} tok × gen ∈ {256, 512, **1024**} tok × **20 reqs/combo**  
**Concurrency:** 1  
**Canonical cell:** ctx=**30720**, gen=**1024** — longest prompt and longest generation in this grid  
**Key metric:** **[output tok/J](#appendix-i3)** = [`OSL`](#appendix-i1) ÷ ([`decode_GPU_power_W`](#appendix-i2) × `p50_decode_s`) — decode-phase energy using **GPU-only** `nvidia-smi power.draw` (not wall power)

**Raw data on Hugging Face:**

| Backend | Dataset | Models | Cells |
|---------|---------|-------:|------:|
| llama.cpp | [`YuvrajSingh9886/rtx4050-laptop-benchmark-llamacpp-gpu`](https://huggingface.co/datasets/YuvrajSingh9886/rtx4050-laptop-benchmark-llamacpp-gpu) | 13 | 156 |
| Ollama | [`YuvrajSingh9886/rtx4050-laptop-benchmark-ollama-gpu`](https://huggingface.co/datasets/YuvrajSingh9886/rtx4050-laptop-benchmark-ollama-gpu) | 13 | 155 |
| ExLlamaV3 | [`YuvrajSingh9886/rtx4050-laptop-benchmark-exllamav3-gpu`](https://huggingface.co/datasets/YuvrajSingh9886/rtx4050-laptop-benchmark-exllamav3-gpu) | 4 | 48 |

ExLlama rows are **stock wheel only** (`lfm3-1.7b`, `qwen3.5-2b`, `qwen3.5-4b`, `trinity-nano`, `lfm2.5-8b-a1b`). LFM2.5-2.6B / Ling EXL3 are not leaderboard-eligible (see README).

<a id="table-s1"></a>
**Table S.1: Local artifact coverage**

| Backend | Path under run dir | Cells |
|---------|-------------------|------:|
| llama.cpp | [`llamacpp/`](artifacts/rtx4050-gpu-20261216-0318/llamacpp) | 156 |
| Ollama | [`ollama/`](artifacts/rtx4050-gpu-20261216-0318/ollama) | 155 |
| ExLlamaV3 | [`exllamav3/`](artifacts/rtx4050-gpu-20261216-0318/exllamav3) (leaderboard subset) | 48 |

> Harness: [`benchmark-rtx4050-laptop/single-node`](.). Charts: [`artifacts/charts/`](artifacts/charts/). Live leaderboard: [smolperfleaderboard.vercel.app](https://smolperfleaderboard.vercel.app/).

<a id="backend-caveats"></a>
> **Caveats:**
> - **One missing Ollama cell:** `ling-3.0-tiny-7.9b-a1.3b` @ ctx=30720, gen=1024 (155/156). llama.cpp has all 12 Ling cells in this tree.
> - **Granite-4.1-3B + Ollama @ long context:** at the canonical cell Ollama delivers **7.59 tok/s** vs **36.31 tok/s** under llama.cpp (~**4.8×** gap) with ITL **132 ms** vs **28 ms**. Shorter prompts (e.g. ctx=4096) are much closer (~**1.05×**). Treat Granite long-context Ollama rows as a stack outlier, not a general Ollama penalty.
> - **ExLlama Trinity @ canonical:** OSL **281** vs target 1024 (**−72.6 %** mismatch) — tok/s and tok/J are not comparable to full-length rows for that cell.
> - **tok/J scope:** GPU draw only; do not rank against Jetson SoC, Mac powermetrics, or Pi PMIC whole-window figures.
> - **Hybrid suite** (partial `-ngl` for oversized MoE) is a separate run — not covered here.


## Executive Summary

This post is the **full-GPU** sweep (`-ngl 99`): thirteen models across **non-reasoning** (6), **MoE** (4), and **Ternary-Bonsai** (3) families, all in **Q4_K_M** GGUF except Ternary **Q2_0**. Every combo used aiperf at concurrency 1 with decode-phase energy from `nvidia-smi` aligned to aiperf request windows.

**Throughput at the canonical cell (llama.cpp):** **Ternary-Bonsai-2-2B** leads at **141.81 [tok/s](#appendix-i1)** and **2.120 [tok/J](#appendix-i3)**. Among MoE models, **Ling-3.0-Tiny** reaches **130.46 tok/s** with exact OSL=1024. Dense **Qwen3.5-2B** is the fastest non-ternary instruct model at **93.85 tok/s** / **1.367 tok/J**.

**GGUF backend parity:** for every model except Granite-4.1-3B at ctx=30720, llama.cpp ÷ Ollama [tok/s](#appendix-i1) at the canonical cell sits in a tight **1.01×–1.03×** band (same weights, matched llama.cpp `b13085` / Ollama 0.40.22). Decode GPU power is similar (mid‑60s W for most MoE/ternary rows).

**ExLlamaV3 (EXL3-4bpw):** on the four leaderboard models, **Qwen3.5-2B** peaks at **100.85 tok/s** — above both GGUF backends (**93.85** llama.cpp, **92.63** Ollama). **LFM3-1.7B** is ~**3 %** behind GGUF; **Qwen3.5-4B** is a few tok/s ahead of GGUF. Use ExLlama rows only where OSL mismatch is small (see Trinity caveat above).

**Context retention (llama.cpp, gen=1024):** going from ctx=4096 to ctx=30720 keeps **~62–88 %** of short-prompt tok/s on MoE/ternary models; dense **Granite-4.1-3B** falls to **~58 %** because prefill dominates TTFT.

Canonical tables: [Table 1](#table-1) llama.cpp, [Table 2](#table-2) Ollama, [Table 3](#table-3) ExLlamaV3 (publish set).

<a id="table-1"></a>
**Table 1: Canonical cell (ctx=30720, gen=1024) — llama.cpp**

| Model | [tok/s](#appendix-i1) | [tok/J](#appendix-i3) | OSL | OSL mis% | Peak VRAM (MB) | Decode W |
|-------|-------------:|-------------:|-----:|---------:|-------------:|---------:|
| ternary-bonsai-2-2b | **141.81** | **2.120** | 1024.0 | 0.00 | 1300 | 66.9 |
| ling-3.0-tiny-7.9b-a1.3b | 130.46 | 2.151 | 1024.0 | 0.00 | 5084 | 60.6 |
| granite4-h-tiny | 104.52 | 1.547 | 1024.0 | 0.00 | 4754 | 67.6 |
| trinity-nano | 99.04 | 1.486 | 1024.0 | 0.00 | 4462 | 66.7 |
| smallthinker-4b-a0.6b | 96.65 | 1.535 | 1024.0 | 0.00 | 3930 | 63.0 |
| qwen3.5-2b | 93.85 | 1.367 | 1024.0 | 0.00 | 1988 | 68.6 |
| lfm3-1.7b | 93.32 | 1.360 | 1024.0 | 0.00 | 1816 | 68.6 |
| gemma4-e2b | 75.25 | 1.091 | 1024.0 | 0.00 | 1974 | 69.0 |
| lfm2.5-2.6b | 74.19 | 1.085 | 1024.0 | 0.00 | 2536 | 68.4 |
| ternary-bonsai-2-4b | 65.37 | 0.979 | 1024.0 | 0.00 | 2792 | 66.8 |
| ternary-bonsai-2-9b | 48.06 | 0.729 | 1024.0 | 0.00 | 3898 | 66.0 |
| qwen3.5-4b | 43.15 | 0.634 | 1024.0 | 0.00 | 4206 | 68.0 |
| granite4.1-3b | 36.31 | 0.510 | 1024.0 | 0.00 | 5492 | 71.2 |

<a id="table-2"></a>
**Table 2: Canonical cell — Ollama** (n=20; Ling missing this one combo)

| Model | [tok/s](#appendix-i1) | [tok/J](#appendix-i3) | OSL | Peak VRAM (MB) | Decode W |
|-------|-------------:|-------------:|-----:|-------------:|---------:|
| ternary-bonsai-2-2b | 137.51 | 2.060 | 1024.0 | 1298 | 66.7 |
| granite4-h-tiny | 102.69 | 1.565 | 1024.0 | 4754 | 65.6 |
| trinity-nano | 96.53 | 1.481 | 1024.0 | 4460 | 65.2 |
| smallthinker-4b-a0.6b | 95.40 | 1.492 | 1024.0 | 3930 | 64.0 |
| qwen3.5-2b | 92.63 | 1.371 | 1024.0 | 2086 | 67.6 |
| lfm3-1.7b | 91.40 | 1.338 | 1024.0 | 2158 | 68.3 |
| gemma4-e2b | 74.27 | 1.099 | 1024.0 | 1978 | 67.6 |
| ling-3.0-tiny-7.9b-a1.3b | *(missing)* | — | — | — | — |
| lfm2.5-2.6b | 73.55 | 1.081 | 1024.0 | 2912 | 68.0 |
| ternary-bonsai-2-4b | 64.29 | 0.960 | 1024.0 | 2852 | 67.0 |
| ternary-bonsai-2-9b | 47.54 | 0.687 | 1024.0 | 3958 | 69.2 |
| qwen3.5-4b | 42.79 | 0.626 | 1024.0 | 4208 | 68.4 |
| granite4.1-3b† | 7.59 | 0.333 | 1024.0 | 4778 | 22.8 |

†See Granite Ollama long-context caveat above.

<a id="table-3"></a>
**Table 3: Canonical cell — ExLlamaV3 (official 48-cell set)**

| Model | [tok/s](#appendix-i1) | [tok/J](#appendix-i3) | OSL | OSL mis% | Peak VRAM (MB) |
|-------|-------------:|-------------:|-----:|---------:|-------------:|
| qwen3.5-2b | **100.85** | **1.534** | 1023.5 | −0.05 | 2256 |
| trinity-nano† | 97.51 | 1.643 | 281.0 | −72.56 | 4346 |
| lfm3-1.7b | 90.19 | 1.348 | 1024.0 | 0.00 | 2620 |
| qwen3.5-4b | 46.24 | 0.717 | 1024.0 | 0.00 | 4392 |

†Early-stop / short generation on this cell — do not use for cross-backend tok/J finals.


## 1. Methodology

The harness pins **llama.cpp `b13085`** and **Ollama `v0.40.22`** so GGUF kernels match. Ollama uses the same GGUF files as llama.cpp with `--use-legacy-max-tokens` for aiperf length fairness and a wrapped `llama-server` that injects `--ignore-eos`, mirroring llama.cpp’s `--ignore-eos`.

Telemetry samples **`nvidia-smi`** every ~50 ms (`power.draw`, temperature, SM clock, VRAM) plus process RSS. [`generate_report.py`](generate_report.py) and [`generate_combined_charts.py`](generate_combined_charts.py) classify samples into **decode** windows using `request_ack_ns` → `request_end_ns` from `profile_export.jsonl`, then compute decode-phase tok/J. All **371** JSON cells in the artifact tree decode-matched power in the latest report regen.

Quantization policy: **Q4_K_M** for dense + MoE GGUF; **Q2_0** for Ternary-Bonsai; **EXL3-4bpw** for ExLlama.


## 2. Throughput vs context length

![Tok/s vs prompt (gen=1024) — overview](artifacts/charts/1_tok_s_vs_prompt_gen1024.png)

Family facets (llama.cpp):

- [Non-reasoning](artifacts/charts/1_tok_s_vs_prompt_gen1024_non-reasoning.png)
- [MoE](artifacts/charts/1_tok_s_vs_prompt_gen1024_moe.png)
- [Ternary](artifacts/charts/1_tok_s_vs_prompt_gen1024_ternary.png)

![Prefill tok/s vs prompt](artifacts/charts/EI_prefill_tput_vs_prompt_gen1024.png)

MoE and ternary models keep >100 tok/s at ctx=30720 under llama.cpp; dense Qwen3.5-4B and Granite-4.1-3B drop further because KV and prefill cost scale with parameter count.


## 3. Canonical cell — three backends

![Canonical comparison](artifacts/charts/11_canonical_cell_comparison_ctx30720_gen1024.png)

![llama.cpp vs Ollama ratio](artifacts/charts/12_backend_ratio_canonical.png)

![llama.cpp vs ExLlama (overlap)](artifacts/charts/12_backend_ratio_canonical_exllama.png)

The grouped chart shows where ExLlama is absent (most models) and where GGUF stacks overlap. Ollama’s Granite-4.1-3B bar is the obvious downward outlier on tok/s at 30K context.


## 4. Energy efficiency (decode-phase, GPU)

![Tok/J vs prompt](artifacts/charts/2_tok_j_vs_prompt_gen1024.png)

![Best tok/J @ canonical](artifacts/charts/3_best_tok_j_bar.png)

Ternary-Bonsai-2-2B leads tok/J because it combines high decode tok/s with ~67 W GPU draw — not because it is the lowest-power model.


## 5. Latency

![TTFT](artifacts/charts/5_ttft_compare.png)

![ITL](artifacts/charts/8_itl_compare.png)

![Request latency](artifacts/charts/10_request_latency_compare.png)

TTFT scales with prompt length (up to **23.2 s** for Granite-4.1-3B @ ctx=30720 on llama.cpp). ITL stays in single-digit to low tens of ms for MoE/ternary; Granite-4.1-3B Ollama @ 30K shows the ITL pathology tied to the throughput collapse.


## 6. Power and thermals

![Decode GPU power](artifacts/charts/4_avg_power_bar.png)

Median decode `power.draw` clusters around **60–72 W** for loaded MoE/ternary rows — typical for a 35 W TGP laptop GPU under sustained inference. Granite-4.1-3B Ollama @ canonical shows **22.8 W** because the GPU is idle most of the long request (low duty cycle during extreme ITL).


## 7. Context retention and OSL

![Retention](artifacts/charts/7_retention.png)

![OSL mismatch](artifacts/charts/osl_mismatch_llamacpp_gen1024.png)

With `--ignore-eos`, most GGUF models hold OSL≈1024 at gen=1024. ExLlama Trinity on the canonical cell is the exception in Table 3.


## 8. What to run on this hardware

If you own a 6 GB Ada laptop GPU and want **one model** for long-context batch-1 decode:

- **Maximum tok/s / tok/J in this suite:** **Ternary-Bonsai-2-2B** (llama.cpp or Ollama — within ~3 %).
- **Best general instruct MoE with full OSL:** **Ling-3.0-Tiny** or **Granite-4-H-Tiny** under llama.cpp (>100 tok/s @ 30K/1024).
- **ExLlama path:** **Qwen3.5-2B EXL3** if you already run TabbyAPI; verify OSL on your template before trusting tok/J.
- **Avoid for 30K+ on Ollama today:** **Granite-4.1-3B** until the long-context Ollama path is understood/fixed.

**Hybrid offload** (`--suite hybrid`, partial `-ngl` for oversized models) has its own report: [`BLOG-hybrid.md`](BLOG-hybrid.md); it is not part of this artifact dir.


## Appendix — metrics

<a id="appendix-i1"></a>
**I.1 — Output tok/s, OSL, TTFT, ITL:** aiperf p50 export fields in `profile_export_aiperf.json` (20 requests, concurrency 1).

<a id="appendix-i2"></a>
**I.2 — Decode GPU power (W):** median `nvidia-smi power.draw` samples whose timestamps fall inside per-request decode windows from `profile_export.jsonl`.

<a id="appendix-i3"></a>
**I.3 — Output tok/J:** `OSL_p50 / (decode_power_W × p50_decode_s)` with `p50_decode_s = OSL_p50 / tok/s_p50` — decode-phase only, GPU rail only.

---

**Reproduce charts:**

```bash
cd benchmark-rtx4050-laptop/single-node
uv run python generate_combined_charts.py   # or project .venv python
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