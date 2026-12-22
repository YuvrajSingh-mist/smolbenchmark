# Tiny MoE LLM Benchmark — Mac Mini M4 16GB

Small Mixture-of-Experts and hybrid-MoE models on Mac Mini M4 with `llama.cpp` (Metal) and `MLX-LM`.

Published write-up: [yuvrajsingh.io](https://yuvrajsingh.io/posts/mac-mini-m4-moe-benchmark/)  
Charts: [`artifacts/charts/`](./artifacts/charts/)

Harness: [`benchmark-moe.sh`](./benchmark-moe.sh). Parent setup: [../README.md](../README.md).

## Sweep & Workload

- **Platform:** Mac Mini M4 16 GB unified LPDDR5 (10-core CPU, 10-core Metal GPU, 16-core ANE unused), macOS Sequoia
- **Backends:** `llama.cpp` (Metal, `-ngl 99 --parallel 1 -fa 1 --ignore-eos --no-cache-prompt --cache-ram 0`) · `MLX-LM` (`mlx_lm.server`, 4-bit, `--prompt-cache-size 0 --decode-concurrency 1`)
- **Sweep:** `prompt ∈ {256, 512, 1024, 2048, 4096, 30720}` tok × `gen ∈ {256, 512, 1024}` tok (**18 cells/model**) × **20 reqs/combo**
- **aiperf workload:** Synthetic prompts only (no external dataset); `--synthetic-input-tokens-mean` and `--output-tokens-mean` set to the `(ctx, gen)` pair, stddev `0`, `--endpoint-type chat`, streaming, concurrency `1`, `--random-seed 42`, `20` requests
- **Server context:** `32768` tokens
- **Canonical cell:** `ctx=30720, gen=1024`
- **Key metric:** `output tok/J = OSL_p50 ÷ (decode_power_W × p50_decode_s)` — decode-phase energy only (`sudo powermetrics` Combined CPU+GPU+ANE rail)

## Models

| Model | Quant | Server ctx | llama.cpp | MLX-LM | Notes |
|---|---|---|---|---|---|
| `smallthinker-4b-a0.6b` | Q4_K_M | 32768 | Yes (18 cells) | — | No published 4-bit MLX conversion |
| `trinity-nano` | Q4_K_M / 4-bit | 32768 | Yes (18 cells) | Yes (18 cells) | Shared across both backends |
| `granite4-h-tiny` | Q4_K_M / 4-bit | 32768 | Yes (18 cells) | Yes (18 cells) | Shared across both backends |
| `lfm2.5-8b-a1b` | Q4_K_M / 4-bit | 32768 | Yes (18 cells) | Yes (18 cells) | Shared across both backends |
| `gemma4-e2b` | Q4_K_M | 32768 | Yes (18 cells) | — | MLX VLM-nested weights require `mlx_vlm.server` |
| `gemma4-e4b` | Q4_K_M | 32768 | Yes (18 cells) | — | MLX VLM-nested weights require `mlx_vlm.server` |

## Report and chart helpers

The benchmark calls [`lib/generate_report.py`](lib/generate_report.py) to write the run’s `report.md`. To regenerate it manually from this suite folder:

```bash
python3 lib/generate_report.py <artifact-dir>
```

Chart generators live in `lib/` and run separately after the benchmark. Update their hardcoded run directories before generating charts; output stays in this suite’s `artifacts/charts/`.

```bash
python3 lib/generate_combined_charts.py
python3 lib/generate_hw_utilization_charts.py
python3 lib/generate_appendix_i2_charts.py
```
