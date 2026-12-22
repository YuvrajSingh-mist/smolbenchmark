# Tiny MoE LLM Benchmark — Mac Mini M4 16GB

Small Mixture-of-Experts and hybrid-MoE models on Mac Mini M4 with `llama.cpp` (Metal) and `MLX-LM`.

Published write-up: [yuvrajsingh.io](https://yuvrajsingh.io/posts/mac-mini-m4-moe-benchmark/)  
Charts: [`artifacts/charts/`](./artifacts/charts/)

Harness: [`benchmark-moe.sh`](./benchmark-moe.sh). Parent setup: [../README.md](../README.md).

## Platform and backends

- Mac Mini M4, 16 GB unified memory, macOS Sequoia.
- llama.cpp: Metal, GGUF Q4_K_M. MLX-LM: 4-bit weights.
- Single-user serving; prompt caching disabled.

## aiperf workload

| Setting | Value |
|---|---|
| Prompt tokens | 256, 512, 1024, 2048, 4096, 30720 |
| Output tokens | 256, 512, 1024 |
| Requests | 20 per cell, concurrency 1 |
| Input | Synthetic fixed-length prompts; stddev 0, seed 42 |
| Endpoint | Chat, streaming |
| Server context | 32768 tokens |
| Canonical cell | Prompt 30720 / output 1024 |

18 cells per model/backend pass, 360 requests.

Planned coverage: 108 llama.cpp cells (6 × 18) and 54 MLX-LM cells (3 × 18).

## Models

| Model | GGUF quant | MLX-LM |
|---|---|---|
| `smallthinker-4b-a0.6b` | Q4_K_M | — |
| `trinity-nano` | Q4_K_M | 4-bit |
| `granite4-h-tiny` | Q4_K_M | 4-bit |
| `lfm2.5-8b-a1b` | Q4_K_M | 4-bit |
| `gemma4-e2b` | Q4_K_M | — |
| `gemma4-e4b` | Q4_K_M | — |

- MLX-LM runs only models with compatible mapped weights.

## Metrics

- Speed and latency: aiperf p50 tok/s, TTFT, ITL, and E2E.
- Power: `powermetrics` Combined CPU+GPU+ANE rail, measured during decode.
- Output tok/J: `OSL_p50 / (decode_power_W × p50_decode_s)`.

## Flow per model

```mermaid
flowchart TD
    A[Start model server] --> B[Smoke test unless skipped]
    B --> C[Run aiperf for each gen / ctx cell]
    C --> D[Save metrics and telemetry]
    D --> E{More cells?}
    E -->|Yes| C
    E -->|No| F[Stop model server]
```

An aiperf failure stops the Mac run. Resume with `--resume <artifact-dir>` and the same backend; completed cells are skipped.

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
