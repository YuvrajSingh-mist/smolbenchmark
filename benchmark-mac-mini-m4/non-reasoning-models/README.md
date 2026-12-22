# Dense LLM Benchmark — Mac Mini M4 16GB

Dense (non-reasoning) instruct models on Mac Mini M4 with llama.cpp, Ollama, and MLX-LM.

Published write-up: [yuvrajsingh.io](https://yuvrajsingh.io/posts/mac-mini-m4-non-reasoning-benchmark/)  
Charts: [`artifacts/charts/`](./artifacts/charts/)

Harness: [`benchmark_non_reasoning.sh`](./benchmark_non_reasoning.sh). Parent setup: [../README.md](../README.md).

## Platform and backends

- Mac Mini M4, 16 GB unified memory, macOS Sequoia.
- llama.cpp: Metal, GGUF Q4_K_M. MLX-LM: 4-bit weights.
- Single-user serving; prompt caching disabled.

## aiperf workload

| Setting | Value |
|---|---|
| Prompt tokens | 256, 512, 1024, 2048, 4096 |
| Output tokens | 256, 512, 1024 |
| Requests | 20 per cell, concurrency 1 |
| Input | Synthetic fixed-length prompts; stddev 0, seed 42 |
| Endpoint | Chat, streaming |
| Server context | 6144 tokens |
| Canonical cell | Prompt 4096 / output 1024 |

15 cells per model/backend pass, 300 requests.

Nemotron-Mini-4B uses a 4096-token context; its 4096-token prompt cells are skipped. Models without mapped MLX weights are skipped on MLX-LM.

## Models

| Model | GGUF quant | MLX-LM |
|---|---|---|
| `granite41-3b` | Q4_K_M | 4-bit |
| `granite41-8b` | Q4_K_M | 4-bit |
| `nemotron-mini-4b` | Q4_K_M | — |
| `nemotron-nano-8b` | Q4_K_M | — |
| `qwen3-4b` | Q4_K_M | 4-bit |
| `qwen3-8b` | Q4_K_M | 4-bit |
| `qwen2.5-7b` | Q4_K_M | 4-bit |
| `gemma3-4b` | Q4_K_M | 4-bit |
| `gemma3-12b` | Q4_K_M | 4-bit |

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

This suite has no chart generator.
