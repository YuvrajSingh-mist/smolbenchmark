# Dense LLM Benchmark — Mac Mini M4 16GB

Dense (non-reasoning) instruct models on Mac Mini M4 with llama.cpp (Metal) and MLX-LM.

Published write-up: [yuvrajsingh.io](https://yuvrajsingh.io/posts/mac-mini-m4-non-reasoning-benchmark/)  
Charts: [`artifacts/charts/`](./artifacts/charts/)

Harness: [`benchmark_non_reasoning.sh`](./benchmark_non_reasoning.sh). Parent setup: [../README.md](../README.md).

## Hardware Target

- **Chip:** Apple M4, 10-core CPU and 10-core Metal GPU.
- **Memory / OS:** 16 GB unified memory, macOS Sequoia.
- **Telemetry:** `powermetrics` CPU+GPU+ANE power at 100 ms; server RSS at 50 ms. Thermal pressure is categorical, not a numeric die temperature.

## Metrics

| Metric | Description |
|---|---|
| Output throughput (tok/s) | aiperf p50 output token throughput per user. |
| TTFT (ms) | aiperf p50 time to first token. |
| ITL (ms) | aiperf p50 inter-token latency. |
| Request latency (ms) | aiperf p50 time from request start to completion. |
| Decode power (W) | `powermetrics` Combined CPU+GPU+ANE rail during decode; not whole-system wall power. |
| Output tok/J | `OSL_p50 / (decode_power_W × p50_decode_s)`; existing decode-phase estimate, distinct from RTX integrated energy. |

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

## Suites

- **Non-reasoning:** dense instruct models; run from `non-reasoning-models/`.
- **MoE:** sparse models plus Gemma dense baselines; run from `mixture-of-experts/`.

Select the backend with `--backend llamacpp|mlxlm`; these scripts do not use `--suite`.

## Flow per model

```mermaid
flowchart TD
    A[Start model server] --> B{Skip smoke test?}
    B -->|No| C[Run smoke test]
    B -->|Yes| D[Run aiperf for each gen / ctx cell]
    C --> D
    D --> E{Cell result}
    E -->|Success| F[Save artifacts]
    E -->|Failure| G[Stop run; resume later]
    F --> H{More cells?}
    H -->|Yes| D
    H -->|No| I[Stop model server]
```

Resume with `--resume <artifact-dir>` and the same backend. Cells with `profile_export_aiperf.json` are skipped.

## Quantization (fair comparison)

| Format | Quant | Backend |
|---|---|---|
| GGUF | Q4_K_M | llama.cpp |
| MLX | 4-bit | MLX-LM |

Compare models within the same weight format; GGUF and MLX use different quantization schemes.

## Backends

| Backend | Flag | Weights | Server |
|---|---|---|---|
| llama.cpp (default) | `--backend llamacpp` | `~/gguf-models/` | `llama-server :8080` |
| MLX-LM | `--backend mlxlm` | `~/mlx-models/` | `mlx_lm.server :8080` |

Run each backend separately. Models without compatible MLX mappings are skipped.

## Prerequisites (macOS)

- Use Bash 4+ (`/opt/homebrew/bin/bash`); both scripts use associative arrays.
- Install `tmux`, a Metal-enabled llama.cpp build at `~/llama.cpp/build/bin/llama-server`, and MLX-LM for the MLX backend.
- aiperf and `mlx_lm.server` are read from `~/Desktop/smolbenchmark/venv/bin/`. Use Python 3.11+ and install aiperf from `git+https://github.com/ai-dynamo/aiperf.git`.
- The current scripts look for `hf` in `~/venv/bin/hf`; authenticate there for gated Gemma models.
- Power telemetry requires `sudo powermetrics`; `--no-power` disables it.

Missing weights are downloaded automatically. See the [parent setup guide](../README.md#installation--setup) for installation details. Startup dependency checks and tmux setup happen before `--dry-run` is handled.

## Artifact layout

```text
artifacts/mac-m4-YYYYMMDD-HHMM/
  <backend>/
    <model>/gen<G>/ctx<P>/
      profile_export_aiperf.json
      profile_export.jsonl
      combo_info.json
      powermetrics.log
      rss.log
    <model>-server.log
  report.md
  model_timing.log
```

Default root: `~/Desktop/smolbenchmark/benchmark-mac-mini-m4/non-reasoning-models/artifacts/`. `--resume` reuses the supplied directory.

## Reasoning / thinking

Prompt caching is disabled on both backends. This is a dense instruct-model sweep; the script does not set a separate thinking-mode flag.

## Candidate models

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

## Usage

```bash
cd benchmark-mac-mini-m4/non-reasoning-models

# Preview the model list (startup dependencies still apply)
/opt/homebrew/bin/bash benchmark_non_reasoning.sh --dry-run --no-power

# Run each backend
/opt/homebrew/bin/bash benchmark_non_reasoning.sh --backend llamacpp
/opt/homebrew/bin/bash benchmark_non_reasoning.sh --backend mlxlm

# Filter models or resume
/opt/homebrew/bin/bash benchmark_non_reasoning.sh --only qwen3
/opt/homebrew/bin/bash benchmark_non_reasoning.sh --backend llamacpp --resume <artifact-dir>
```

Use `--reqs`, `--skip-smoke`, or `--no-power` as needed. The script auto-starts tmux session `non-reasoning-bench`; attach with `tmux attach -t non-reasoning-bench`.

## Report and chart helpers

The benchmark calls [`lib/generate_report.py`](lib/generate_report.py) to write the run’s `report.md`. To regenerate it manually from this suite folder:

```bash
python3 lib/generate_report.py <artifact-dir>
```

This suite has no chart generator.
