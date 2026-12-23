# Tiny LLM Benchmark — Raspberry Pi 5

Benchmarks non-reasoning small LLMs on Raspberry Pi 5 using llama.cpp and Ollama.

Charts: [`artifacts/charts/`](./artifacts/charts/) · HF: [llamacpp](https://huggingface.co/datasets/YuvrajSingh9886/raspberry-pi5-benchmark-llamacpp), [ollama](https://huggingface.co/datasets/YuvrajSingh9886/raspberry-pi5-benchmark-ollama)

## Hardware Target

- **CPU:** 4-core Cortex-A76 at 2.4 GHz; VideoCore VII GPU unused.
- **Memory / OS:** 8 GB RAM, Raspberry Pi OS.
- **Telemetry:** PMIC rail power and SoC temperature at 500 ms; throttling checks via `vcgencmd`.

## Metrics

| Metric | Description |
|---|---|
| Output throughput (tok/s) | aiperf p50 output token throughput per user. |
| TTFT (ms) | aiperf p50 time to first token. |
| ITL (ms) | aiperf p50 inter-token latency. |
| Power (W) | Pi PMIC rail estimate from `vcgencmd pmic_read_adc`, sampled every 500 ms and averaged across the full cell. |
| Output tok/J | `tok/s ÷ avg_power_W`; whole-cell power window, distinct from Mac/RTX decode-phase metrics. |

## aiperf workload

| Setting | Value |
|---|---|
| Prompt tokens | 128, 512, 1024, 2048 |
| Output tokens | 64, 128, 256 |
| Requests | 20 per cell, concurrency 1 |
| Input | Synthetic fixed-length prompts; stddev 0, seed 42 |
| Endpoint | Chat, streaming |
| Server context | 2560 tokens |
| Canonical cell | Prompt 2048 / output 256 |

12 cells per model/backend pass, 240 requests. The harness lists 9 models (108 cells/backend); published artifact sets cover 8 models (96 cells/backend), excluding Gemma-3-4B.

## Suites

- **CPU benchmark:** one model suite in `benchmark_all_cpu.sh`; no `--suite` flag.
- **Backend selection:** `--backend llamacpp|ollama|both`; `both` runs llama.cpp, then Ollama.

## Flow per model

```mermaid
flowchart TD
    A[Start model server] --> B{Skip smoke test?}
    B -->|No| C[Run smoke test]
    B -->|Yes| D[Run aiperf for each gen / ctx cell]
    C --> D
    D --> E{Cell result}
    E -->|Success| F[Save artifacts]
    E -->|Failure| G[Log and skip cell]
    F --> H{More cells?}
    G --> H
    H -->|Yes| D
    H -->|No| I[Stop model server]
```

Resume with `--resume <artifact-dir>` and the same backend. Cells with `profile_export_aiperf.json` are skipped.

## Quantization (fair comparison)

| Format | Quant | Models |
|---|---|---|
| GGUF | Q4_K_M | Seven models |
| GGUF | Q8_0 | SmolLM2-360M, Qwen3-0.6B |

Both backends load the same GGUFs. Keep quant differences in mind when comparing models.

## Backends

| Backend | Flag | Weights | Server |
|---|---|---|---|
| llama.cpp (default) | `--backend llamacpp` | `~/gguf-models/` | `llama-server :8080` |
| Ollama v0.24.0 | `--backend ollama` | Same GGUFs via Modelfiles | `ollama serve :11434` |
| Both | `--backend both` | Same GGUFs | Sequential backend runs |

## Prerequisites (Raspberry Pi OS)

#### llama.cpp (required for `--backend llamacpp` or `--backend both`)

See [llama.cpp build with BLIS](#llamacpp-build-with-blis) below. The benchmark expects the binary at `~/llama.cpp/build/bin/llama-server`, or override with:
```bash
LLAMACPP_BIN=/path/to/llama-server bash benchmark_all_cpu.sh
```

#### Ollama (required for `--backend ollama` or `--backend both`)

**Ollama v0.24.0 is required.** The benchmark script auto-installs this version if a different version (or none) is detected, so in most cases you don't need to install it manually. If you do want to install it yourself:

```bash
curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION=0.24.0 sudo -E sh
```

The v0.24.0 pin supports all benchmark GGUF imports.

Ollama imports the same local GGUF files — no separate model download needed.

##### Benchmark-critical Ollama settings

The script starts its own `ollama serve` instance with these environment variables:

| Variable | Value | Why |
|---|---|---|
| `OLLAMA_NUM_PARALLEL` | 1 | One active request at a time. |
| `OLLAMA_FLASH_ATTENTION` | 1 | Enables flash attention in the runner. |
| `OLLAMA_MAX_LOADED_MODELS` | 1 | Prevents a second model loading between benchmarks and stealing RAM. |

These are set inline when the script starts Ollama — no manual configuration needed.

#### aiperf (load generator, required)

Use Python 3.11 or newer.

```bash
python3 -m venv ~/aiperf-env
source ~/aiperf-env/bin/activate
pip install "aiperf @ git+https://github.com/ai-dynamo/aiperf.git"
```

The script tries `~/venv` first, then `~/aiperf-env`.

#### HuggingFace CLI (for model auto-download)

```bash
pip install huggingface_hub
hf auth login   # required for gated models (Llama-3.2, Gemma 3)
```

Models are downloaded automatically on first run if the GGUF is missing from `~/gguf-models/`.

### Clock settings

Set `arm_freq=2400` and `force_turbo=1` under `[all]` in `/boot/firmware/config.txt`, then reboot. Set the CPU governor to `performance` before running:

```bash
echo performance | sudo tee /sys/devices/system/cpu/cpufreq/policy0/scaling_governor
vcgencmd measure_clock arm
vcgencmd get_throttled
vcgencmd measure_temp
```

The benchmark checks temperature and throttling; it does not lock clocks. Use cooling and verify `get_throttled` is `0x0` before and after the run.

### llama.cpp build with BLIS

BLIS (FLAME) replaces the default OpenBLAS backend and is tuned for ARM Cortex-A76.

#### Install BLIS from source

```bash
git clone https://github.com/flame/blis.git
cd blis
./configure --prefix=/usr/local --enable-shared aarch64
make -j4
sudo make install
```

#### Build llama.cpp

```bash
git clone https://github.com/ggerganov/llama.cpp.git
cd llama.cpp
cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_BLAS=ON \
  -DGGML_BLAS_VENDOR=FLAME \
  -DGGML_NATIVE=ON
cmake --build build --config Release -j4
```

- `GGML_BLAS_VENDOR=FLAME` — selects BLIS over OpenBLAS
- `GGML_NATIVE=ON` — compiles with `-march=native`, enabling NEON/SVE for the A76 cores

### Thread settings

The benchmark script exports four variables before launching `llama-server`:

```bash
export BLIS_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export LLAMA_ARG_THREADS=4
```

| Variable | Value | Why |
|---|---|---|
| `BLIS_NUM_THREADS` | 1 | Prevents BLIS from spawning its own thread pool on top of llama.cpp's ggml pool |
| `OPENBLAS_NUM_THREADS` | 1 | Same for OpenBLAS (present as a transitive dependency in some builds) |
| `OMP_NUM_THREADS` | 1 | Prevents OpenMP from over-subscribing the 4 cores with additional threads |
| `LLAMA_ARG_THREADS` | 4 | Gives llama.cpp's ggml thread pool all 4 Pi 5 cores |

Without the first three, external BLAS/OMP libraries each spawn their own thread pools on top of ggml's, saturating the 4-core CPU and degrading throughput.

## Artifact layout

```text
artifacts/blog-all-YYYYMMDD-HHMM/
  <backend>/
    <model>/gen<G>/ctx<P>/
      profile_export_aiperf.json
      profile_export.jsonl
      combo_info.json
      power.log
    <model>-server.log
  report.md
```

Default root: `~/Desktop/smolbenchmark/benchmark-raspberrypi5/artifacts/`. `--resume` reuses the supplied directory.

## Reasoning / thinking

The harness uses chat prompts and model-specific Ollama templates. It does not set a separate thinking-mode flag or force every model to ignore EOS.

## Candidate models

| Model | Quant | Tokenizer |
|---|---|---|
| `smollm2-135m` | Q4_K_M | `HuggingFaceTB/SmolLM2-135M-Instruct` |
| `smollm2-360m` | Q8_0 | `HuggingFaceTB/SmolLM2-360M-Instruct` |
| `qwen2.5-0.5b` | Q4_K_M | `Qwen/Qwen2.5-0.5B-Instruct` |
| `qwen3-0.6b` | Q8_0 | `Qwen/Qwen3-0.6B` |
| `llama3.2-1b` | Q4_K_M | `meta-llama/Llama-3.2-1B-Instruct` |
| `gemma3-1b` | Q4_K_M | `google/gemma-3-1b-it` |
| `gemma3-4b` | Q4_K_M | `google/gemma-3-4b-it` |
| `lfm2.5-350m` | Q4_K_M | `LiquidAI/LFM2.5-350M` |
| `lfm2.5-1.2b` | Q4_K_M | `LiquidAI/LFM2.5-1.2B-Instruct` |

## Usage

```bash
cd benchmark-raspberrypi5

# Preview (startup dependencies still apply)
bash benchmark_all_cpu.sh --dry-run

# Run one or both backends
bash benchmark_all_cpu.sh --backend llamacpp
bash benchmark_all_cpu.sh --backend ollama
bash benchmark_all_cpu.sh --backend both

# Filter models or resume
bash benchmark_all_cpu.sh --only smollm2
bash benchmark_all_cpu.sh --backend both --resume <artifact-dir>
```

Use `--reqs`, `--skip-smoke`, and `--only-combo` as needed. The script auto-starts tmux; do not wrap it in another tmux session. Startup dependency checks happen before `--dry-run` is handled.

## Report and chart helpers

The benchmark calls [`generate_report.py`](generate_report.py) to write `report.md`. Regenerate it with `python3 generate_report.py <artifact-dir>`. This folder has no chart generator.
