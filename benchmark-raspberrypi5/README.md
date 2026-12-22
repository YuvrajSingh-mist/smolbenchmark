# Tiny LLM Benchmark — Raspberry Pi 5

Benchmarks non-reasoning small LLMs on Raspberry Pi 5 using llama.cpp and Ollama.

Charts: [`artifacts/charts/`](./artifacts/charts/) · HF: [llamacpp](https://huggingface.co/datasets/YuvrajSingh9886/raspberry-pi5-benchmark-llamacpp), [ollama](https://huggingface.co/datasets/YuvrajSingh9886/raspberry-pi5-benchmark-ollama)

## Platform and backends

- Raspberry Pi 5: 4-core Cortex-A76 at 2.4 GHz, 8 GB RAM, Raspberry Pi OS; CPU-only inference.
- llama.cpp: BLIS/FLAME build, 4 threads. Ollama: pinned to v0.24.0, using the same GGUFs.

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

## Metrics

- Speed and latency: aiperf p50 tok/s, TTFT, and ITL.
- Power: PMIC rail estimates from `vcgencmd pmic_read_adc`, sampled every 500 ms across the full cell.
- Output tok/J: `tok/s ÷ avg_power_W`; this uses a different energy window from the Mac/RTX decode-phase metric.

## Models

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

## Prerequisites

### llama.cpp (required for `--backend llamacpp` or `--backend both`)

See [llama.cpp build with BLIS](#llamacpp-build-with-blis) below. The benchmark expects the binary at `~/llama.cpp/build/bin/llama-server`, or override with:
```bash
LLAMACPP_BIN=/path/to/llama-server bash benchmark_all_cpu.sh
```

### Ollama (required for `--backend ollama` or `--backend both`)

**Ollama v0.24.0 is required.** The benchmark script auto-installs this version if a different version (or none) is detected, so in most cases you don't need to install it manually. If you do want to install it yourself:

```bash
curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION=0.24.0 sudo -E sh
```

The v0.24.0 pin supports all benchmark GGUF imports.

Ollama imports the same local GGUF files — no separate model download needed.

#### Benchmark-critical Ollama settings

The script starts its own `ollama serve` instance with these environment variables:

| Variable | Value | Why |
|---|---|---|
| `OLLAMA_NUM_PARALLEL` | 1 | One active request at a time. |
| `OLLAMA_FLASH_ATTENTION` | 1 | Enables flash attention in the runner. |
| `OLLAMA_MAX_LOADED_MODELS` | 1 | Prevents a second model loading between benchmarks and stealing RAM. |

These are set inline when the script starts Ollama — no manual configuration needed.

### aiperf (load generator, required)

Use Python 3.11 or newer.

```bash
python3 -m venv ~/aiperf-env
source ~/aiperf-env/bin/activate
pip install "aiperf @ git+https://github.com/ai-dynamo/aiperf.git"
```

The script tries `~/venv` first, then `~/aiperf-env`.

### HuggingFace CLI (for model auto-download)

```bash
pip install huggingface_hub
hf auth login   # required for gated models (Llama-3.2, Gemma 3)
```

Models are downloaded automatically on first run if the GGUF is missing from `~/gguf-models/`.


## Clock settings

Set `arm_freq=2400` and `force_turbo=1` under `[all]` in `/boot/firmware/config.txt`, then reboot. Set the CPU governor to `performance` before running:

```bash
echo performance | sudo tee /sys/devices/system/cpu/cpufreq/policy0/scaling_governor
vcgencmd measure_clock arm
vcgencmd get_throttled
vcgencmd measure_temp
```

The benchmark checks temperature and throttling; it does not lock clocks. Use cooling and verify `get_throttled` is `0x0` before and after the run.

## llama.cpp build with BLIS

BLIS (FLAME) replaces the default OpenBLAS backend and is tuned for ARM Cortex-A76.

### Install BLIS from source

```bash
git clone https://github.com/flame/blis.git
cd blis
./configure --prefix=/usr/local --enable-shared aarch64
make -j4
sudo make install
```

### Build llama.cpp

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


## Thread environment variables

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



## Running the benchmark

```bash
bash benchmark-raspberrypi5/benchmark_all_cpu.sh                   # llamacpp, all models
bash benchmark-raspberrypi5/benchmark_all_cpu.sh --backend ollama  # ollama only
bash benchmark-raspberrypi5/benchmark_all_cpu.sh --backend both    # llamacpp then ollama
bash benchmark-raspberrypi5/benchmark_all_cpu.sh --only smollm2    # single model filter
bash benchmark-raspberrypi5/benchmark_all_cpu.sh --reqs 5          # fewer requests (quick test)
bash benchmark-raspberrypi5/benchmark_all_cpu.sh --resume DIR      # resume interrupted run
```

Results are written to `artifacts/blog-all-YYYYMMDD-HHMM/`.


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

Failed aiperf cells are logged and skipped. Resume with `--resume <artifact-dir>` and the same backend; cells with `profile_export_aiperf.json` are skipped.

## Report helper

The benchmark calls [`generate_report.py`](generate_report.py) to write `report.md`. Regenerate it with `python3 generate_report.py <artifact-dir>`. This folder has no chart generator.
