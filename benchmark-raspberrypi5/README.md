# [DRAFT] Tiny LLM Benchmark — Raspberry Pi 5

Benchmarks non-reasoning small LLMs on Raspberry Pi 5 using llama.cpp and Ollama.

Write-up: [BLOG.md](./BLOG.md) (draft) · charts: [`artifacts/charts/`](./artifacts/charts/) · HF: [llamacpp](https://huggingface.co/datasets/YuvrajSingh9886/raspberry-pi5-benchmark-llamacpp), [ollama](https://huggingface.co/datasets/YuvrajSingh9886/raspberry-pi5-benchmark-ollama)

## Overview & Sweep

- **Platform:** Raspberry Pi 5 (4-core Arm Cortex-A76 @ 2.4 GHz with `force_turbo=1` / `performance` governor; VideoCore VII GPU unused; 8 GB LPDDR4X; Raspberry Pi OS)
- **Backends:** `llama.cpp` (CPU-only, BLIS/FLAME build, `LLAMA_ARG_THREADS=4`, `-c 2560`, `--parallel 1`) · `Ollama` **v0.24.0** (same local GGUFs, `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_FLASH_ATTENTION=1`)
- **Sweep:** `prompt ∈ {128, 512, 1024, 2048}` tok × `gen ∈ {64, 128, 256}` tok (**12 cells/model**) × **20 reqs/combo** (`--backend llamacpp|ollama|both`)
- **aiperf workload:** Synthetic fixed-length prompts only (no external dataset); `--synthetic-input-tokens-mean` and `--output-tokens-mean` set to the `(ctx, gen)` pair, stddev `0`, `--endpoint-type chat`, streaming, concurrency `1`, `--random-seed 42`, `20` requests
- **Server context:** `2560` tokens
- **Canonical cell:** `ctx=2048, gen=256` (longest prompt × longest generation in this grid)
- **Key metric:** `total tok/J = tok/s ÷ avg_power_W` over the full cell window (prefill + decode together) using `vcgencmd pmic_read_adc` (~10–15% under wall watts; not decode-only, do not cross-compare against Jetson/Mac/RTX decode-phase `tok/J`)

### Models (`benchmark_all_cpu.sh`)

9 tiny dense models (`ctx=2560`; `gemma3-4b` is in the script's model list, while the 96-cell `llama.cpp` / `Ollama` artifact sets cover the 8 smaller models):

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

> **Why v0.24.0?** Versions 0.30.x introduced a `llama-quantize` validation regression that rejects the GGUFs for `gemma3-4b`, `lfm2.5-350m`, and `lfm2.5-1.2b` with the error `failed to validate GGUF with llama-quantize without compatibility patches`. v0.24.0 imports all 9 benchmark GGUFs successfully.

Ollama imports the same local GGUF files — no separate model download needed.

#### Benchmark-critical Ollama settings

The script starts its own `ollama serve` instance with these environment variables:

| Variable | Value | Why |
|---|---|---|
| `OLLAMA_NUM_PARALLEL` | 1 | **Critical.** aiperf dispatches all requests near-simultaneously. Without this, Ollama processes multiple requests concurrently, collapsing measured throughput from ~24 tok/s to ~0.5 tok/s. |
| `OLLAMA_FLASH_ATTENTION` | 1 | Enables flash attention in the runner. |
| `OLLAMA_MAX_LOADED_MODELS` | 1 | Prevents a second model loading between benchmarks and stealing RAM. |

These are set inline when the script starts Ollama — no manual configuration needed.

### aiperf (load generator, required)

```bash
python3 -m venv ~/aiperf-env
source ~/aiperf-env/bin/activate
pip install aiperf
```

The script tries `~/venv` first, then `~/aiperf-env`.

### HuggingFace CLI (for model auto-download)

```bash
pip install huggingface_hub
huggingface-cli login   # required for gated models (Llama-3.2, Gemma 3)
```

Models are downloaded automatically on first run if the GGUF is missing from `~/gguf-models/`.


## Reproducibility: clock locking

The Pi 5 defaults to an `ondemand` CPU governor that scales between 1.5–2.4 GHz.
Without locking clocks, thermal throttling and frequency variation make benchmark results unreproducible across runs.

The Pi 5 soft-throttles at 80 °C (−100 MHz/°C) and hard-throttles at 85 °C even with `force_turbo=1`.
Check throttle history before and after a run:
```bash
vcgencmd get_throttled   # 0x0 = clean; anything else = throttling has occurred since last reboot
vcgencmd measure_temp
```

### 1. Lock the clock frequency (runtime)

Pin all 4 cores to 2400 MHz immediately without a reboot:
```bash
echo 2400000 | sudo tee /sys/devices/system/cpu/cpufreq/policy0/scaling_min_freq
echo 2400000 | sudo tee /sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
```

### 2. Persist across reboots

**`/boot/firmware/config.txt`** — add under `[all]`:
```ini
# Lock CPU to 2400 MHz for benchmark reproducibility
arm_freq=2400
force_turbo=1
```

`force_turbo=1` pins the CPU at `arm_freq` and disables dynamic scaling. It does **not** void the warranty or set the OTP bit — that only happens if `over_voltage_*` is also set.

**`/etc/tmpfiles.d/cpu-performance-governor.conf`** — create this file:
```
w /sys/devices/system/cpu/cpufreq/policy0/scaling_governor - - - - performance
```

This uses systemd-tmpfiles (the Pi OS mechanism) to apply the governor early in boot. The Pi 5 exposes all 4 cores under a single `policy0`.

### Verify

```bash
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor   # performance
vcgencmd measure_clock arm                                   # ~2400000000
vcgencmd get_throttled                                       # 0x0 after clean reboot
```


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


## Power measurement

- **Sample:** `vcgencmd pmic_read_adc` every 500 ms → per-combo `power.log` under `gen<G>/ctx<C>/`.
- **Watts:** sum of PMIC rail `I×V` (no `EXT5V` current → approximate; fine for relative tok/J).
- **tok/J:** `tok/s ÷ avg_power_W` over the full cell (not decode-only; do not compare to Mac/Jetson decode tok/J).