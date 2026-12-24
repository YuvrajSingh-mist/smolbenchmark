# RTX 4050 Laptop (6 GB VRAM) — Hybrid GPU + CPU Benchmark

[Single-node suites](../README.md) · [Full GPU suite](../full-gpu/README.md) · [charts](artifacts/charts/) · [latest run report](artifacts/rtx4050-hybrid-20261218-0609/report.md) · [skipped cells](SKIPPED.md)

This folder contains the hybrid GPU + CPU harness, engine helpers, report and chart generators, and artifacts. `benchmark.sh` defaults to `--suite hybrid`; run the other suite from its sibling folder.

Adapted from the [Mac Mini MoE harness](../../../benchmark-mac-mini-m4/mixture-of-experts/benchmark-moe.sh).

## Candidate models

| Model | Family | GGUF quant |
|---|---|---|
| LFM2.5-8B-A1B | MoE | Q4_K_M |
| Mellum2.1-12B-A2.5B-Thinking | MoE | Q4_K_M |
| Gemma-4-12B-it | Dense | Q4_K_M |
| Ministral-3-14B-Instruct-2512 | Dense | Q4_K_M |
| Ling-mini-2.0 | MoE | Q4_K_M |
| gpt-oss-20b | MoE | Q4_K_M |

- 8 GPU layers were chosen after smoke tests; all six models use this setting, with the remaining layers in system RAM.
- Backends: llama.cpp and Ollama.

## Hardware Target
- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (6 GB GDDR6 VRAM, Ada Lovelace `SM_89`)
- **System RAM:** 8 GB free RAM available for partial MoE expert offload (`-ngl`, llama.cpp / Ollama)
- **Telemetry:**
  - `nvidia-smi` at 50 ms (`power.draw`, `temperature.gpu`, `clocks.sm`, `memory.used`)
  - `ps -o rss=` at 50 ms on the active server PID (system RAM RSS)

## Metrics

| Metric | Description |
|---|---|
| Output throughput (tok/s) | aiperf p50 output token throughput per user. |
| TTFT (ms) | aiperf p50 time to first token. |
| ITL (ms) | aiperf p50 inter-token latency. |
| Request latency (ms) | aiperf p50 time from request start to completion. |
| OSL (tokens) | Actual output sequence length; per-request counts are used for energy aggregation. |
| Decode energy (J) | Trapezoidal integral of sampled GPU power over each matched first-token-to-completion interval. |
| Decode power (W) | Total integrated GPU joules ÷ total matched decode seconds (time-weighted mean). |
| Output tok/J | Sum of matched request output tokens ÷ sum of matched request GPU joules. |
| Request coverage | Matched requests / eligible requests; intervals without valid timing, counts or power coverage are excluded. |
| Power scope | GPU only (`nvidia-smi`); CPU, RAM and whole-laptop wall power are excluded. |

## Methodology

| Setting | Value |
|---|---|
| Requests | 20 per cell; concurrency 1. |
| Decode interval | `request_start_ns + time_to_first_token × 1e6` → `request_end_ns`; per-request TTFT is in ms. |
| Integration | Trapezoids with linearly interpolated boundary power; no extrapolation. |
| Missing telemetry | Reject intervals crossing gaps over 1 s; no median-power substitution or request-start fallback. |
| Telemetry timezone | Historical logs use `Asia/Kolkata`; set `RTX_TELEMETRY_TIMEZONE` for other recording timezones. |
| Token convention | Includes the first token, whose generation energy precedes the measured interval. |
| Energy interpretation | Estimate from sampled GPU power, not whole-system energy. Compare only matching power scopes and formulas. |
| Revision | Integrated-power results supersede the earlier median-power tok/J estimate (2026-12-23). |

## aiperf workload

| Setting | Value |
|---|---|
| Prompt tokens | 4096, 8192, 16384, 30720 |
| Output tokens | 256, 512, 1024 |
| Requests | 20 per cell, concurrency 1 |
| Input | Synthetic fixed-length prompts; stddev 0, seed 42 |
| Endpoint | Chat, streaming |
| Context window | 32768 tokens |
| Canonical cell | Prompt 30720 / output 1024 |

**144 cells** across llama.cpp and Ollama (6 models × 12 combos × 2 backends). Each model/backend pass has 12 combos and 240 requests. Cells above a model’s native context limit are skipped.

## Hardware collection by machine/backend

| Machine / backends | Power and temperature | Memory |
|---|---|---|
| **RTX laptop:** llama.cpp CUDA, Ollama, ExLlamaV3/TabbyAPI where supported | `nvidia-smi`: GPU power, temperature, clocks and VRAM; nominal **50 ms** power sampling | Separate nominal 50 ms RSS poller |
| **Mac minis:** llama.cpp Metal, MLX-LM | `powermetrics`: combined **CPU + GPU + ANE** power; configured **50 ms** | Separate nominal 50 ms process-RSS poller |
| **Jetson:** llama.cpp CUDA, Ollama, Bonsai; llama.cpp RPC for cluster suites | `tegrastats`: power rails, temperatures, clocks and system activity; inspected scripts use **500 ms** | Tegrastats system RAM readings are not equivalent to model-process RSS |
| **Current Pi:** Cactus v1.14, llama.cpp, llama.cpp + KleidiAI | Separate sampler reads PMIC rail current/voltage, temperature and clocks; targets **50 ms** | Timestamped primary RSS, summed process-tree RSS and swap |
| **Android:** CPU/Vulkan and other device-specific pipelines | Android thermal readings; battery current/voltage polling in the inspected script is **2 seconds** | Device-specific memory collection; not automatically comparable with desktop RSS |

## Suites

- **Full GPU (`--suite gpu`):** GPU offload at `-ngl 99`; run from `full-gpu/`.
- **Hybrid (`--suite hybrid`):** GPU + CPU/RAM offload at `-ngl 8` / `num_gpu 8`; run from `hybrid/`.

`--backend all` runs llama.cpp → Ollama, with a 15-minute backend cooldown. Use `--only <substring>` to filter models or `--dry-run` to preview the matrix.

## Benchmark architecture

![Benchmark components and measurement data flow](../docs/hybrid-architecture.svg)

We test llama.cpp and Ollama separately, splitting inference across GPU and CPU/RAM. Request timings and GPU telemetry feed the report and charts.

### Decode-energy boundary

![Request phases and the GPU energy measurement interval](../docs/decode-energy-window.svg)

We integrate GPU power from the first token to completion. tok/J uses matched tokens ÷ matched GPU joules; CPU/RAM energy is excluded.

## Quantization (fair comparison)

Same quant type within each weight format — do not mix bit-widths across models you intend to rank:

| Format | Quant | Applies to |
|---|---|---|
| **GGUF** (llama.cpp + Ollama) | **`Q4_K_M`** | Every dense + moe model |

`report.md` is produced by [`generate_report.py`](lib/generate_report.py) (called from `benchmark.sh`); the Quant column is taken from each combo’s `combo_info.json`.

## Backends

| Backend | Flag | Weights | Server | Notes |
|---|---|---|---|---|
| **llama.cpp** | `--backend llamacpp` | GGUF in `$GGUF_DIR` | `llama-server` `:8080` | CUDA build pinned to `b13085` |
| **Ollama** | `--backend ollama` | Same GGUFs via Modelfile | `ollama serve` `:11434` | Must be **v0.40.22** (vendors llama.cpp `b13085`) |
| **all** | `--backend all` (default) | — | — | Runs llamacpp → ollama with cooldown |

## Prerequisites (Linux or WSL2)

`benchmark.sh` runs pre-flight checks automatically:
- Verifies `nvidia-smi` (GPU, VRAM, driver) and system RAM
- Prefers the workspace uv venv (`~/Data/smolbenchmark/venv`) for `aiperf` / `hf`
- Auto-clones and builds **pinned** `llama.cpp` (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89`) unless `--skip-build`
- For Ollama: requires `ollama` on `PATH` at the pinned version

You need `tmux`, `cmake`/`ninja`, a C++ toolchain, and CUDA `nvcc` on `PATH` (for llama.cpp).

### Matched llama.cpp ↔ Ollama versions

For fair backend comparisons, both stacks must share the same llama.cpp generation:

| Component | Pin | Why |
|---|---|---|
| **llama.cpp** | tag **`b13085`** (`LLAMACPP_REF`) | Exact build Ollama v0.40.22 vendors (`LLAMA_CPP_VERSION`) |
| **Ollama** | **`v0.40.22`** (`REQUIRED_OLLAMA_VERSION`) | Same ggml/llama.cpp lineage; also ≥ the Q2_0 reader fix (0.40.6+) |

**Preflight auto-installs** when `--backend ollama|all` needs them (no sudo required for the happy path):

- **Ollama** → downloads `ollama-linux-amd64.tar.zst` for the pin into `~/.local/ollama/` and puts it on `PATH`
- **tmux** → user-local extract from the distro `.deb` into `~/.local/` if missing
- **cmake / ninja** → `uv pip install` into the workspace venv if missing
- **CUDA** → discovers `nvidia/cu13` wheels (e.g. prime-rl `.venv`) and sets `CUDA_HOME` / `libcudart`

If a system-wide Ollama is already on `PATH` at the wrong version, preflight **replaces it with the user-local pin**. Override only as a pair via `LLAMACPP_REF` / `REQUIRED_OLLAMA_VERSION`.

## Artifact layout

```
artifacts/rtx4050-<suite>-YYYYMMDD-HHMM/
  llamacpp/
    non-reasoning/<model>/gen*/ctx*/
    moe/<model>/gen*/ctx*/
  ollama/
    non-reasoning|moe/...
  report.md
  versions.txt
  model_timing.log
```

Server logs live next to each model: `<backend>/<family>/<model>/<model>_server.log`.

## Reasoning / thinking

This sweep is a **non-reasoning throughput** run. Dense models are plain instruct. Models that *can* think are started with thinking **off** on llama.cpp via `--chat-template-kwargs '{"enable_thinking":false}'` (incl. `lfm*` — Liquid’s chat template defaults `enable_thinking=true`). Ollama **v0.40.22 rejects** `PARAMETER think` (`unknown parameter`), so Modelfiles do not set it.

**Ollama output length (fair vs llama.cpp):**
1. **Cap:** aiperf defaults to `max_completion_tokens`; Ollama **0.40.x ignores it**. We pass `--use-legacy-max-tokens` → `max_tokens` → `num_predict`.
2. **Ignore-EOS:** stock Ollama stops on EOG (no API). We wrap `~/.local/ollama/lib/ollama/llama-server` to inject `--ignore-eos` (same as llama.cpp). Modelfiles omit `PARAMETER stop` so string stops cannot truncate early either.


**Hugging Face artifacts:** [llama.cpp dataset](https://huggingface.co/datasets/YuvrajSingh9886/rtx4050-laptop-benchmark-llamacpp-hybrid) · [Ollama dataset](https://huggingface.co/datasets/YuvrajSingh9886/rtx4050-laptop-benchmark-ollama-hybrid).

## Usage

```bash
cd benchmark-rtx4050-laptop/single-node/hybrid

# Plan only; defaults to --suite hybrid
bash benchmark.sh --dry-run

# Run one backend or all supported backends
bash benchmark.sh --backend llamacpp --skip-build
bash benchmark.sh --backend ollama --skip-build
bash benchmark.sh --skip-build

# Resume this suite's artifact directory
bash benchmark.sh --skip-build --resume artifacts/rtx4050-hybrid-YYYYMMDD-HHMM

# Generate charts after updating the run path in the generator
python3 lib/generate_hybrid_charts.py
```


Auto-starts **tmux** session `rtx4050-bench` unless you are already inside tmux or use `--dry-run`. Artifacts are written under this folder; pass the moved artifact path when resuming an older run.

## Report and chart helpers

The benchmark calls [`lib/generate_report.py`](lib/generate_report.py) to write the run’s `report.md`. To regenerate it manually from this suite folder:

```bash
python3 lib/generate_report.py <artifact-dir>
```

Chart generators live in `lib/` and run separately after the benchmark. Update their hardcoded run directories before generating charts; output stays in this suite’s `artifacts/charts/`.

```bash
python3 lib/generate_hybrid_charts.py
```
