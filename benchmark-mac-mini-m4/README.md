# Mac Mini M4 LLM Benchmark

Throughput and energy-efficiency benchmarks for dense and MoE LLMs on a Mac Mini M4 (16 GB unified memory). Measures tok/s, TTFT, ITL, and tok/J (tokens per joule) across llama.cpp (Metal), Ollama, and MLX-LM.

## Reports

| Suite | Write-up | Charts |
|-------|----------|--------|
| Dense / non-reasoning | [yuvrajsingh.io](https://yuvrajsingh.io/posts/mac-mini-m4-non-reasoning-benchmark/) | [`non-reasoning-models/artifacts/charts/`](./non-reasoning-models/artifacts/charts/) |
| Mixture-of-Experts | [yuvrajsingh.io](https://yuvrajsingh.io/posts/mac-mini-m4-moe-benchmark/) | [`mixture-of-experts/artifacts/charts/`](./mixture-of-experts/artifacts/charts/) |


## Table of Contents

- [Hardware](#hardware)
- [Models](#models)
- [Metrics](#metrics)
- [Installation & Setup](#installation--setup)
- [Running Benchmarks](#running-benchmarks)
  - [Arguments](#arguments)
- [Output](#output)


## Hardware

| | |
|---|---|
| Board | Mac Mini M4 |
| Chip | Apple M4 (10-core CPU, 10-core GPU, 16-core ANE) |
| Memory | 16 GB unified (CPU + GPU + ANE share the same pool) |
| Storage | NVMe SSD |
| OS | macOS Sequoia |


## Models

All models are dense (no MoE), Q4_K_M quantization, context 6144 tokens.

| Model | Family | Params | Quant | Est. Size | GGUF Source |
|---|---|---|---|---|---|
| Granite 4.1 3B | IBM Granite | 3B | Q4_K_M | ~2.0 GB | ibm-granite/granite-4.1-3b-GGUF (official) |
| Granite 4.1 8B | IBM Granite | 8B | Q4_K_M | ~5.0 GB | ibm-granite/granite-4.1-8b-GGUF (official) |
| Nemotron Mini 4B | NVIDIA Nemotron | 4B | Q4_K_M | ~2.7 GB | bartowski/Nemotron-Mini-4B-Instruct-GGUF |
| Nemotron Nano 8B | NVIDIA Nemotron | 8B | Q4_K_M | ~5.0 GB | bartowski/nvidia_Llama-3.1-Nemotron-Nano-8B-v1-GGUF |
| Qwen3 4B | Alibaba Qwen3 | 4B | Q4_K_M | ~2.6 GB | Qwen/Qwen3-4B-GGUF (official) |
| Qwen3 8B | Alibaba Qwen3 | 8B | Q4_K_M | ~5.2 GB | Qwen/Qwen3-8B-GGUF (official) |
| Qwen2.5 7B | Alibaba Qwen2.5 | 7B | Q4_K_M | ~4.7 GB | Qwen/Qwen2.5-7B-Instruct-GGUF (official) |
| Gemma 3 4B | Google Gemma 3 | 4B | Q4_K_M | ~2.8 GB | ggml-org/gemma-3-4b-it-GGUF |
| Gemma 3 9B | Google Gemma 3 | 9B | Q4_K_M | ~5.8 GB | ggml-org/gemma-3-9b-it-GGUF |
| Gemma 3 12B | Google Gemma 3 | 12B | Q4_K_M | ~7.8 GB | ggml-org/gemma-3-12b-it-GGUF |

Models excluded: anything < 2B (not representative), MoE architectures (Granite 4.0 Tiny is MoE), Gemma 4 (smallest dense variant is 31B, ~17 GB at Q4_K_M — exceeds 16 GB).


## Metrics

| Metric | Description |
|---|---|
| **TTFT** | Time to first token (ms) — prefill latency |
| **ITL** | Inter-token latency (ms) — inverse of sustained decode speed |
| **Tok/s** | Output token throughput per user (p50) |
| **Prefill TPS** | Tokens processed during prefill per second |
| **Tok/J** | Tokens per joule — primary efficiency metric (see below) |
| **Peak RAM** | Peak RSS of inference process during combo run (MB) |

### Tok/J calculation

- **Power:** `sudo powermetrics` combined CPU+GPU+ANE, 100 ms samples → per-combo `powermetrics.log`.
- **Phases:** prefill/decode windows from `profile_export.jsonl` (`request_start_ns` / `request_ack_ns` / `request_end_ns`).
- **tok/J:** `OSL_p50 / (decode_power_W × p50_decode_s)` — decode-phase only.

### Sweep & aiperf Workload

- **aiperf workload:** No external prompt dataset. Each cell sets `--synthetic-input-tokens-mean` and `--output-tokens-mean` to the `(ctx, gen)` pair, stddev `0`, `--endpoint-type chat`, streaming, concurrency `1`, `--random-seed 42`, `20` requests per combo.
- **Canonical cells:** Longest prompt × longest generation in each suite (`ctx=4096, gen=1024` for Non-reasoning; `ctx=30720, gen=1024` for MoE).

#### 1. Non-reasoning (Dense) Suite — `non-reasoning-models/benchmark_non_reasoning.sh`

| Prompt tokens | 256 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|
| **Gen tokens** | 256, 512, 1024 | 256, 512, 1024 | 256, 512, 1024 | 256, 512, 1024 | 256, 512, 1024 |

- **15 cells per model** × **20 requests per combo** (concurrency `1`). Server context window: `6144` tokens (Nemotron-Mini-4B is capped at `4096`, skipping `ctx=4096` cells → 117/120 cells).
- **Backends:** `llama.cpp` (Metal, `-ngl 99 --parallel 1 -fa 1 --no-cache-prompt --cache-ram 0`), `Ollama`, `MLX-LM` (`mlx_lm.server`, 4-bit, `--prompt-cache-size 0 --decode-concurrency 1`).

#### 2. Mixture-of-Experts (MoE) Suite — `mixture-of-experts/benchmark-moe.sh`

| Prompt tokens | 256 | 512 | 1024 | 2048 | 4096 | 30720 |
|---|---|---|---|---|---|---|
| **Gen tokens** | 256, 512, 1024 | 256, 512, 1024 | 256, 512, 1024 | 256, 512, 1024 | 256, 512, 1024 | 256, 512, 1024 |

- **18 cells per model** × **20 requests per combo** (concurrency `1`), **6 models** (`smallthinker-4b-a0.6b`, `trinity-nano`, `granite4-h-tiny`, `lfm2.5-8b-a1b`, `gemma4-e2b`, `gemma4-e4b`) under `llama.cpp` (108 cells) and **3 shared models** (`trinity-nano`, `granite4-h-tiny`, `lfm2.5-8b-a1b`) under `MLX-LM` (54 cells).
- **Context & EOS:** Server context `32768` tokens; `llama.cpp` adds `--ignore-eos` so generations reach target `gen` length. See [mixture-of-experts/README.md](./mixture-of-experts/README.md).


## Installation & Setup

### Prerequisites

- Mac Mini M4 (or any Apple Silicon Mac with ≥ 16 GB)
- macOS Sequoia or later
- `sudo` access (required for `powermetrics`)
- Python 3.10+
- `huggingface-hub` CLI (`pip install huggingface-hub`)
- `aiperf` installed in `~/venv`

### 1. Install dependencies

Install Xcode command line tools (compiler, linker, Metal SDK):

```bash
xcode-select --install
```

Install CMake via Homebrew:

```bash
brew install cmake
```

### 2. Build llama.cpp with Metal

Clone and build from source. `-DGGML_METAL=ON` enables Apple GPU acceleration. `-DLLAMA_BUILD_EXAMPLES=ON` builds the actual executables (`llama-server`, `llama-cli`, `llama-bench`) on top of the core library — without it you only get the `.dylib`, no binaries.

```bash
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
mkdir build && cd build
cmake .. -DGGML_METAL=ON -DLLAMA_BUILD_EXAMPLES=ON
cmake --build . --config Release -j$(sysctl -n hw.logicalcpu)
```

Binary will be at `~/llama.cpp/build/bin/llama-server`.

### 3. Install Ollama (optional, for Ollama backend)

```bash
brew install ollama
```

### 4. Clone this repo

```bash
git clone <this-repo>
cd benchmark-mac-mini-m4
```

### 5. Set up the shared venv

All Python tools (aiperf, huggingface_hub) live in one shared venv at `~/Desktop/smolbenchmark/venv/`:

```bash
cd ~/Desktop/smolbenchmark
python3 -m venv venv
source venv/bin/activate
pip install -U pip
pip install -U "huggingface_hub"
```

The benchmark script uses `hf download` to pull GGUFs on first run. Note: `huggingface_hub` ≥1.0 ships the CLI as `hf`, not `huggingface-cli`.

### 6. Authenticate with Hugging Face (required for gated models)

Some models used in this benchmark are **gated** on Hugging Face — you must accept the license on the model page while logged in, then authenticate this machine, before `aiperf` can load their tokenizer. Currently this applies to:

- [google/gemma-3-4b-it](https://huggingface.co/google/gemma-3-4b-it)
- [google/gemma-3-12b-it](https://huggingface.co/google/gemma-3-12b-it)

Without this, the benchmark aborts immediately with a `401 gated repo` error the first time it tries to run either model (see `abort()` behavior in [Running Benchmarks](#running-benchmarks) below — the script stops on the very first failed combo rather than silently skipping it).

Steps:

1. Visit each model page above while logged into your HF account and click "Acknowledge license" / "Agree and access repository".
2. Generate an access token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) (read access is enough).
3. Log in from this machine:

```bash
~/Desktop/smolbenchmark/venv/bin/hf auth login
# paste your token when prompted
```

This saves the token to `~/.cache/huggingface/token`, which `hf`, `aiperf`, and `transformers` all read automatically — no `--add-to-git-credential` or manual `HF_TOKEN` export needed for local use.

### 7. Install aiperf

The `aiperf` package on PyPI (`pip install aiperf`) is a yanked non-functional placeholder — do not use it. Install from the real source into the repo's shared venv:

```bash
cd ~/Desktop/smolbenchmark
source venv/bin/activate
pip install "aiperf @ git+https://github.com/ai-dynamo/aiperf.git"
```

Verify:

```bash
~/Desktop/smolbenchmark/venv/bin/aiperf --version
# should print 0.11.0 or later
```


## Running Benchmarks

```bash
bash benchmark_non_reasoning.sh [OPTIONS]
```

Run inside `tmux` for long sessions — the full sweep takes several hours:

```bash
tmux new-session -d -s bench && \
tmux send-keys -t bench "cd ~/Desktop/smolbenchmark/benchmark-mac-mini-m4 && \
bash benchmark_non_reasoning.sh" Enter && \
tmux attach -t bench
```

Detach: `Ctrl+B D` — reattach: `tmux attach -t bench`

**The script stops immediately on any failure** (bad download, server won't start, failed smoke test, gated-tokenizer 401, a single `aiperf` combo failing) rather than silently skipping the model and continuing the sweep — you'll see a `RUN STOPPED: <reason>` box the moment something breaks, instead of only finding out hours later when reading `report.md`. Fix the underlying issue, then re-run with `--resume <dir>` (see below) to continue exactly where it left off — already-completed combos are skipped automatically, so nothing needs to re-run.

Low disk space? Combine `--backend mlxlm` with `--stream` to download/benchmark/delete one model at a time instead of pulling the whole set upfront:

```bash
bash benchmark_non_reasoning.sh --backend mlxlm --stream
```

### Arguments


#### `--backend <llamacpp|mlxlm>`

- **Default:** `llamacpp`

Inference backend. `llamacpp` launches `llama-server` directly (GGUF, Q4_K_M). `mlxlm` launches `mlx_lm.server` against MLX 4-bit conversions of the same models instead — same aiperf sweep and methodology either way, so `report.md` rows are directly comparable across backends. Not every model has a published MLX 4-bit conversion; those are skipped automatically for `--backend mlxlm` (currently `nemotron-mini-4b` and `nemotron-nano-8b`).

```bash
bash benchmark_non_reasoning.sh --backend llamacpp   # GGUF via llama.cpp (default)
bash benchmark_non_reasoning.sh --backend mlxlm      # MLX 4-bit via mlx-lm
```


#### `--reqs <N>`

- **Default:** `20`

Number of requests per combo (prompt_len × gen_len cell).


#### `--only <model-name>`

- **Default:** all models

Run a single model by substring match. Example: `--only qwen3-8b`


#### `--resume <dir>`

Reuse an existing artifact directory, skipping combos that already have results.

```bash
bash benchmark_non_reasoning.sh \
  --resume artifacts/llamacpp/mac-mini-m4-llamacpp-YYYYMMDD-HHMM \
  --reqs 20
```


#### `--skip-download`

Skip the HuggingFace model download check. Use when all GGUFs are already present.


#### `--skip-smoke`

Skip the per-model smoke test (saves ~1 min per model, removes early-failure detection).


#### `--no-power`

Skip `powermetrics` entirely. No sudo required. Power and tok/J columns will be empty in the report.


#### `--stream`

Download one model, benchmark all of its combos, delete it, then move to the next model instead of downloading everything upfront. Keeps disk usage to roughly one model's size at a time instead of the full model set (GGUFs run 2-8 GB each, MLX conversions similar) — useful when disk space is tight. Only deletes what `--stream` itself downloaded this run; a model you already had on disk before starting is never touched.

```bash
bash benchmark_non_reasoning.sh --backend mlxlm --stream
```


#### `--dry-run`

Print the full model/combo list without executing anything.


## Output

Each run creates a timestamped directory:

```
artifacts/llamacpp/mac-mini-m4-llamacpp-YYYYMMDD-HHMM/
├── <model-name>/
│   └── gen<G>/
│       └── ctx<P>/
│           ├── profile_export_aiperf.json      # aiperf summary (TTFT, ITL, tok/s, …)
│           ├── profile_export.jsonl             # per-request nanosecond timestamps
│           ├── powermetrics.log                 # 100 ms power samples for this combo
│           ├── rss.log                          # 500 ms RSS samples (KB) for this combo
│           └── combo_info.json                  # model name, quant, ctx
└── report.md                                    # auto-generated after all models complete
```

`report.md` is written automatically at the end of the run. To regenerate it manually after a partial or resumed run, the report Python is embedded in the script and runs as the final step.
## Suite files

The [non-reasoning suite](non-reasoning-models/README.md) and [MoE suite](mixture-of-experts/README.md) each keep their benchmark entry point and artifacts in their own folder. Their report generators live in `lib/`; the MoE folder also keeps its three chart generators there. Run commands from the corresponding suite folder.
