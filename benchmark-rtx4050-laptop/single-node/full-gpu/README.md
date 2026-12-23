# RTX 4050 Laptop (6 GB VRAM) — Full GPU Benchmark

[Single-node suites](../README.md) · [Hybrid suite](../hybrid/README.md) · [charts](artifacts/charts/) · [latest run report](artifacts/rtx4050-gpu-20261216-0318/report.md) · [skipped cells](SKIPPED.md)

This folder contains the full GPU harness, engine helpers, report and chart generators, and artifacts. `benchmark.sh` defaults to `--suite gpu`; run the other suite from its sibling folder.

Adapted from the [Mac Mini MoE harness](../../../benchmark-mac-mini-m4/mixture-of-experts/benchmark-moe.sh).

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

**156 cells per GGUF backend** (13 models × 12 combos); ExLlamaV3 runs the mapped models only. Each model/backend pass has 12 combos and 240 requests. Cells above a model’s native context limit are skipped.

## Suites

- **Full GPU (`--suite gpu`):** GPU offload at `-ngl 99`; run from `full-gpu/`.
- **Hybrid (`--suite hybrid`):** GPU + CPU/RAM offload at `-ngl 8` / `num_gpu 8`; run from `hybrid/`.

`--backend all` runs llama.cpp → Ollama → ExLlamaV3, with cooldowns between cells, models, and backends. Use `--only <substring>` to filter models or `--dry-run` to preview the matrix.

## Benchmark execution flow

The following diagrams follow the [runner](benchmark.sh), its [engine helpers](engines/), and the [report generator](lib/generate_report.py). They separate model setup, the per-cell request/telemetry loop, and offline energy aggregation.

### 1. Plan the run and prepare a model

```mermaid
flowchart TD
    A["Parse CLI; select suite, backend and model filter<br/>Create artifact path or reuse --resume directory"] --> B{"--dry-run?"}
    B -->|Yes| C["Print selected models and prompt/output grid<br/>No servers, requests or report"]
    B -->|No| D["Check GPU/VRAM, available RAM, aiperf/hf and toolchain<br/>Prepare selected engines; build llama.cpp unless --skip-build"]
    D --> E["Resolve selected weights<br/>Download missing mapped GGUF/EXL3 files"]
    E --> F["Enter backend then model loops<br/>Apply suite and --only filters"]
    F --> G{"Selected backend"}
    G -->|llama.cpp| H["Require GGUF; launch CUDA llama-server<br/>-ngl 99; flash attention; no prompt cache; ignore EOS"]
    G -->|Ollama| I["Require same GGUF; ensure daemon is running<br/>Import Modelfile with num_gpu 99<br/>Warm model with a one-token request"]
    G -->|ExLlamaV3| X["Require mapped EXL3 pack; start TabbyAPI<br/>Full GPU residency; use server-reported model ID"]
    H --> J{"Startup/readiness succeeds?"}
    I --> J
    X --> J
    J -->|No| K["Log skipped model; clean up where applicable<br/>Continue to next model"]
    J -->|Yes| L{"Smoke test enabled?"}
    L -->|Yes| M{"Short generation succeeds?"}
    M -->|No| K
    M -->|Yes| N{"--smoke-only?"}
    L -->|--skip-smoke| N
    N -->|Yes| O["Unload/stop model; cooldown; continue<br/>Exit after smoke summary; no benchmark report"]
    N -->|No| P["Run this model's generation × prompt cells<br/>See diagram 2"]
```

With all backends selected, the order is llama.cpp → Ollama → ExLlamaV3. A missing EXL3 mapping skips that model; a Tabby extension setup failure drops ExLlama from a mixed run, but fails an ExLlama-only run. `--preflight-only` exits after engine checks, before the weight-download and sweep stages.

### 2. Execute a cell and capture telemetry

```mermaid
flowchart TD
    A["For GEN = 256, 512, 1024<br/>For prompt = 4096, 8192, 16384, 30720"] --> B{"profile_export_aiperf.json<br/>already exists in cell directory?"}
    B -->|Yes| C["Skip cell: presence-based resume<br/>No request-quality revalidation"]
    B -->|No| D{"Prompt length below<br/>model server context limit?"}
    D -->|No| C
    D -->|Yes| E{"Backend alive or recovery succeeds?<br/>llama.cpp/Tabby: ensure server<br/>Ollama: probe daemon and recover"}
    E -->|No| F["Log model failure; abandon remaining cells<br/>Stop/unload model and advance"]
    E -->|Yes| G["Write combo_info.json<br/>Backend, model, family, quant, offload, GEN, prompt"]
    G --> H["Start concurrent telemetry<br/>nvidia-smi: power, temperature, SM clock, VRAM<br/>Server PID RSS; approximately 50 ms sampling"]
    H --> I["aiperf sends synthetic fixed-length chat prompts<br/>Streaming; concurrency 1; 20 requests by default<br/>Prompt stddev 0; seed 42; target GEN tokens"]
    I --> J["Backend performs prefill, then streams generated tokens<br/>aiperf records per-request timing and actual output length"]
    J --> K{"aiperf command succeeds?"}
    K -->|No / timeout| L["Log failure; retain whatever artifacts were exported<br/>Continue sweep; do not abort the whole run"]
    K -->|Yes| M["Retain aggregate JSON/CSV and request JSONL"]
    L --> N["Stop RSS and GPU telemetry"]
    M --> N
    N --> O["10 s cooldown if not the last grid position"]
    O --> Q{"More cells for this model?"}
    C --> Q
    Q -->|Yes| A
    Q -->|No| R["Stop llama.cpp/Tabby or unload Ollama model<br/>30 s model cooldown; advance model"]
    R --> S["After model loop, advance backend<br/>45 s between backends; stop servers before switching"]
```

Ollama uses legacy `max_tokens`, an empty stop list, and an ignore-EOS server wrapper to reduce output-length differences versus llama.cpp. The normal request timeout is 180 s; actual OSL is still measured rather than assumed to equal GEN. `--no-power` disables GPU telemetry, so energy cannot be calculated. Startup and smoke failures skip a model; a failed aiperf command continues to the next cell. An exported aggregate JSON is enough to skip that cell on a later resume, even if it contains only partial requests.

### 3. Turn saved samples into a report

```mermaid
flowchart TD
    A["Sweep finishes with benchmarked models<br/>benchmark.sh calls lib/generate_report.py"] --> B["Read aggregate aiperf exports<br/>Report p50 throughput, TTFT, ITL and request latency"]
    A --> C["Read each request's JSONL timing and token count<br/>Read timestamped nvidia_smi.log power samples"]
    C --> D["Compute first-token timestamp<br/>request_start_ns + TTFT_ms × 1e6<br/>Interval ends at request_end_ns"]
    D --> E{"Valid timing and token count;<br/>power brackets both boundaries;<br/>no sample gap above 1 s?"}
    E -->|No| F["Exclude request from energy aggregation<br/>No median-power or request-start fallback"]
    E -->|Yes| G["Interpolate power at interval boundaries<br/>Integrate trapezoids to estimate request GPU joules"]
    G --> H["Sum matched request tokens, joules and durations<br/>tok/J = summed tokens / summed joules<br/>Decode W = summed joules / summed seconds"]
    F --> I["Record matched/eligible request coverage<br/>Unavailable energy is displayed as a dash"]
    H --> I
    B --> J["Write artifact-directory report.md<br/>Include whole-cell memory/thermal maxima"]
    I --> J
    K["Separate manual step: run chart generator in lib/<br/>Configured artifact directory supplies chart data"] --> L["Recompute energy using the same energy.py helper<br/>Write artifacts/charts PNGs"]
    C -.-> K
```

Report generation runs after the sweep, not after each cell. A dry run, smoke-only run, or run with no benchmarked models exits without generating this report. Charts are a separate manual command; the benchmark does not automatically generate them or publish results. GPU energy excludes CPU/RAM power, especially relevant to hybrid offload. The token numerator includes the first token although its generation precedes the measured interval.

## Quantization (fair comparison)

Same quant type within each weight format — do not mix bit-widths across models you intend to rank:

| Format | Quant | Applies to |
|---|---|---|
| **GGUF** (llama.cpp + Ollama) | **`Q4_K_M`** | Every dense + moe model |
| **GGUF ternary** | **`Q2_0`** | Ternary-Bonsai only (native 1.58-bit) — not a Q4_K_M substitute |
| **EXL3** (ExLlamaV3 / TabbyAPI) | **`EXL3-4bpw`** | Every mapped ExLlama model (~4 bpw ≈ Q4_K_M) |

`report.md` is produced by [`generate_report.py`](lib/generate_report.py) (called from `benchmark.sh`); the Quant column is taken from each combo’s `combo_info.json`.

## Backends

| Backend | Flag | Weights | Server | Notes |
|---|---|---|---|---|
| **llama.cpp** | `--backend llamacpp` | GGUF in `$GGUF_DIR` | `llama-server` `:8080` | CUDA build pinned to `b13085` |
| **Ollama** | `--backend ollama` | Same GGUFs via Modelfile | `ollama serve` `:11434` | Must be **v0.40.22** (vendors llama.cpp `b13085`) |
| **ExLlamaV3** | `--backend exllamav3` | EXL3 packs in `$EXL3_DIR/<model>` | TabbyAPI `:5000` | Skips models with no public EXL3 mapping |
| **all** | `--backend all` (default) | — | — | Runs llamacpp → ollama → exllamav3 with cooldown |

## Prerequisites (Linux or WSL2)

`benchmark.sh` runs pre-flight checks automatically:
- Verifies `nvidia-smi` (GPU, VRAM, driver) and system RAM
- Prefers the workspace uv venv (`~/Data/smolbenchmark/venv`) for `aiperf` / `hf`
- Auto-clones and builds **pinned** `llama.cpp` (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89`) unless `--skip-build`
- For Ollama: requires `ollama` on `PATH` at the pinned version
- For ExLlama: clones TabbyAPI into `$TABBYAPI_DIR` (`~/tabbyAPI`), creates `$TABBYAPI_DIR/.venv`, installs deps / `exllamav3`

You need `tmux`, `cmake`/`ninja`, a C++ toolchain, and CUDA `nvcc` on `PATH` (for llama.cpp).

### Matched llama.cpp ↔ Ollama versions

For fair backend comparisons, both stacks must share the same llama.cpp generation:

| Component | Pin | Why |
|---|---|---|
| **llama.cpp** | tag **`b13085`** (`LLAMACPP_REF`) | Exact build Ollama v0.40.22 vendors (`LLAMA_CPP_VERSION`) |
| **Ollama** | **`v0.40.22`** (`REQUIRED_OLLAMA_VERSION`) | Same ggml/llama.cpp lineage; also ≥ the Q2_0 reader fix (0.40.6+) |

Both are past **`b11556`**, so Ternary-Bonsai `Q2_0` is valid on either side.

**Preflight auto-installs** when `--backend ollama|all` needs them (no sudo required for the happy path):

- **Ollama** → downloads `ollama-linux-amd64.tar.zst` for the pin into `~/.local/ollama/` and puts it on `PATH`
- **tmux** → user-local extract from the distro `.deb` into `~/.local/` if missing
- **cmake / ninja** → `uv pip install` into the workspace venv if missing
- **CUDA** → discovers `nvidia/cu13` wheels (e.g. prime-rl `.venv`) and sets `CUDA_HOME` / `libcudart`

If a system-wide Ollama is already on `PATH` at the wrong version, preflight **replaces it with the user-local pin**. Override only as a pair via `LLAMACPP_REF` / `REQUIRED_OLLAMA_VERSION`.

### ExLlamaV3 / TabbyAPI

EXL3 is a different quant format than GGUF. The harness maps only public **4 bpw** packs (see `EXL3_SOURCES` in `benchmark.sh`) so ExLlama rows stay fair against GGUF `Q4_K_M`. Models without a 4bpw Tabby-compatible pack (Granite, Gemma-4 E2B, SmallThinker, Ternary-Bonsai, Mellum Padra-native, …) are **skipped** for `exllamav3` unless you drop a 4bpw pack under `$EXL3_DIR/<model-name>/`.

```bash
export TABBYAPI_DIR=$HOME/tabbyAPI
export EXL3_DIR=$HOME/exl3-models
# Optional: pre-create Tabby venv if auto-install fails on your CUDA wheel set
```

Official Tabby path: install **TabbyAPI** with `pip install -U ".[cu12]"`, which pulls a **prebuilt** `exllamav3` wheel from **`https://github.com/turboderp-org/exllamav3`** (not the old `turboderp/exllamav3` name). Do **not** `pip install exllamav3` from bare PyPI — that ships sources and triggers a long CUDA JIT.

**Official ExLlama rows** use only models in `EXL3_SOURCES` on **stock exllamav3 1.7.x** (no wheel edits). Preflight pins **`tokenizers>=0.21.0,<0.22.0`** in the Tabby venv. Do not publish **LFM2.5-2.6B** (U16 trellis pack) or **Ling-3.0-tiny** (EXL3 forward broken on stock wheel) to the leaderboard or HF.

During `benchmark.sh` preflight, `ensure_tabbyapi` (`engines/exllamav3.sh`) installs Tabby `.[cu12]`, verifies `exllamav3_ext`, and applies the tokenizers pin. Log: `/tmp/exllama_import.log`.

Optional paths: `TABBYAPI_DIR` (`~/tabbyAPI`), `EXL3_DIR` (`~/exl3-models`).

Gap cells: `bash benchmark.sh --backend <backend> --resume <artifact-dir> --only <substring>`.

ExLlama **publishable** target is **48** cells (**4** GPU-suite models in `EXL3_SOURCES` × **12** combos). Artifact dirs may still contain extra experimental `exllamav3/` trees — exclude them from HF/leaderboard ingest.

Repo-root `tools/` and any temporary files under `single-node/full-gpu/scripts/` are **local-only** (not in git). After a full run, `scripts/rtx4050_cleanup_ops.sh <artifact-dir>` deletes one-off queue/finish helpers when **156** Ollama + **48** publishable ExLlama cells are present.

## Artifact layout

```
artifacts/rtx4050-<suite>-YYYYMMDD-HHMM/
  llamacpp/
    non-reasoning/<model>/gen*/ctx*/
    moe/<model>/gen*/ctx*/
    ternary/<model>/gen*/ctx*/
  ollama/
    non-reasoning|moe|ternary/...
  exllamav3/
    non-reasoning|moe|ternary/...   # only models with EXL3 packs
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

## Candidate models

| Model | Family | GGUF quant |
|---|---|---|
| LFM3-1.7B | Dense | Q4_K_M |
| LFM2.5-2.6B | Dense | Q4_K_M |
| Granite-4.1-3B | Dense | Q4_K_M |
| Gemma-4-E2B-it | Dense | Q4_K_M |
| Qwen3.5-4B | Dense | Q4_K_M |
| Qwen3.5-2B | Dense | Q4_K_M |
| Ling-3.0-Tiny-7.9B-A1.3B | MoE | Q4_K_M |
| SmallThinker-4B-A0.6B | MoE | Q4_K_M |
| Trinity-Nano-Preview | MoE | Q4_K_M |
| Granite-4.0-H-Tiny | MoE | Q4_K_M |
| Ternary-Bonsai-2-9B | Ternary | Q2_0 |
| Ternary-Bonsai-2-4B | Ternary | Q2_0 |
| Ternary-Bonsai-2-2B | Ternary | Q2_0 |

- llama.cpp and Ollama use the GGUF quants above.
- ExLlamaV3 uses mapped EXL3-4bpw packs; models without a compatible pack are skipped.

## Usage

```bash
cd benchmark-rtx4050-laptop/single-node/full-gpu

# Plan only; defaults to --suite gpu
bash benchmark.sh --dry-run

# Run one backend or all supported backends
bash benchmark.sh --backend llamacpp --skip-build
bash benchmark.sh --backend ollama --skip-build
bash benchmark.sh --skip-build

# Resume this suite's artifact directory
bash benchmark.sh --skip-build --resume artifacts/rtx4050-gpu-YYYYMMDD-HHMM

# Generate charts after updating the run path in the generator
python3 lib/generate_combined_charts.py
```

Auto-starts **tmux** session `rtx4050-bench` unless you are already inside tmux or use `--dry-run`. Artifacts are written under this folder; pass the moved artifact path when resuming an older run.

## Report and chart helpers

The benchmark calls [`lib/generate_report.py`](lib/generate_report.py) to write the run’s `report.md`. To regenerate it manually from this suite folder:

```bash
python3 lib/generate_report.py <artifact-dir>
```

Chart generators live in `lib/` and run separately after the benchmark. Update their hardcoded run directories before generating charts; output stays in this suite’s `artifacts/charts/`.

```bash
python3 lib/generate_combined_charts.py
```
