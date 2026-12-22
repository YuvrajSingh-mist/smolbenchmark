# RTX 4050 Laptop (6 GB VRAM) — Hybrid GPU + CPU Benchmark

[Single-node suites](../README.md) · [Full GPU suite](../full-gpu/README.md) · [charts](artifacts/charts/) · [latest run report](artifacts/rtx4050-hybrid-20261218-0609/report.md) · [skipped cells](SKIPPED.md)

This folder contains the hybrid GPU + CPU harness, engine helpers, report and chart generators, and artifacts. `benchmark.sh` defaults to `--suite hybrid`; run the other suite from its sibling folder.

Adapted from the [Mac Mini MoE harness](../../../benchmark-mac-mini-m4/mixture-of-experts/benchmark-moe.sh).

## Hardware Target
- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (6 GB GDDR6 VRAM, Ada Lovelace `SM_89`)
- **System RAM:** 8 GB free RAM available for partial MoE expert offload (`-ngl`, llama.cpp / Ollama)
- **Telemetry:**
  - `nvidia-smi` at 50 ms (`power.draw`, `temperature.gpu`, `clocks.sm`, `memory.used`)
  - `ps -o rss=` at 50 ms on the active server PID (system RAM RSS)

## Metrics

- **Speed / latency:** aiperf p50 (`tok/s`, `TTFT`, `ITL`, `E2E`), 20 requests, concurrency 1.
- **Power:** median `nvidia-smi power.draw` in decode windows (`profile_export.jsonl`) — **GPU only**, not laptop wall.
- **tok/J (decode-phase):** `OSL_p50 / (decode_power_W × p50_decode_s)`.

### Sweep

Mid/long-context grid (no 128–2k prompt points). Synthetic fixed-length prompts from aiperf; not a public dataset.

| Prompt tokens | 4096 | 8192 | 16384 | 30720 |
|---|---|---|---|---|
| **Gen tokens** | 256, 512, 1024 | 256, 512, 1024 | 256, 512, 1024 | 256, 512, 1024 |

**12 combos per model** × **20 requests per combo** × **concurrency 1** = 240 aiperf measurements per model per backend pass.

- **aiperf workload:** No external prompt dataset. Each cell sets `--synthetic-input-tokens-mean` and `--output-tokens-mean` to the `(ctx, gen)` pair, stddev `0`, `--endpoint-type chat`, streaming, concurrency `1`, `--random-seed 42`, `20` requests.
- **Context window:** **`32768` max** (`-c` / Ollama `num_ctx`) — largest prompt **30720** + gen **1024** fits in 32k. No server ctx above 32k.
- **Canonical cell:** `ctx=30720`, `gen=1024` — longest prompt and longest generation in this sweep (headline “best” comparisons on the leaderboard often pin here).
- **Per-model caps:** if a model’s native `n_ctx` is smaller than the prompt length, that cell is **skipped** (logged, sweep continues).
- **Suite size (`--suite hybrid`):** 6 6 **oversized** models (`lfm2.5-8b-a1b`, `mellum2.1-12b-a2.5b`, `gemma-4-12b-it`, `ministral-3-14b-instruct-2512`, `ling-mini-2.0`, `gpt-oss-20b`) that need **6 GB VRAM + ~8 GB RAM** via partial `-ngl` (`HYBRID_NGL_UNIFIED=8`). **144 cells** across llama.cpp and Ollama (6 models × 12 combos × 2 backends).
- **`--backend all` (default):** runs **llama.cpp → Ollama**, with a 15-minute cooldown between backends. ExLlamaV3 does not support this partial-offload suite.
- **Flow per model:** start server → **smoke** one short generation (unless `--skip-smoke`) → aiperf each `gen<G>/ctx<P>` folder → kill server. Failed cells are logged and skipped; re-run **`--resume <artifact-dir>`** with the same `--backend` / `--suite` flags to fill gaps (`profile_export_aiperf.json` present = done).
- **Filters:** `--only <substring>` limits models; `--dry-run` prints the planned matrix without servers.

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

Both are past **`b11556`**, so Ternary-Bonsai `Q2_0` is valid on either side.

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

## Candidate Models

### `--suite hybrid` (partial `-ngl` · 6 GB VRAM + system RAM)

**Only models too large for full GPU** at `-c 32768` / `Q4_K_M` on this laptop. Do **not** put “fits on 6 GB alone” MoE here (e.g. OLMoE-7B Q4 ~4.2 GB, Nemotron-3-Nano-4B ~2.8 GB belong in **`--suite gpu`**, not hybrid).

**In harness today (hybrid, 2025–2026 weights):** LFM2.5-8B-A1B, Mellum2.1, **Gemma-4-12b-it**, **Ministral-3-14B-Instruct-2512**, **Ling-mini-2.0**, **gpt-oss-20b** — **6 × 12 × 2 = 144 cells** @ **32k** ctx. **`HYBRID_NGL_UNIFIED=8`** (gpt-oss smoke policy; same `num_gpu` / `-ngl` on every hybrid row).

**Not for 6+8 GB hybrid:** 30B-class MoE (Qwen3-30B-A3B, Nemotron-30B-A3B, Granite-H-Small — ~18–22 GB Q4 weights alone).

| Model | `-ngl` / Ollama `num_gpu` | Notes |
|--------|---------------------------|--------|
| All hybrid rows | **`HYBRID_NGL_UNIFIED` (8)** | Same `-ngl` / `num_gpu` for fair “All” filter |

**Unified N (fair “All” + cross-backend):** one integer in `benchmark.sh` for every hybrid row. Recompute with:

```bash
bash benchmark.sh --hybrid-ngl-probe   # optional N sweep; default hybrid N is HYBRID_NGL_UNIFIED=8
bash benchmark.sh --suite hybrid --smoke-only --skip-build   # load + chat smoke all hybrid rows once
```

Hybrid **`ngl`** is **per-model** in `MODELS[]` (`99` → `HYBRID_NGL_UNIFIED` fallback). Optional probe: `bash benchmark.sh --hybrid-ngl-probe`.

**Where values came from:** automated probe on this laptop (6 GB VRAM + ~8 GB RAM), not vendor recipes. Community practice for llama.cpp MoE on consumer GPUs is the same knob: raise `-ngl` until VRAM is full, accept CPU/RAM for the rest ([ggml `--gpu-layers` / `-ngl`](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md), Ollama [`num_gpu`](https://github.com/ollama/ollama/blob/main/docs/modelfile.md)). There is no widely published “use exactly 22 for LFM2.5-8B on 4050” recipe; treat these as **harness constants** unless you re-smoke and pass `--ngl N`.

**Per-backend flags (hybrid MoE — applied by `benchmark.sh`, not hand-tuned):**

| | llama.cpp | Ollama | ExLlamaV3 / Tabby |
|--|-----------|--------|-------------------|
| GPU split | `-ngl <table>` | Modelfile `PARAMETER num_gpu <same>` | **Not used** — `--suite hybrid` runs **llama.cpp + Ollama only** (no ExLlama) |
| Context | `-c 32768` | `num_ctx 32768` | `max_seq_len` / `cache_size` 32768 |
| Decode fairness | `-fa 1 --temp 0 --ignore-eos --no-cache-prompt --cache-ram 0 --parallel 1` | `OLLAMA_FLASH_ATTENTION=1`, temp 0, `--ignore-eos` wrapper on vendored `llama-server` | `temperature.override: 0`, `max_batch_size: 1` |
| Thinking off (LFM) | `--chat-template-kwargs '{"enable_thinking":false}'` | (no `think` param on v0.40.22) | n/a |


**Ollama hybrid after a Modelfile fix:** `import_ollama_model` now runs `ollama rm local-<slug>` before each `ollama create`. To fix cells imported **before** `num_gpu` was added, remove stale tags once then resume: `ollama rm local-lfm2.5-8b-a1b local-mellum2.1-12b-a2.5b` and `bash benchmark.sh --backend ollama --suite hybrid --skip-build --resume <artifact-dir>` (or let the full `--suite hybrid` run hit Ollama after llamacpp).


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

Optional layer probe: `bash benchmark.sh --hybrid-ngl-probe`. To smoke-test without aiperf, run `bash benchmark.sh --smoke-only --skip-build`.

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
