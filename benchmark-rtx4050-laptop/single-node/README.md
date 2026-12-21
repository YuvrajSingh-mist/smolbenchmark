# RTX 4050 Laptop (6 GB VRAM) — Single-Node Benchmark

**GPU suite report:** [BLOG.md](./BLOG.md) · [charts](./artifacts/charts/) · latest run [`artifacts/rtx4050-gpu-20261216-0318/report.md`](artifacts/rtx4050-gpu-20261216-0318/report.md)  
**Hybrid suite report:** [BLOG-hybrid.md](./BLOG-hybrid.md) · [hybrid charts](./artifacts/charts/) · latest run [`artifacts/rtx4050-hybrid-20261218-0609/report.md`](artifacts/rtx4050-hybrid-20261218-0609/report.md)

Single-node multi-backend sweep (`llama.cpp` CUDA `SM_89`, **Ollama**, **ExLlamaV3** via TabbyAPI) + `aiperf`, adapted from [`benchmark-mac-mini-m4/mixture-of-experts/benchmark-moe.sh`](../../benchmark-mac-mini-m4/mixture-of-experts/benchmark-moe.sh).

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
- **Suite size (`--suite gpu`):** 13 models — 6 non-reasoning (`lfm3-1.7b`, `lfm2.5-2.6b`, `granite4.1-3b`, `gemma4-e2b`, `qwen3.5-4b`, `qwen3.5-2b`), 4 MoE (`ling-3.0-tiny-7.9b-a1.3b`, `smallthinker-4b-a0.6b`, `trinity-nano`, `granite4-h-tiny`), and 3 Ternary-Bonsai (`ternary-bonsai-2-9b`, `ternary-bonsai-2-4b`, `ternary-bonsai-2-2b`) → **156 cells** per GGUF backend (models that fit **fully on 6 GB VRAM** at `-ngl 99`). **`--suite hybrid`** adds 6 **oversized** models (`lfm2.5-8b-a1b`, `mellum2.1-12b-a2.5b`, `gemma-4-12b-it`, `ministral-3-14b-instruct-2512`, `ling-mini-2.0`, `gpt-oss-20b`) that need **6 GB VRAM + ~8 GB RAM** via partial `-ngl` (`HYBRID_NGL_UNIFIED=8`).
- **`--backend all` (default):** runs **llama.cpp → Ollama → ExLlamaV3** on the selected suite(s), with cooldown between combos/models/backends. ExLlama only runs models with a mapped **EXL3-4bpw** pack; others are skipped for that backend only.
- **Flow per model:** start server → **smoke** one short generation (unless `--skip-smoke`) → aiperf each `gen<G>/ctx<P>` folder → kill server. Failed cells are logged and skipped; re-run **`--resume <artifact-dir>`** with the same `--backend` / `--suite` flags to fill gaps (`profile_export_aiperf.json` present = done).
- **Filters:** `--only <substring>` limits models; `--dry-run` prints the planned matrix without servers.
- **Hugging Face datasets (`--suite gpu`):** [llama.cpp dataset](https://huggingface.co/datasets/YuvrajSingh9886/rtx4050-laptop-benchmark-llamacpp-gpu) · [Ollama dataset](https://huggingface.co/datasets/YuvrajSingh9886/rtx4050-laptop-benchmark-ollama-gpu) · [ExLlamaV3 dataset](https://huggingface.co/datasets/YuvrajSingh9886/rtx4050-laptop-benchmark-exllamav3-gpu) · [GPU suite collection](https://huggingface.co/collections/YuvrajSingh9886/rtx-4050-laptop-gpu-suite-6b224addebdbbd4a921a579b).

## Quantization (fair comparison)

Same quant type within each weight format — do not mix bit-widths across models you intend to rank:

| Format | Quant | Applies to |
|---|---|---|
| **GGUF** (llama.cpp + Ollama) | **`Q4_K_M`** | Every dense + moe model |
| **GGUF ternary** | **`Q2_0`** | Ternary-Bonsai only (native 1.58-bit) — not a Q4_K_M substitute |
| **EXL3** (ExLlamaV3 / TabbyAPI) | **`EXL3-4bpw`** | Every mapped ExLlama model (~4 bpw ≈ Q4_K_M) |

`report.md` is produced by [`generate_report.py`](generate_report.py) (called from `benchmark.sh`); the Quant column is taken from each combo’s `combo_info.json`.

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

ExLlama **publishable** target is **48** cells (**5** models in `EXL3_SOURCES` × **12** combos). Artifact dirs may still contain extra experimental `exllamav3/` trees — exclude them from HF/leaderboard ingest.

Repo-root `tools/` and any temporary files under `single-node/scripts/` are **local-only** (not in git). After a full run, `scripts/rtx4050_cleanup_ops.sh <artifact-dir>` deletes one-off queue/finish helpers when **156** Ollama + **48** publishable ExLlama cells are present.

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

## Candidate Models

### `--suite gpu` (`-ngl 99`)

**non-reasoning:** LFM3-1.7B, LFM2.5-2.6B, Granite-4.1-3B, Gemma-4-E2B-it, Qwen3.5-4B, Qwen3.5-2B  

**moe:** Ling-3.0-Tiny, SmallThinker-4B-A0.6B, Trinity-Nano-Preview, Granite-4.0-H-Tiny  

**ternary:** Ternary-Bonsai-2-9B / 2-4B / 2-2B (`Q2_0`)

### `--suite hybrid` (partial `-ngl` · 6 GB VRAM + system RAM)

**Only models too large for full GPU** at `-c 32768` / `Q4_K_M` on this laptop. Do **not** put “fits on 6 GB alone” MoE here (e.g. OLMoE-7B Q4 ~4.2 GB, Nemotron-3-Nano-4B ~2.8 GB belong in **`--suite gpu`**, not hybrid).

**In harness today (hybrid, 2025–2026 weights):** LFM2.5-8B-A1B, Mellum2.1, **Gemma-4-12b-it**, **Ministral-3-14B-Instruct-2512**, **Ling-mini-2.0**, **gpt-oss-20b** — **6 × 12 × 2 = 144 cells** @ **32k** ctx. **`HYBRID_NGL_UNIFIED=8`** (gpt-oss smoke policy; same `num_gpu` / `-ngl` on every hybrid row).

**Not for 6+8 GB hybrid:** 30B-class MoE (Qwen3-30B-A3B, Nemotron-30B-A3B, Granite-H-Small — ~18–22 GB Q4 weights alone).

| Model | `-ngl` / Ollama `num_gpu` | Notes |
|--------|---------------------------|--------|
| All hybrid rows | **`HYBRID_NGL_UNIFIED` (8)** | Same `-ngl` / `num_gpu` for fair “All” filter |

**Unified N (fair “All” + cross-backend):** one integer in `benchmark.sh` for every hybrid row. Recompute with:

```bash
bash benchmark.sh --hybrid-ngl-probe   # optional N sweep; default hybrid N is HYBRID_NGL_UNIFIED=16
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

**ExLlama and hybrid:** Tabby/ExLlamaV3 has **no** partial GPU offload (no Ollama-style `num_gpu`, no llama.cpp `-ngl`). A hybrid-suite ExLlama row is still **full EXL3 on GPU** — only **LFM2.5-8B-A1B** is attempted; **Mellum** has no EXL3 mapping and is skipped. Compare hybrid GGUF backends using **GPU load → Hybrid** on the leaderboard; ExLlama rows stay **Full GPU**.

**Ollama hybrid after a Modelfile fix:** `import_ollama_model` now runs `ollama rm local-<slug>` before each `ollama create`. To fix cells imported **before** `num_gpu` was added, remove stale tags once then resume: `ollama rm local-lfm2.5-8b-a1b local-mellum2.1-12b-a2.5b` and `bash benchmark.sh --backend ollama --suite hybrid --skip-build --resume <artifact-dir>` (or let the full `--suite hybrid` run hit Ollama after llamacpp).

## Usage
```bash
cd benchmark-rtx4050-laptop/single-node

# Plan only
bash benchmark.sh --dry-run --suite hybrid

# Hybrid MoE — one backend at a time (recommended on 6 GB; script handles DL, smoke, aiperf)
bash benchmark.sh --backend llamacpp --suite hybrid --skip-build
bash benchmark.sh --backend ollama     --suite hybrid --skip-build
# Hybrid backends: llama.cpp → (15 min cooldown) → Ollama
bash benchmark.sh --suite hybrid --skip-build

# Unified N smoke only (no aiperf):
bash hybrid_probe_run.sh

# Resume same artifact dir after gap / reboot
bash benchmark.sh --suite hybrid --skip-build --resume artifacts/rtx4050-hybrid-YYYYMMDD-HHMM

# Re-smoke one model or try a different -ngl (applies to every model in that invocation)
bash benchmark.sh --backend llamacpp --suite hybrid --only lfm2.5-8b --ngl 24 --skip-build --resume artifacts/rtx4050-hybrid-YYYYMMDD-HHMM

# GPU suite (unchanged)
bash benchmark.sh --backend llamacpp --suite gpu --skip-build
bash benchmark.sh --only qwen3.5 --backend llamacpp --resume artifacts/rtx4050-gpu-YYYYMMDD-HHMM
```

Auto-starts **tmux** session `rtx4050-bench` unless you are already inside tmux or use `--dry-run`.
