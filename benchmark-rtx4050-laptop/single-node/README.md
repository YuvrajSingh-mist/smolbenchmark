# RTX 4050 Laptop (6 GB VRAM) — Single-Node Benchmark

Single-node multi-backend sweep (`llama.cpp` CUDA `SM_89`, **Ollama**, **ExLlamaV3** via TabbyAPI) + `aiperf`, adapted from [`benchmark-mac-mini-m4/mixture-of-experts/benchmark-moe.sh`](../../benchmark-mac-mini-m4/mixture-of-experts/benchmark-moe.sh).

## Hardware Target
- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (6 GB GDDR6 VRAM, Ada Lovelace `SM_89`)
- **System RAM:** 8 GB free RAM available for partial MoE expert offload (`-ngl`, llama.cpp / Ollama)
- **Telemetry:**
  - `nvidia-smi` at 50 ms (`power.draw`, `temperature.gpu`, `clocks.sm`, `memory.used`)
  - `ps -o rss=` at 50 ms on the active server PID (system RAM RSS)

## Metrics
- **Output `tok/J` (decode-phase):** `OSL_p50 / (decode_power_W × p50_decode_s)`, classifying `nvidia-smi` samples using `request_ack_ns` → `request_end_ns` from `profile_export.jsonl`.
- **Speed / latency:** `aiperf` p50 (`tok/s`, `TTFT`, `ITL`, `E2E`) over 20 requests at concurrency 1.

### Sweep

Mid/long-context grid (no 128–2k prompt points). Synthetic fixed-length prompts from aiperf; not a public dataset.

| Prompt tokens | 4096 | 8192 | 16384 | 30720 |
|---|---|---|---|---|
| **Gen tokens** | 256, 512, 1024 | 256, 512, 1024 | 256, 512, 1024 | 256, 512, 1024 |

**12 combos per model** × **20 requests per combo** × **concurrency 1** = 240 aiperf measurements per model per backend pass.

- **Context window:** `40960` tokens (`-c` / Ollama `num_ctx`) — room for max prompt 30720 + max gen 1024 plus chat-template headroom. Max prompt is **30720** (not 32768) so template overhead and generation still fit.
- **Canonical cell:** `ctx=30720`, `gen=1024` — longest prompt and longest generation in this sweep (headline “best” comparisons on the leaderboard often pin here).
- **Per-model caps:** if a model’s native `n_ctx` is smaller than the prompt length, that cell is **skipped** (logged, sweep continues). A few entries override `ctx_size` in `benchmark.sh` (e.g. SmallThinker caps below 40960).
- **Suite size (`--suite gpu`):** 13 models — 6 non-reasoning, 4 MoE, 3 Ternary-Bonsai → **156 cells** per backend when every combo runs. **`--suite hybrid`** adds 3 partial-`-ngl` MoE/Ternary models (same 12-cell grid each).
- **`--backend all` (default):** runs **llama.cpp → Ollama → ExLlamaV3** on the selected suite(s), with cooldown between combos/models/backends. ExLlama only runs models with a mapped **EXL3-4bpw** pack; others are skipped for that backend only.
- **Flow per model:** start server → **smoke** one short generation (unless `--skip-smoke`) → aiperf each `gen<G>/ctx<P>` folder → kill server. Failed cells are logged and skipped; re-run **`--resume <artifact-dir>`** with the same `--backend` / `--suite` flags to fill gaps (`profile_export_aiperf.json` present = done).
- **Filters:** `--only <substring>` limits models; `--dry-run` prints the planned matrix without servers.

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

**Official ExLlama rows** use only models in `EXL3_SOURCES` on **unmodified exllamav3 1.7.x** (plus **P3** tokenizers pin). Target **48** cells (**5** models × **12** combos). Packs that need wheel hacks (LFM2.5-2.6B U16 trellis, Ling gated-delta) are listed in **`SKIPPED.md`** and must **not** go to the leaderboard.

Optional **`EXLLAMAV3_TABBY_PATCHES=1`** applies **`patch_tabby_exllamav3.py`** (P1/P2) for **local experiments only** — results are not published.

#### Patch summary

| ID | Where | Models / symptom |
|---|---|---|
| **P1 — U16 trellis** | `exllamav3/loader/safetensors.py` → `convert_dtype` | **`lfm2.5-2.6b`** (0xzknw EXL3): `ValueError: Unknown dtype U16`, or after load `AssertionError: trellis is wrong datatype` |
| **P2 — list `alt_key`** | `exllamav3/modules/linear.py` → `Linear.load()` | **`ling-3.0-tiny-7.9b-a1.3b`** (gated-delta EXL3): `TypeError: can only concatenate list (not "str") to list` in `load_exl3` |
| **P3 — tokenizers pin** | Tabby venv via `uv pip` in `engines/exllamav3.sh` | Any model if venv has **tokenizers 1.x**: Tabby crashes at load with `AttributeError: ... no_truncation` |

#### What each patch does

**P1 (U16):** Some EXL3 trellis tensors are stored with safetensors dtype tag **`U16`**. Wheel `convert_dtype` only knows through **`U8`**, so load fails with `Unknown dtype U16`. After adding a mapper, **`LinearEXL3` still asserts `trellis.dtype == torch.int16`** (mapping to `uint16` fails that assert). The patch registers **`U16 → (torch.int16, np.int16, 2)`**: the file is read as 2-byte elements into an **`int16` tensor** — **same bits on disk, signed interpretation** for the existing CUDA path. That is **not** a numeric unsigned→signed conversion in Python; it is **bit reinterpretation** to match what exllamav3 1.7.x already expects. Drop this when upstream ships an official U16/trellis loader.

**P2 (`alt_key` list):** Some layers register **`alt_key` as a list of checkpoint prefixes**. Upstream does `keys += [self.alt_key]`, so `load_exl3` receives a list and `key + ".trellis"` blows up. The patch expands lists: `keys += self.alt_key` when `isinstance(..., list)`. This is enough for **load** on Ling’s EXL3 pack, but **not** for a full benchmark: on exllamav3 **1.7.4** (and current `master`, same `reconstruct.cu`), Tabby still dies in **`reconstruct_hgemm`** with `reconstruct slice exceeds packed tensor bounds` — a **pack/layout vs kernel** mismatch on **`BailingMoeV3ForCausalLM`**, not fixed upstream yet. Ling is **omitted from `EXL3_SOURCES`** until turboderp or 0xzknw ship a compatible pack/wheel.

**P3 (tokenizers):** Preflight pins **`tokenizers>=0.21.0,<0.22.0`** so Tabby stays compatible with exllamav3 1.7.x (`no_truncation()`).

#### When patches run

During `benchmark.sh` preflight, `ensure_tabbyapi` (`engines/exllamav3.sh`):

1. Installs or verifies Tabby `.[cu12]` + importable `exllamav3_ext` (prebuilt wheel from **`turboderp-org/exllamav3`**, not bare PyPI JIT)
2. Applies **P3** (tokenizers pin)
3. Runs **P1 + P2** only when **`EXLLAMAV3_TABBY_PATCHES=1`** (not used for the official 48-cell sweep)

Manual re-apply after reinstalling the Tabby venv:

```bash
~/tabbyAPI/venv/bin/python patch_tabby_exllamav3.py ~/tabbyAPI/venv/bin/python
```

Logs: `/tmp/exllama_patch.log`, `/tmp/exllama_import.log`.

Optional paths: `TABBYAPI_DIR` (`~/tabbyAPI`), `EXL3_DIR` (`~/exl3-models`).

Gap cells: `bash benchmark.sh --backend <backend> --resume <artifact-dir> --only <substring>`.

ExLlama **publishable** target is **48** cells (**5** models in `EXL3_SOURCES` × **12** combos). Ling and LFM2.5-2.6B ExLlama are out of scope (see **`SKIPPED.md`**). Artifact dirs may still contain extra experimental `exllamav3/` trees — exclude them from HF/leaderboard ingest.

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

### `--suite hybrid` (partial `-ngl`; llama.cpp / Ollama)

**ternary:** Ternary-Bonsai-2.5-27B (`-ngl 32`)  

**moe:** Mellum2.1-12B-A2.5B (`-ngl 16`), LFM2.5-8B-A1B (`-ngl 22`)

ExLlama still attempts hybrid-suite models when an EXL3 pack exists (GPU-resident; may OOM on 6 GB).

## Usage
```bash
# Validate plan without starting servers
bash benchmark.sh --dry-run
bash benchmark.sh --backend all --suite gpu --dry-run

# llama.cpp only, pure GPU suite
bash benchmark.sh --backend llamacpp --suite gpu

# Ollama only (same GGUFs)
bash benchmark.sh --backend ollama --suite gpu --skip-build

# ExLlamaV3 / TabbyAPI only
bash benchmark.sh --backend exllamav3 --suite gpu --skip-build

# Full comparison (default backend=all)
bash benchmark.sh --suite gpu

# Filter / resume
bash benchmark.sh --only qwen3.5 --backend llamacpp
bash benchmark.sh --resume artifacts/rtx4050-gpu-YYYYMMDD-HHMM
```
