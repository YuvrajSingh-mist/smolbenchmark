#!/usr/bin/env bash
# benchmark.sh — Single-node LLM & MoE benchmark for NVIDIA RTX 4050 Laptop (6 GB VRAM + 8 GB free RAM)
#
# Backends: llama.cpp CUDA (SM_89), Ollama (same GGUFs), ExLlamaV3 via TabbyAPI (EXL3 packs).
# Engine helpers: lib/common.sh + engines/{llamacpp,ollama,exllamav3}.sh
#
# Usage:
#   bash benchmark.sh                      # all backends × all suites
#   bash benchmark.sh --backend llamacpp   # llama.cpp only
#   bash benchmark.sh --backend ollama
#   bash benchmark.sh --backend exllamav3
#   bash benchmark.sh --backend all
#   bash benchmark.sh --suite gpu|hybrid|all
#   bash benchmark.sh --only qwen3.5
#   bash benchmark.sh --reqs 20
#   bash benchmark.sh --skip-smoke
#   bash benchmark.sh --skip-build
#   bash benchmark.sh --dry-run
#   bash benchmark.sh --preflight-only   # GGUF/EXL3 + backends only (no aiperf sweep)
#   bash benchmark.sh --smoke-only       # load + chat smoke per model, no aiperf cells
#   bash benchmark.sh --resume DIR
#   bash benchmark.sh --no-power

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/common.sh"

# ── Auto-relaunch inside tmux if not already there (skip for --dry-run / probe helpers) ─
_skip_tmux=0
for _a in "$@"; do
    case "$_a" in --dry-run|--preflight-only|--hybrid-ngl-probe|--smoke-only) _skip_tmux=1; break ;; esac
done
if [ -z "${TMUX:-}" ] && [ "$_skip_tmux" = 0 ]; then
    ensure_tmux || exit 1
    SESSION="rtx4050-bench"
    tmux kill-session -t "$SESSION" 2>/dev/null || true
    # Preserve PATH/CUDA so the inner session sees the same toolchain
    local_cmd="export PATH=$(printf '%q' "$PATH")"
    [ -n "${LD_LIBRARY_PATH:-}" ] && local_cmd+="; export LD_LIBRARY_PATH=$(printf '%q' "$LD_LIBRARY_PATH")"
    [ -n "${LIBRARY_PATH:-}" ] && local_cmd+="; export LIBRARY_PATH=$(printf '%q' "$LIBRARY_PATH")"
    [ -n "${CUDA_HOME:-}" ] && local_cmd+="; export CUDA_HOME=$(printf '%q' "$CUDA_HOME")"
    if [ $# -gt 0 ]; then
        tmux new-session -d -s "$SESSION" \
            "$local_cmd; bash $(realpath "$0") $(printf '%q ' "$@"); echo 'Done — press Enter to exit'; read"
    else
        tmux new-session -d -s "$SESSION" \
            "$local_cmd; bash $(realpath "$0"); echo 'Done — press Enter to exit'; read"
    fi
    echo "Launched in tmux session '$SESSION'"
    echo "Attach with:  tmux attach -t $SESSION"
    exit 0
fi
unset _skip_tmux _a
# ── Config ────────────────────────────────────────────────────────────────────
BACKEND_FILTER="all"   # all | llamacpp | ollama | exllamav3
SUITE_FILTER="all"     # all | gpu | hybrid
REQS=20
ONLY_MODEL=""
SKIP_SMOKE=0
SKIP_BUILD=0
DRY_RUN=0
PREFLIGHT_ONLY=0
HYBRID_NGL_PROBE=0
SMOKE_ONLY=0
RESUME_DIR=""
NO_POWER=0
NGL_OVERRIDE=""
CUDA_ARCH="${CUDA_ARCH:-89}"
CONCURRENCY=1
SLICE_DURATION=30
RANDOM_SEED=42
REQUEST_TIMEOUT=180
COOLDOWN_COMBO=10
COOLDOWN_MODEL=30
COOLDOWN_BACKEND=45      # gpu / all suite between backends (seconds)
COOLDOWN_BACKEND_HYBRID=900   # hybrid: 15 min between llama.cpp and Ollama
GPU_COOLDOWN_TEMP_MAX=38
SERVER_STARTUP_TIMEOUT=300

# Laptop GPU workloads are mid/long-context; skip tiny 256–2k prompts.
# Server ctx capped at 32k (max prompt 30720 + max gen 1024 fits in 32768).
# SmallThinker natively caps n_ctx at 32768 (30720-prompt → HTTP 400 on some builds).
PROMPT_LENGTHS=(4096 8192 16384 30720)
GEN_LENGTHS=(256 512 1024)
CONTEXT_SIZE=32768

LLAMACPP_SRC_DIR="${LLAMACPP_SRC_DIR:-$HOME/llama.cpp}"
LLAMACPP_BIN="${LLAMACPP_BIN:-$LLAMACPP_SRC_DIR/build/bin/llama-server}"
LLAMACPP_PORT=8080
OLLAMA_PORT=11434
TABBY_PORT=5000
# Pin llama.cpp + Ollama to a matched pair for fair backend comparisons.
# Ollama v0.40.22 vendors llama.cpp b13085 (see ollama/LLAMA_CPP_VERSION).
# Both are >= b11556 so Ternary-Bonsai Q2_0 is supported.
LLAMACPP_REF="${LLAMACPP_REF:-b13085}"
REQUIRED_OLLAMA_VERSION="${REQUIRED_OLLAMA_VERSION:-0.40.22}"

TABBYAPI_DIR="${TABBYAPI_DIR:-$HOME/tabbyAPI}"
# Official Tabby layout is tabbyAPI/venv (start.sh). Prefer that over a custom .venv.
TABBY_VENV="${TABBY_VENV:-}"
if [ -z "$TABBY_VENV" ]; then
    if [ -x "$TABBYAPI_DIR/venv/bin/python" ]; then
        TABBY_VENV="$TABBYAPI_DIR/venv"
    elif [ -x "$TABBYAPI_DIR/.venv/bin/python" ]; then
        TABBY_VENV="$TABBYAPI_DIR/.venv"
    else
        TABBY_VENV="$TABBYAPI_DIR/venv"
    fi
fi
EXL3_DIR="${EXL3_DIR:-$HOME/exl3-models}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GGUF_DIR="${GGUF_DIR:-$HOME/gguf-models}"
POWER_PIDFILE="/tmp/blog_bench_rtx4050_power.pid"
RSS_PIDFILE="/tmp/blog_bench_rtx4050_rss.pid"
SERVER_PIDFILE="/tmp/blog_bench_rtx4050_server.pid"
TABBY_PIDFILE="/tmp/blog_bench_rtx4050_tabby.pid"

# ── Quantization policy (fair comparison) ─────────────────────────────────────
# llama.cpp / Ollama (GGUF):
#   - dense + moe families → Q4_K_M for every model
#   - ternary family      → Q2_0 only (native 1.58-bit Ternary-Bonsai); do NOT
#                           cross-compare tok/J against Q4_K_M rows on bit-width
# ExLlamaV3 (EXL3):
#   - EXL3-4bpw (~4 bits/weight) for every mapped model — closest fair match to Q4_K_M
GGUF_QUANT_DEFAULT="Q4_K_M"
TERNARY_QUANT="Q2_0"
EXL3_QUANT="EXL3-4bpw"

# ── Model table: name|suite|family|quant|ngl|gguf_path|tokenizer|ctx_size ─────
# suite:
#   gpu    = fits purely on GPU / RTX 4050 6 GB VRAM (-ngl 99)
#   hybrid = partial -ngl (GPU layers + CPU/RAM offload): large MoE + large dense. Not ternary.
# family (artifact subfolder under <backend>/):
#   non-reasoning = dense instruct; optional thinking disabled for this sweep
#   moe           = sparse / hybrid-MoE architectures
#   ternary       = PrismML Ternary-Bonsai (native Q2_0 — not Q4_K_M)
declare -a MODELS=(
    # ── non-reasoning (dense) — GPU — all Q4_K_M ─────────────────────────────
    "lfm3-1.7b|gpu|non-reasoning|$GGUF_QUANT_DEFAULT|99|$GGUF_DIR/LFM3-1.7B-Q4_K_M.gguf|LiquidAI/LFM3-1.7B|32768"
    "lfm2.5-2.6b|gpu|non-reasoning|$GGUF_QUANT_DEFAULT|99|$GGUF_DIR/LFM2.5-2.6B-Q4_K_M.gguf|LiquidAI/LFM2.5-2.6B|32768"
    "granite4.1-3b|gpu|non-reasoning|$GGUF_QUANT_DEFAULT|99|$GGUF_DIR/granite-4.1-3b-Q4_K_M.gguf|ibm-granite/granite-4.1-3b|32768"
    "gemma4-e2b|gpu|non-reasoning|$GGUF_QUANT_DEFAULT|99|$GGUF_DIR/gemma-4-E2B-it-Q4_K_M.gguf|google/gemma-4-E2B-it|32768"
    "qwen3.5-4b|gpu|non-reasoning|$GGUF_QUANT_DEFAULT|99|$GGUF_DIR/Qwen3.5-4B-Q4_K_M.gguf|Qwen/Qwen3.5-4B|32768"
    "qwen3.5-2b|gpu|non-reasoning|$GGUF_QUANT_DEFAULT|99|$GGUF_DIR/Qwen3.5-2B-Q4_K_M.gguf|Qwen/Qwen3.5-2B|32768"

    # ── moe — GPU — all Q4_K_M ────────────────────────────────────────────────
    "ling-3.0-tiny-7.9b-a1.3b|gpu|moe|$GGUF_QUANT_DEFAULT|99|$GGUF_DIR/Ling-3.0-tiny-Q4_K_M.gguf|inclusionAI/Ling-3.0-tiny|32768"
    "smallthinker-4b-a0.6b|gpu|moe|$GGUF_QUANT_DEFAULT|99|$GGUF_DIR/SmallThinker-4BA0.6B-Instruct-Q4_K_M.gguf|PowerInfer/SmallThinker-4BA0.6B-Instruct|32768"
    "trinity-nano|gpu|moe|$GGUF_QUANT_DEFAULT|99|$GGUF_DIR/Trinity-Nano-Preview-Q4_K_M.gguf|arcee-ai/Trinity-Nano-Preview|32768"
    "granite4-h-tiny|gpu|moe|$GGUF_QUANT_DEFAULT|99|$GGUF_DIR/granite-4.0-h-tiny-Q4_K_M.gguf|ibm-granite/granite-4.0-h-tiny|32768"

    # ── ternary — native Q2_0 (not comparable bit-width to Q4_K_M) ────────────
    "ternary-bonsai-2-9b|gpu|ternary|$TERNARY_QUANT|99|$GGUF_DIR/Ternary-Bonsai-2-9B-Q2_0.gguf|Qwen/Qwen3.5-9B|32768"
    "ternary-bonsai-2-4b|gpu|ternary|$TERNARY_QUANT|99|$GGUF_DIR/Ternary-Bonsai-2-4B-Q2_0.gguf|Qwen/Qwen3.5-4B|32768"
    "ternary-bonsai-2-2b|gpu|ternary|$TERNARY_QUANT|99|$GGUF_DIR/Ternary-Bonsai-2-2B-Q2_0.gguf|Qwen/Qwen3.5-2B|32768"

    # ── moe — hybrid (partial -ngl) — all Q4_K_M ──────────────────────────────
    # Hybrid ngl: 99 → HYBRID_NGL_UNIFIED (8 = gpt-oss-20b smoke @ 32k on this laptop).
    "lfm2.5-8b-a1b|hybrid|moe|$GGUF_QUANT_DEFAULT|99|$GGUF_DIR/LFM2.5-8B-A1B-Q4_K_M.gguf|LiquidAI/LFM2.5-8B-A1B|32768"
    "mellum2.1-12b-a2.5b|hybrid|moe|$GGUF_QUANT_DEFAULT|99|$GGUF_DIR/Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf|JetBrains/Mellum2.1-12B-A2.5B-Thinking|32768"
    "gemma-4-12b-it|hybrid|non-reasoning|$GGUF_QUANT_DEFAULT|99|$GGUF_DIR/gemma-4-12b-it-Q4_K_M.gguf|google/gemma-4-12b-it|32768"
    "ministral-3-14b-instruct-2512|hybrid|non-reasoning|$GGUF_QUANT_DEFAULT|99|$GGUF_DIR/Ministral-3-14B-Instruct-2512-Q4_K_M.gguf|mistralai/Ministral-3-14B-Instruct-2512|32768"
    "ling-mini-2.0|hybrid|moe|$GGUF_QUANT_DEFAULT|99|$GGUF_DIR/Ling-mini-2.0-Q4_K_M.gguf|inclusionAI/Ling-mini-2.0|32768"
    "gpt-oss-20b|hybrid|moe|$GGUF_QUANT_DEFAULT|99|$GGUF_DIR/gpt-oss-20b-Q4_K_M.gguf|openai/gpt-oss-20b|32768"
)

# Unified hybrid GPU layers — N=8 from gpt-oss-20b dual-backend smoke @ num_ctx 32768.
HYBRID_NGL_UNIFIED=8

# ── GGUF download sources: local_filename -> "hf_repo hf_filename" ────────────
declare -A GGUF_SOURCES=(
    ["LFM3-1.7B-Q4_K_M.gguf"]="LiquidAI/LFM3-1.7B-GGUF LFM3-1.7B-Q4_K_M.gguf"
    ["Ling-3.0-tiny-Q4_K_M.gguf"]="inclusionAI/Ling-3.0-tiny-GGUF Ling-3.0-tiny-Q4_K_M.gguf"
    ["LFM2.5-2.6B-Q4_K_M.gguf"]="ss-lab/LFM2.5-2.6B-GGUF LFM2.5-2.6B-Q4_K_M.gguf"
    ["granite-4.1-3b-Q4_K_M.gguf"]="ibm-granite/granite-4.1-3b-GGUF granite-4.1-3b-Q4_K_M.gguf"
    ["gemma-4-E2B-it-Q4_K_M.gguf"]="unsloth/gemma-4-E2B-it-GGUF gemma-4-E2B-it-Q4_K_M.gguf"
    ["Qwen3.5-4B-Q4_K_M.gguf"]="lmstudio-community/Qwen3.5-4B-GGUF Qwen3.5-4B-Q4_K_M.gguf"
    ["Qwen3.5-2B-Q4_K_M.gguf"]="unsloth/Qwen3.5-2B-GGUF Qwen3.5-2B-Q4_K_M.gguf"
    ["SmallThinker-4BA0.6B-Instruct-Q4_K_M.gguf"]="gabriellarson/SmallThinker-4BA0.6B-Instruct-GGUF SmallThinker-4BA0.6B-Instruct-Q4_K_M.gguf"
    ["Trinity-Nano-Preview-Q4_K_M.gguf"]="arcee-ai/Trinity-Nano-Preview-GGUF Trinity-Nano-Preview-Q4_K_M.gguf"
    ["granite-4.0-h-tiny-Q4_K_M.gguf"]="unsloth/granite-4.0-h-tiny-GGUF granite-4.0-h-tiny-Q4_K_M.gguf"
    ["LFM2.5-8B-A1B-Q4_K_M.gguf"]="LiquidAI/LFM2.5-8B-A1B-GGUF LFM2.5-8B-A1B-Q4_K_M.gguf"
    ["Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf"]="JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf"
    ["gemma-4-12b-it-Q4_K_M.gguf"]="unsloth/gemma-4-12b-it-GGUF gemma-4-12b-it-Q4_K_M.gguf"
    ["Ministral-3-14B-Instruct-2512-Q4_K_M.gguf"]="lmstudio-community/Ministral-3-14B-Instruct-2512-GGUF Ministral-3-14B-Instruct-2512-Q4_K_M.gguf"
    ["Ling-mini-2.0-Q4_K_M.gguf"]="inclusionAI/Ling-mini-2.0-GGUF Ling-mini-2.0-Q4_K_M.gguf"
    ["gpt-oss-20b-Q4_K_M.gguf"]="unsloth/gpt-oss-20b-GGUF gpt-oss-20b-Q4_K_M.gguf"
    ["Ternary-Bonsai-2-9B-Q2_0.gguf"]="prism-ml/Ternary-Bonsai-2-9B-gguf Ternary-Bonsai-2-9B-Q2_0.gguf"
    ["Ternary-Bonsai-2-4B-Q2_0.gguf"]="prism-ml/Ternary-Bonsai-2-4B-gguf Ternary-Bonsai-2-4B-Q2_0.gguf"
    ["Ternary-Bonsai-2-2B-Q2_0.gguf"]="prism-ml/Ternary-Bonsai-2-2B-gguf Ternary-Bonsai-2-2B-Q2_0.gguf"
)

# ── EXL3 packs for ExLlamaV3 / TabbyAPI (model_name -> HF repo id) ────────────
# Fair comparison: every entry is EXL3 ~4 bpw (matches GGUF Q4_K_M intent).
# Models with no public 4bpw EXL3 (Granite, Gemma-4 E2B, SmallThinker, Ternary,
# Mellum Padra-native K4 — not Tabby-compatible) are skipped for exllamav3.
declare -A EXL3_SOURCES=(
    ["lfm3-1.7b"]="0xzknw/LFM3-1.7B-EXL3-4bpw"
    ["qwen3.5-4b"]="UnstableLlama/Qwen3.5-4B-exl3-4.00bpw"
    ["qwen3.5-2b"]="UnstableLlama/Qwen3.5-2B-exl3-4.00bpw"
    ["trinity-nano"]="alpindale/Trinity-Nano-Preview-exl3-4.0bpw"
    # lfm2.5-2.6b: 0xzknw pack needs local P1 (U16 trellis) — not leaderboard-eligible.
    # Ling EXL3 skipped — P2 load only; forward fails reconstruct bounds on stock wheel.
    ["lfm2.5-8b-a1b"]="blockblockblock/LFM2.5-8B-A1B-exl3-4.0bpw"
)
# Leaderboard / HF ExLlama ingest must match EXL3_SOURCES only (48 cells = 5 models × 12 combos).
# ── Argument parsing ──────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --backend)    BACKEND_FILTER="$2"; shift 2 ;;
        --suite)      SUITE_FILTER="$2";   shift 2 ;;
        --reqs)       REQS="$2";           shift 2 ;;
        --only)       ONLY_MODEL="$2";     shift 2 ;;
        --ngl)        NGL_OVERRIDE="$2";   shift 2 ;;
        --skip-smoke) SKIP_SMOKE=1;        shift ;;
        --skip-build) SKIP_BUILD=1;        shift ;;
        --dry-run)    DRY_RUN=1;           shift ;;
        --preflight-only) PREFLIGHT_ONLY=1; shift ;;
        --hybrid-ngl-probe) HYBRID_NGL_PROBE=1; SUITE_FILTER=hybrid; shift ;;
        --smoke-only)     SMOKE_ONLY=1;          shift ;;
        --resume)     RESUME_DIR="$2";     shift 2 ;;
        --no-power)   NO_POWER=1;          shift ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

if [[ "$SUITE_FILTER" != "all" && "$SUITE_FILTER" != "gpu" && "$SUITE_FILTER" != "hybrid" ]]; then
    echo "ERROR: --suite must be 'all', 'gpu', or 'hybrid' (got: $SUITE_FILTER)"
    exit 1
fi
if [[ "$BACKEND_FILTER" != "all" && "$BACKEND_FILTER" != "llamacpp" \
   && "$BACKEND_FILTER" != "ollama" && "$BACKEND_FILTER" != "exllamav3" ]]; then
    echo "ERROR: --backend must be 'all', 'llamacpp', 'ollama', or 'exllamav3' (got: $BACKEND_FILTER)"
    exit 1
fi

# shellcheck disable=SC1091
source "$SCRIPT_DIR/engines/llamacpp.sh"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/engines/ollama.sh"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/engines/exllamav3.sh"

# ── Sweep setup ───────────────────────────────────────────────────────────────
SWEEP_DATE=$(date +%Y%m%d-%H%M)
if [ -n "$RESUME_DIR" ]; then
    BASE_ARTIFACT="$RESUME_DIR"
else
    BASE_ARTIFACT="$SCRIPT_DIR/artifacts/rtx4050-${SUITE_FILTER}-${SWEEP_DATE}"
fi
TIMING_LOG="$BASE_ARTIFACT/model_timing.log"
# ── Unpack model table ────────────────────────────────────────────────────────
MODEL_NAMES=()
MODEL_SUITES=()
MODEL_FAMILIES=()
MODEL_QUANTS=()
MODEL_NGLS=()
MODEL_PATHS=()
MODEL_TOKENIZERS=()
MODEL_CTX_SIZES=()
for entry in "${MODELS[@]}"; do
    IFS='|' read -r _n _s _f _q _ngl _p _t _c <<< "$entry"
    MODEL_NAMES+=("$_n")
    MODEL_SUITES+=("$_s")
    MODEL_FAMILIES+=("$_f")
    MODEL_QUANTS+=("$_q")
    if [ -n "$NGL_OVERRIDE" ]; then
        _use_ngl="$NGL_OVERRIDE"
    elif [ "$_s" = hybrid ]; then
        if [ "$_ngl" = "99" ]; then _use_ngl="$HYBRID_NGL_UNIFIED"; else _use_ngl="$_ngl"; fi
    else
        _use_ngl="$_ngl"
    fi
    MODEL_NGLS+=("$_use_ngl")
    MODEL_PATHS+=("$_p")
    MODEL_TOKENIZERS+=("$_t")
    MODEL_CTX_SIZES+=("${_c:-$CONTEXT_SIZE}")
done

# --suite hybrid = partial -ngl (large MoE + large dense); never ternary.
model_in_suite_filter() {
    local idx="$1"
    if [ "$SUITE_FILTER" = "all" ]; then
        return 0
    fi
    [ "${MODEL_SUITES[$idx]}" = "$SUITE_FILTER" ] || return 1
    if [ "$SUITE_FILTER" = "hybrid" ] && [ "${MODEL_FAMILIES[$idx]}" = "ternary" ]; then
        return 1
    fi
    return 0
}

BACKENDS_TO_RUN=()
# shellcheck disable=SC2207
BACKENDS_TO_RUN=($(resolve_backends))
# Hybrid = partial -ngl on GGUF only; no ExLlama (no layer split).
if [ "$SUITE_FILTER" = "hybrid" ]; then
    BACKENDS_TO_RUN=($(printf '%s\n' "${BACKENDS_TO_RUN[@]}" | grep -v '^exllamav3$' || true))
    if [ ${#BACKENDS_TO_RUN[@]} -eq 0 ]; then
        echo "ERROR: hybrid suite has no GGUF backends (use llamacpp and/or ollama)"
        exit 1
    fi
fi

# ── Plan summary ──────────────────────────────────────────────────────────────
banner "RTX 4050 Laptop Single-Node Benchmark"
echo "  Backends  : ${BACKENDS_TO_RUN[*]}"
echo "  Suite     : $SUITE_FILTER"
echo "  Quant     : GGUF dense/moe=$GGUF_QUANT_DEFAULT  ternary=$TERNARY_QUANT  exllamav3=$EXL3_QUANT"
echo "  Requests  : $REQS per run"
echo "  Prompts   : ${PROMPT_LENGTHS[*]}"
echo "  Gen lens  : ${GEN_LENGTHS[*]}"
echo "  Artifacts : $BASE_ARTIFACT"
[ -n "$ONLY_MODEL" ]   && echo "  Filter    : $ONLY_MODEL"
[ -n "$NGL_OVERRIDE" ] && echo "  NGL       : $NGL_OVERRIDE (override)"
[ "$DRY_RUN"  = 1 ]    && echo "  Mode      : DRY RUN"
[ "$PREFLIGHT_ONLY" = 1 ] && echo "  Mode      : PREFLIGHT ONLY"
[ "$HYBRID_NGL_PROBE" = 1 ] && echo "  Mode      : HYBRID NGL PROBE"
[ "$SMOKE_ONLY" = 1 ]     && echo "  Mode      : SMOKE ONLY (no aiperf)"
[ "$NO_POWER" = 1 ]    && echo "  Power     : DISABLED"
[ -n "$RESUME_DIR" ]   && echo "  Mode      : RESUME ($RESUME_DIR)"

# ── Pre-flight: hardware, venv (aiperf/hf), and backends ──────────────────────
NEED_LLAMACPP=0
NEED_OLLAMA=0
NEED_EXL3=0
for b in "${BACKENDS_TO_RUN[@]}"; do
    case "$b" in
        llamacpp)  NEED_LLAMACPP=1 ;;
        ollama)    NEED_OLLAMA=1 ;;
        exllamav3) NEED_EXL3=1 ;;
    esac
done

if [ "$DRY_RUN" != 1 ]; then
    banner "Pre-flight: hardware & toolchain checks"
    if command -v nvidia-smi &>/dev/null; then
        nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader | while IFS= read -r line; do
            log "  GPU: $line"
        done
    else
        echo "ERROR: nvidia-smi not found — NVIDIA driver/CUDA required."
        exit 1
    fi
    free -h | awk '/^Mem:/ { printf "  [preflight] System RAM: total=%s  available=%s\n", $2, $7 }'

    if [ -z "$AIPERF_BIN" ] || [ -z "$HF_CLI" ]; then
        TARGET_VENV="${VENV_DIR:-$HOME/Data/smolbenchmark/venv}"
        if [ ! -d "$TARGET_VENV/bin" ]; then
            log "Creating venv at $TARGET_VENV..."
            if command -v uv &>/dev/null; then
                uv venv "$TARGET_VENV" --python 3.12 || uv venv "$TARGET_VENV"
            else
                python3 -m venv "$TARGET_VENV"
            fi
        fi
        # shellcheck disable=SC1091
        source "$TARGET_VENV/bin/activate"
        log "Installing aiperf + huggingface_hub into $TARGET_VENV..."
        if command -v uv &>/dev/null; then
            uv pip install "aiperf @ git+https://github.com/ai-dynamo/aiperf.git" huggingface_hub
        else
            pip install --upgrade pip
            pip install "aiperf @ git+https://github.com/ai-dynamo/aiperf.git" huggingface_hub
        fi
        HF_CLI="$(command -v hf || true)"
        AIPERF_BIN="$(command -v aiperf || true)"
    fi
    [ -n "$AIPERF_BIN" ] || { echo "ERROR: aiperf not found after install"; exit 1; }
    [ -n "$HF_CLI" ]     || { echo "ERROR: hf CLI not found after install"; exit 1; }
    log "  aiperf: $AIPERF_BIN"
    log "  hf:     $HF_CLI"

    if [ "$NEED_LLAMACPP" = 1 ]; then
        build_llamacpp || exit 1
    fi

    if [ "$NEED_OLLAMA" = 1 ]; then
        ensure_ollama_installed || exit 1
        _ov=$(ollama --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1 || true)
        if [ "$_ov" != "$REQUIRED_OLLAMA_VERSION" ]; then
            echo "ERROR: Ollama ${_ov:-not found} != required v${REQUIRED_OLLAMA_VERSION} after install"
            exit 1
        fi
        log "  ollama: v${_ov} (matched to llama.cpp ${LLAMACPP_REF})"
        ensure_ollama_running || exit 1
    elif command -v ollama &>/dev/null; then
        _ov=$(ollama --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1 || true)
        if [ -n "$_ov" ] && [ "$_ov" != "$REQUIRED_OLLAMA_VERSION" ]; then
            log "  WARN: ollama v${_ov} on PATH != pin v${REQUIRED_OLLAMA_VERSION} (ignored; not in this run)"
        else
            log "  ollama: v${_ov:-present} (not in this run)"
        fi
    fi

    if [ "$NEED_EXL3" = 1 ]; then
        if ! ensure_tabbyapi; then
            if [ "$BACKEND_FILTER" = "exllamav3" ]; then
                echo "ERROR: exllamav3 prebuilt ext not importable in ${TABBY_VENV:-$TABBYAPI_DIR/venv}"
                echo "       Official fix: cd $TABBYAPI_DIR && ./start.sh   # or: pip install -U '.[cu12]'"
                echo "       Do not pip install PyPI exllamav3 (triggers multi-hour JIT)."
                echo "       Log: /tmp/exllama_import.log"
                exit 1
            fi
            log "WARN: dropping exllamav3 from this run (import failed); continuing with other backends"
            # shellcheck disable=SC2207
            BACKENDS_TO_RUN=($(printf '%s\n' "${BACKENDS_TO_RUN[@]}" | grep -v '^exllamav3$' || true))
            NEED_EXL3=0
            if [ ${#BACKENDS_TO_RUN[@]} -eq 0 ]; then
                echo "ERROR: no backends left to run after dropping exllamav3"
                exit 1
            fi
        fi
    fi
fi
# ── Pre-flight: download missing GGUFs (llamacpp / ollama) ────────────────────
if [ "$NEED_LLAMACPP" = 1 ] || [ "$NEED_OLLAMA" = 1 ]; then
    banner "Pre-flight: checking / downloading missing GGUFs"
    mkdir -p "$GGUF_DIR"
    for i in "${!MODEL_NAMES[@]}"; do
        model_in_suite_filter "$i" || continue
        [[ -n "$ONLY_MODEL" && "${MODEL_NAMES[$i],,}" != *"${ONLY_MODEL,,}"* ]] && continue
        local_name=$(basename "${MODEL_PATHS[$i]}")
        if [ -f "$GGUF_DIR/$local_name" ]; then
            log "  [OK]   $local_name"
            continue
        fi
        if [ -z "${GGUF_SOURCES[$local_name]:-}" ]; then
            log "  [SKIP] $local_name not on disk and no GGUF_SOURCES entry — place file at $GGUF_DIR/$local_name"
            continue
        fi
        if [ "$DRY_RUN" = 1 ]; then
            log "  [DRY]  would download $local_name"
            continue
        fi
        [ -n "$HF_CLI" ] || { echo "ERROR: hf CLI not found (pip install huggingface_hub)"; exit 1; }
        read -r hf_repo hf_file <<< "${GGUF_SOURCES[$local_name]}"
        log "  [DL]   $local_name  <-  $hf_repo / $hf_file"
        if "$HF_CLI" download "$hf_repo" "$hf_file" --local-dir "$GGUF_DIR"; then
            tmp_path="$GGUF_DIR/$hf_file"
            [ "$tmp_path" != "$GGUF_DIR/$local_name" ] && [ -f "$tmp_path" ] && mv "$tmp_path" "$GGUF_DIR/$local_name"
            [ -f "$GGUF_DIR/$local_name" ] && log "  [DONE] $local_name" || log "  [FAIL] $local_name missing after download"
        else
            log "  [FAIL] Could not download $local_name"
        fi
    done
fi

# ── Pre-flight: download EXL3 packs (exllamav3) ───────────────────────────────
if [ "$NEED_EXL3" = 1 ]; then
    banner "Pre-flight: checking / downloading EXL3 packs"
    mkdir -p "$EXL3_DIR"
    for i in "${!MODEL_NAMES[@]}"; do
        model_in_suite_filter "$i" || continue
        [[ -n "$ONLY_MODEL" && "${MODEL_NAMES[$i],,}" != *"${ONLY_MODEL,,}"* ]] && continue
        name="${MODEL_NAMES[$i]}"
        dest=$(exl3_model_dir "$name")
        if exl3_ready "$name"; then
            log "  [OK]   $name  ($dest)"
            continue
        fi
        if [ -z "${EXL3_SOURCES[$name]:-}" ]; then
            log "  [SKIP] $name — no public EXL3 pack mapped (place under $dest or add EXL3_SOURCES)"
            continue
        fi
        if [ "$DRY_RUN" = 1 ]; then
            log "  [DRY]  would download ${EXL3_SOURCES[$name]} -> $dest"
            continue
        fi
        [ -n "$HF_CLI" ] || { echo "ERROR: hf CLI not found"; exit 1; }
        log "  [DL]   $name  <-  ${EXL3_SOURCES[$name]}"
        mkdir -p "$dest"
        if "$HF_CLI" download "${EXL3_SOURCES[$name]}" --local-dir "$dest"; then
            if exl3_ready "$name"; then
                log "  [DONE] $name"
            else
                log "  [FAIL] $name downloaded but no safetensors/config found in $dest"
            fi
        else
            log "  [FAIL] Could not download EXL3 for $name"
        fi
    done
fi

if [ "$HYBRID_NGL_PROBE" = 1 ] && [ "$DRY_RUN" != 1 ]; then
    PROBE_LOG="/tmp/hybrid_ngl_probe.log"
    banner "Hybrid unified -ngl probe (llama.cpp + Ollama engines)"
    # N probe is load smoke only; skip long idle cool-down (downloads already finished).
    log "Starting hybrid_ngl_probe.sh (no pre-probe GPU cool-down)..."
    log "Running hybrid_ngl_probe.sh → $PROBE_LOG"
    bash "$SCRIPT_DIR/hybrid_ngl_probe.sh" 2>&1 | tee "$PROBE_LOG"
    N=$(grep -E '^UNIFIED_HYBRID_NGL=' "$PROBE_LOG" | tail -1 | cut -d= -f2)
    if [ -z "$N" ] || [ "$N" -le 0 ] 2>/dev/null; then
        echo "ERROR: hybrid -ngl probe did not yield UNIFIED_HYBRID_NGL"
        exit 1
    fi
    log "Patching HYBRID_NGL_UNIFIED=$N in benchmark.sh"
    sed -i "s/^HYBRID_NGL_UNIFIED=.*/HYBRID_NGL_UNIFIED=$N/" "$SCRIPT_DIR/benchmark.sh"
    grep '^HYBRID_NGL_UNIFIED=' "$SCRIPT_DIR/benchmark.sh"
    log "Hybrid N probe complete — run: bash benchmark.sh --suite hybrid --skip-build"
    exit 0
fi

if [ "$PREFLIGHT_ONLY" = 1 ]; then
    banner "Preflight complete (no aiperf sweep)"
    exit 0
fi

if [ "$DRY_RUN" != 1 ]; then
    for b in "${BACKENDS_TO_RUN[@]}"; do
        mkdir -p "$BASE_ARTIFACT/$b/non-reasoning" \
                 "$BASE_ARTIFACT/$b/moe" \
                 "$BASE_ARTIFACT/$b/ternary"
    done
    {
        echo "backends=${BACKENDS_TO_RUN[*]}"
        echo "llamacpp_ref=${LLAMACPP_REF}"
        echo "ollama_required=${REQUIRED_OLLAMA_VERSION}"
        if [ -d "$LLAMACPP_SRC_DIR/.git" ]; then
            echo "llamacpp_commit=$(cd "$LLAMACPP_SRC_DIR" && git rev-parse HEAD 2>/dev/null || echo unknown)"
            echo "llamacpp_describe=$(cd "$LLAMACPP_SRC_DIR" && git describe --tags --always 2>/dev/null || echo unknown)"
        fi
        if command -v ollama &>/dev/null; then
            echo "ollama_version=$(ollama --version 2>/dev/null | tr '\n' ' ')"
        else
            echo "ollama_version=not_installed"
        fi
        echo "tabbyapi_dir=${TABBYAPI_DIR}"
        echo "exl3_dir=${EXL3_DIR}"
        echo "cuda_arch=${CUDA_ARCH}"
        echo "recorded_at=$(date -Iseconds)"
    } > "$BASE_ARTIFACT/versions.txt"
fi

SKIPPED_MODELS=()
BENCH_MODELS=()
TOTAL_PER_MODEL=$(( ${#PROMPT_LENGTHS[@]} * ${#GEN_LENGTHS[@]} ))

# ── Sweep (backends × models) ─────────────────────────────────────────────────
FIRST_BACKEND=1
for BACKEND in "${BACKENDS_TO_RUN[@]}"; do
    if [ "$FIRST_BACKEND" = 0 ] && [ "$DRY_RUN" != 1 ]; then
        kill_all_servers
        if [ "$SUITE_FILTER" = "hybrid" ] && [ "$SMOKE_ONLY" != 1 ]; then
            log "Hybrid backend cooldown ${COOLDOWN_BACKEND_HYBRID}s (15 min)..."
            sleep "$COOLDOWN_BACKEND_HYBRID"
        elif [ "$SUITE_FILTER" = "hybrid" ] && [ "$SMOKE_ONLY" = 1 ]; then
            log "Smoke-only: short backend cooldown ${COOLDOWN_BACKEND}s..."
            sleep "$COOLDOWN_BACKEND"
        else
            log "Backend cooldown ${COOLDOWN_BACKEND}s..."
            sleep "$COOLDOWN_BACKEND"
        fi
    fi
    FIRST_BACKEND=0

    banner "Backend: $(backend_label "$BACKEND")"
    PORT=$(backend_port "$BACKEND")

    for i in "${!MODEL_NAMES[@]}"; do
        MODEL_NAME="${MODEL_NAMES[$i]}"
        MODEL_SUITE="${MODEL_SUITES[$i]}"
        MODEL_FAMILY="${MODEL_FAMILIES[$i]}"
        MODEL_QUANT="${MODEL_QUANTS[$i]}"
        MODEL_NGL="${MODEL_NGLS[$i]}"
        MODEL_PATH="${MODEL_PATHS[$i]}"
        MODEL_TOKENIZER="${MODEL_TOKENIZERS[$i]}"
        MODEL_CTX_SIZE="${MODEL_CTX_SIZES[$i]}"

        model_in_suite_filter "$i" || continue
        [[ -n "$ONLY_MODEL" && "${MODEL_NAME,,}" != *"${ONLY_MODEL,,}"* ]] && continue
        if [ "$BACKEND" = "exllamav3" ] && [ "$MODEL_SUITE" = hybrid ]; then
            continue
        fi

        # ExLlama always reports EXL3-4bpw (fair match to GGUF Q4_K_M)
        if [ "$BACKEND" = "exllamav3" ]; then
            MODEL_QUANT="$EXL3_QUANT"
        fi

        FAMILY_DIR="$BASE_ARTIFACT/$BACKEND/$MODEL_FAMILY"
        MODEL_DIR="$FAMILY_DIR/$MODEL_NAME"
        MODEL_TAG="$MODEL_NAME"
        BACKEND_LABEL=$(backend_label "$BACKEND")

        if [ "$DRY_RUN" = 1 ]; then
            case "$BACKEND" in
                exllamav3)
                    if [ -z "${EXL3_SOURCES[$MODEL_NAME]:-}" ] && ! exl3_ready "$MODEL_NAME"; then
                        banner "[DRY] SKIP $BACKEND/$MODEL_NAME — no EXL3 mapping"
                        continue
                    fi
                    echo "    EXL3 → $(exl3_model_dir "$MODEL_NAME")  (${EXL3_SOURCES[$MODEL_NAME]:-local})"
                    ;;
                *)
                    echo "    GGUF → $MODEL_PATH"
                    ;;
            esac
            banner "[DRY] $BACKEND/$MODEL_NAME  ($MODEL_SUITE | $MODEL_FAMILY | $MODEL_QUANT | -ngl $MODEL_NGL)"
            echo "    artifacts → $MODEL_DIR/gen*/ctx*"
            for GEN in "${GEN_LENGTHS[@]}"; do
                for CTX in "${PROMPT_LENGTHS[@]}"; do
                    echo "    prompt=$CTX  gen=$GEN  ctx=$MODEL_CTX_SIZE"
                done
            done
            continue
        fi

        # ── Per-backend model readiness ───────────────────────────────────────
        case "$BACKEND" in
            llamacpp)
                if [ ! -f "$MODEL_PATH" ]; then
                    log "[SKIP] $BACKEND/$MODEL_NAME — missing $MODEL_PATH"
                    SKIPPED_MODELS+=("$BACKEND:$MODEL_NAME (missing GGUF)")
                    continue
                fi
                ;;
            ollama)
                if [ ! -f "$MODEL_PATH" ]; then
                    log "[SKIP] $BACKEND/$MODEL_NAME — missing $MODEL_PATH"
                    SKIPPED_MODELS+=("$BACKEND:$MODEL_NAME (missing GGUF)")
                    continue
                fi
                ensure_ollama_running || {
                    SKIPPED_MODELS+=("$BACKEND:$MODEL_NAME (ollama down)")
                    continue
                }
                if ! MODEL_TAG=$(import_ollama_model "$MODEL_NAME" "$MODEL_PATH" "$MODEL_CTX_SIZE" "$MODEL_NGL"); then
                    SKIPPED_MODELS+=("$BACKEND:$MODEL_NAME (ollama create failed)")
                    continue
                fi
                ;;
            exllamav3)
                if ! exl3_ready "$MODEL_NAME"; then
                    log "[SKIP] $BACKEND/$MODEL_NAME — no EXL3 at $(exl3_model_dir "$MODEL_NAME")"
                    SKIPPED_MODELS+=("$BACKEND:$MODEL_NAME (missing EXL3)")
                    continue
                fi
                # ExLlama is GPU-resident; hybrid offload ngl does not apply the same way.
                # Still run hybrid-suite models if an EXL3 pack exists (may OOM — logged/skipped).
                MODEL_TAG="$MODEL_NAME"
                ;;
        esac

        banner "Model: $BACKEND/$MODEL_NAME  ($MODEL_SUITE | $MODEL_FAMILY | $MODEL_QUANT | -ngl $MODEL_NGL)"
        mkdir -p "$MODEL_DIR"
        SERVER_LOG="$MODEL_DIR/${MODEL_NAME}_server.log"

        case "$BACKEND" in
            llamacpp)
                kill_llamacpp
                launch_llamacpp "$MODEL_PATH" "$MODEL_CTX_SIZE" "$MODEL_NGL" "$SERVER_LOG" "$MODEL_NAME"
                if ! ensure_llamacpp_alive "$MODEL_PATH" "$MODEL_CTX_SIZE" "$MODEL_NGL" "$SERVER_LOG" "$MODEL_NAME"; then
                    SKIPPED_MODELS+=("$BACKEND:$MODEL_NAME (server failed startup)")
                    kill_llamacpp
                    continue
                fi
                ;;
            ollama)
                # Warm into VRAM
                log "Warming Ollama model $MODEL_TAG..."
                curl -s "http://localhost:$OLLAMA_PORT/api/generate" \
                    -d "{\"model\":\"$MODEL_TAG\",\"prompt\":\"hi\",\"stream\":false,\"options\":{\"num_predict\":1,\"num_ctx\":$MODEL_CTX_SIZE}}" \
                    --max-time 180 -o /dev/null 2>/dev/null || true
                ;;
            exllamav3)
                kill_tabby
                if ! ensure_tabby_alive "$MODEL_NAME" "$MODEL_CTX_SIZE" "$SERVER_LOG"; then
                    SKIPPED_MODELS+=("$BACKEND:$MODEL_NAME (TabbyAPI failed startup)")
                    kill_tabby
                    continue
                fi
                # Prefer the id Tabby reports
                _tid=$(curl -s "http://localhost:$TABBY_PORT/v1/models" --max-time 5 2>/dev/null \
                    | python3 -c "import sys,json; d=json.load(sys.stdin); print(d['data'][0]['id'] if d.get('data') else '')" 2>/dev/null || true)
                [ -n "$_tid" ] && MODEL_TAG="$_tid"
                ;;
        esac

        if [ "$SKIP_SMOKE" != 1 ]; then
            if ! smoke_test "$PORT" "$MODEL_TAG"; then
                SKIPPED_MODELS+=("$BACKEND:$MODEL_NAME (smoke test failed)")
                case "$BACKEND" in
                    llamacpp)  kill_llamacpp ;;
                    ollama)    unload_ollama_model "$MODEL_TAG" ;;
                    exllamav3) kill_tabby ;;
                esac
                continue
            fi
        fi

        if [ "$SMOKE_ONLY" = 1 ]; then
            log "  Smoke OK — skipping aiperf for $BACKEND/$MODEL_NAME"
            case "$BACKEND" in
                llamacpp)  kill_llamacpp ;;
                ollama)    unload_ollama_model "$MODEL_TAG" ;;
                exllamav3) kill_tabby ;;
            esac
            BENCH_MODELS+=("$BACKEND:$MODEL_NAME")
            sleep "$COOLDOWN_MODEL"
            continue
        fi

        BENCH_MODELS+=("$BACKEND:$MODEL_NAME")
        RUN_NUM=0
        for GEN in "${GEN_LENGTHS[@]}"; do
            for CTX in "${PROMPT_LENGTHS[@]}"; do
                RUN_NUM=$((RUN_NUM + 1))
                ARTIFACT_DIR="$MODEL_DIR/gen${GEN}/ctx${CTX}"
                mkdir -p "$ARTIFACT_DIR"
                if [ -f "$ARTIFACT_DIR/profile_export_aiperf.json" ]; then
                    log "  [$RUN_NUM/$TOTAL_PER_MODEL] prompt=$CTX gen=$GEN  [RESUME SKIP]"
                    continue
                fi
                [ "$CTX" -ge "$MODEL_CTX_SIZE" ] && { log "  [$RUN_NUM/$TOTAL_PER_MODEL] prompt=$CTX >= ctx $MODEL_CTX_SIZE [SKIP]"; continue; }
                log "  [$RUN_NUM/$TOTAL_PER_MODEL] prompt=$CTX  gen=$GEN  reqs=$REQS"

                case "$BACKEND" in
                    llamacpp)
                        if ! ensure_llamacpp_alive "$MODEL_PATH" "$MODEL_CTX_SIZE" "$MODEL_NGL" "$SERVER_LOG" "$MODEL_NAME"; then
                            SKIPPED_MODELS+=("$BACKEND:$MODEL_NAME (server died at gen=$GEN ctx=$CTX)")
                            stop_combo_power
                            break 2
                        fi
                        ;;
                    exllamav3)
                        if ! ensure_tabby_alive "$MODEL_NAME" "$MODEL_CTX_SIZE" "$SERVER_LOG"; then
                            SKIPPED_MODELS+=("$BACKEND:$MODEL_NAME (Tabby died at gen=$GEN ctx=$CTX)")
                            stop_combo_power
                            break 2
                        fi
                        ;;
                    ollama)
                        code=$(curl -s "http://localhost:$OLLAMA_PORT/api/tags" --max-time 3 \
                               -o /dev/null -w "%{http_code}" 2>/dev/null || true)
                        if [ "$code" != "200" ]; then
                            ensure_ollama_running || {
                                SKIPPED_MODELS+=("$BACKEND:$MODEL_NAME (ollama died at gen=$GEN ctx=$CTX)")
                                stop_combo_power
                                break 2
                            }
                        fi
                        ;;
                esac

                ngl_record="$MODEL_NGL"
                if [ "$BACKEND" = "exllamav3" ]; then
                    # ExLlama loads the full EXL3 pack on GPU; no -ngl / partial offload.
                    ngl_record=99
                fi
                printf '{"model":"%s","suite":"%s","family":"%s","quant":"%s","backend":"%s","ngl":%d,"gen":%d,"ctx":%d}\n' \
                    "$MODEL_NAME" "$MODEL_SUITE" "$MODEL_FAMILY" "$MODEL_QUANT" "$BACKEND_LABEL" \
                    "$ngl_record" "$GEN" "$CTX" > "$ARTIFACT_DIR/combo_info.json"

                RSS_PID=$(server_pid_for_rss "$BACKEND")
                start_combo_power "$ARTIFACT_DIR"
                start_combo_rss "$ARTIFACT_DIR" "$RSS_PID"
                # Identical aiperf contract for llamacpp / ollama / exllamav3 —
                # only --model / --url / --tokenizer differ per backend.
                # Ollama fairness vs llama.cpp:
                #  - --use-legacy-max-tokens: 0.40.x ignores max_completion_tokens
                #  - llama-server --ignore-eos wrapper + no Modelfile stop params
                #    (see engines/ollama.sh) so OSL hits GEN like llama.cpp
                AIPERF_EXTRA=()
                if [ "$BACKEND" = "ollama" ]; then
                    AIPERF_EXTRA+=(--use-legacy-max-tokens)
                    AIPERF_EXTRA+=(--extra-inputs '{"stop":[]}')
                fi
                TERM=dumb "$AIPERF_BIN" profile \
                    --model                         "$MODEL_TAG" \
                    --streaming \
                    --endpoint-type                 'chat' \
                    --url                           "http://localhost:$PORT" \
                    --tokenizer                     "$MODEL_TOKENIZER" \
                    --synthetic-input-tokens-mean   "$CTX" \
                    --synthetic-input-tokens-stddev 0 \
                    --output-tokens-mean            "$GEN" \
                    --request-count                 "$REQS" \
                    --concurrency                   "$CONCURRENCY" \
                    --slice-duration                "$SLICE_DURATION" \
                    --random-seed                   "$RANDOM_SEED" \
                    --request-timeout-seconds       "$REQUEST_TIMEOUT" \
                    --artifact-dir                  "$ARTIFACT_DIR" \
                    "${AIPERF_EXTRA[@]}" \
                    || log "  aiperf failed (ctx=$CTX gen=$GEN)"
                stop_combo_rss
                stop_combo_power
                [ "$RUN_NUM" -lt "$TOTAL_PER_MODEL" ] && { log "  Cooldown ${COOLDOWN_COMBO}s..."; sleep "$COOLDOWN_COMBO"; }
            done
        done

        case "$BACKEND" in
            llamacpp)  kill_llamacpp ;;
            ollama)    unload_ollama_model "$MODEL_TAG" ;;
            exllamav3) kill_tabby ;;
        esac
        log "Cooling ${COOLDOWN_MODEL}s..."
        sleep "$COOLDOWN_MODEL"
    done
done

if [ "$DRY_RUN" = 1 ]; then
    banner "Dry run complete"
    exit 0
fi
if [ "$SMOKE_ONLY" = 1 ]; then
    banner "Smoke-only complete"
    echo "  Passed (${#BENCH_MODELS[@]}): ${BENCH_MODELS[*]}"
    if [ "${#SKIPPED_MODELS[@]}" -gt 0 ]; then
        echo "  Skipped (${#SKIPPED_MODELS[@]}):"
        for s in "${SKIPPED_MODELS[@]}"; do echo "    - $s"; done
    fi
    exit 0
fi
if [ "${#BENCH_MODELS[@]}" = 0 ]; then
    echo "  No models benchmarked."
    if [ "${#SKIPPED_MODELS[@]}" -gt 0 ]; then
        echo "  Skipped:"
        for s in "${SKIPPED_MODELS[@]}"; do echo "    - $s"; done
    fi
    exit 0
fi

# ── Generate report.md ────────────────────────────────────────────────────────
banner "Generating report.md"

python3 "$SCRIPT_DIR/generate_report.py" "$BASE_ARTIFACT"

if [ "${#SKIPPED_MODELS[@]}" -gt 0 ]; then
    echo ""
    echo "  Skipped:"
    for s in "${SKIPPED_MODELS[@]}"; do echo "    - $s"; done
fi

banner "Done! Report: $BASE_ARTIFACT/report.md"
