#!/usr/bin/env bash
# benchmark.sh — Single-node LLM & MoE benchmark for NVIDIA RTX 4050 Laptop (6 GB VRAM + 8 GB free RAM)
#
# Adapted from benchmark-mac-mini-m4/mixture-of-experts/benchmark-moe.sh for Linux / WSL2 CUDA (SM_89).
# Per model: ONE llama-server launch -> smoke -> aiperf sweep.
# Telemetry:
#   - nvidia-smi (50 ms): GPU power draw (W), GPU temp (C), SM clock (MHz), VRAM used (MB)
#   - ps -o rss= (50 ms): server process system RAM RSS (KB -> MB)
#
# Usage:
#   bash benchmark.sh                      # all models (pure 6GB VRAM + hybrid MoE)
#   bash benchmark.sh --suite vram         # only models fitting purely in 6 GB VRAM
#   bash benchmark.sh --suite hybrid       # only MoE models using 6 GB VRAM + system RAM offload
#   bash benchmark.sh --only qwen3.5       # filter by substring
#   bash benchmark.sh --reqs 20
#   bash benchmark.sh --skip-smoke
#   bash benchmark.sh --skip-build         # reuse existing $LLAMACPP_BIN without git pull/cmake
#   bash benchmark.sh --dry-run
#   bash benchmark.sh --resume DIR
#   bash benchmark.sh --no-power           # skip nvidia-smi polling

set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

# ── Ensure tmux is installed ──────────────────────────────────────────────────
if ! command -v tmux &>/dev/null; then
    echo "ERROR: tmux not found. Install it first (e.g. sudo apt install tmux)."
    exit 1
fi

# ── Resolve Python / hf / aiperf venv ─────────────────────────────────────────
VENV_DIR="${VENV_DIR:-}"
if [ -z "$VENV_DIR" ]; then
    for cand in "$HOME/venv" "$HOME/smolbenchmark/venv" "$HOME/Desktop/smolbenchmark/venv" "$HOME/aiperf-env"; do
        if [ -d "$cand/bin" ]; then
            VENV_DIR="$cand"
            break
        fi
    done
fi
if [ -n "$VENV_DIR" ] && [ -f "$VENV_DIR/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
fi

HF_CLI="${HF_CLI:-$(command -v hf || true)}"
AIPERF_BIN="${AIPERF_BIN:-$(command -v aiperf || true)}"

# ── Auto-relaunch inside tmux if not already there ────────────────────────────
if [ -z "${TMUX:-}" ]; then
    SESSION="rtx4050-bench"
    tmux kill-session -t "$SESSION" 2>/dev/null || true
    if [ $# -gt 0 ]; then
        tmux new-session -d -s "$SESSION" \
            "bash $(realpath "$0") $(printf '%q ' "$@"); echo 'Done — press Enter to exit'; read"
    else
        tmux new-session -d -s "$SESSION" \
            "bash $(realpath "$0"); echo 'Done — press Enter to exit'; read"
    fi
    echo "Launched in tmux session '$SESSION'"
    echo "Attach with:  tmux attach -t $SESSION"
    exit 0
fi

# ── Config ────────────────────────────────────────────────────────────────────
SUITE_FILTER="all"   # all | vram | hybrid
REQS=20
ONLY_MODEL=""
SKIP_SMOKE=0
SKIP_BUILD=0
DRY_RUN=0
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
SERVER_STARTUP_TIMEOUT=300

PROMPT_LENGTHS=(256 512 1024 2048 4096 30720)
GEN_LENGTHS=(256 512 1024)
CONTEXT_SIZE=32768   # max_prompt(30720) + max_gen(1024) + 1024 headroom

LLAMACPP_SRC_DIR="${LLAMACPP_SRC_DIR:-$HOME/llama.cpp}"
LLAMACPP_BIN="${LLAMACPP_BIN:-$LLAMACPP_SRC_DIR/build/bin/llama-server}"
LLAMACPP_PORT=8080

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GGUF_DIR="${GGUF_DIR:-$HOME/gguf-models}"
POWER_PIDFILE="/tmp/blog_bench_rtx4050_power.pid"
RSS_PIDFILE="/tmp/blog_bench_rtx4050_rss.pid"
SERVER_PIDFILE="/tmp/blog_bench_rtx4050_server.pid"
REPORT_PY="/tmp/blog_report_rtx4050.py"

# ── Model table: name|suite|quant|ngl|gguf_path|tokenizer|ctx_size ────────────
# suite:
#   vram   = fits purely in RTX 4050 6 GB VRAM (-ngl 99)
#   hybrid = MoE models using 6 GB VRAM + 8 GB free system RAM (partial -ngl offload)
declare -a MODELS=(
    # ── Pure 6 GB VRAM (2025–2026, newest first) ─────────────────────────────
    "lfm3-1.7b|vram|Q4_K_M|99|$GGUF_DIR/LFM3-1.7B-Q4_K_M.gguf|LiquidAI/LFM3-1.7B|32768"
    "ling-3.0-tiny-7.9b-a1.3b|vram|Q4_K_M|99|$GGUF_DIR/Ling-3.0-tiny-Q4_K_M.gguf|inclusionAI/Ling-3.0-tiny|32768"
    "lfm2.5-2.6b|vram|Q4_K_M|99|$GGUF_DIR/LFM2.5-2.6B-Q4_K_M.gguf|LiquidAI/LFM2.5-2.6B|32768"
    "granite4.1-3b|vram|Q4_K_M|99|$GGUF_DIR/granite-4.1-3b-Q4_K_M.gguf|ibm-granite/granite-4.1-3b|32768"
    "gemma4-e2b|vram|Q4_K_M|99|$GGUF_DIR/gemma-4-E2B-it-Q4_K_M.gguf|google/gemma-4-E2B-it|32768"
    "qwen3.5-4b|vram|Q4_K_M|99|$GGUF_DIR/Qwen3.5-4B-Q4_K_M.gguf|Qwen/Qwen3.5-4B|32768"
    "qwen3.5-2b|vram|Q4_K_M|99|$GGUF_DIR/Qwen3.5-2B-Q4_K_M.gguf|Qwen/Qwen3.5-2B|32768"
    "smallthinker-4b-a0.6b|vram|Q4_K_M|99|$GGUF_DIR/SmallThinker-4BA0.6B-Instruct-Q4_K_M.gguf|PowerInfer/SmallThinker-4BA0.6B-Instruct|32768"
    "trinity-nano|vram|Q4_K_M|99|$GGUF_DIR/Trinity-Nano-Preview-Q4_K_M.gguf|arcee-ai/Trinity-Nano-Preview|32768"
    "granite4-h-tiny|vram|Q4_K_M|99|$GGUF_DIR/granite-4.0-h-tiny-Q4_K_M.gguf|ibm-granite/granite-4.0-h-tiny|32768"

    # ── Ternary / 1.58-bit (2026, Q2_0 — upstream llama.cpp >= b11556) ──────
    "ternary-bonsai-2.5-27b|hybrid|Q2_0|32|$GGUF_DIR/Ternary-Bonsai-2.5-27B-Q2_0.gguf|Qwen/Qwen3.8-27B|32768"
    "ternary-bonsai-2-9b|vram|Q2_0|99|$GGUF_DIR/Ternary-Bonsai-2-9B-Q2_0.gguf|Qwen/Qwen3.5-9B|32768"
    "ternary-bonsai-2-4b|vram|Q2_0|99|$GGUF_DIR/Ternary-Bonsai-2-4B-Q2_0.gguf|Qwen/Qwen3.5-4B|32768"
    "ternary-bonsai-2-2b|vram|Q2_0|99|$GGUF_DIR/Ternary-Bonsai-2-2B-Q2_0.gguf|Qwen/Qwen3.5-2B|32768"

    # ── Hybrid 6 GB VRAM + 8 GB system RAM (MoE partial offload) ──────────────
    "lfm2.5-8b-a1b|hybrid|Q4_K_M|22|$GGUF_DIR/LFM2.5-8B-A1B-Q4_K_M.gguf|LiquidAI/LFM2.5-8B-A1B|32768"
    "mellum2.1-12b-a2.5b|hybrid|Q4_K_M|16|$GGUF_DIR/Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf|JetBrains/Mellum2.1-12B-A2.5B-Thinking|32768"
)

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
    ["Ternary-Bonsai-2.5-27B-Q2_0.gguf"]="prism-ml/Ternary-Bonsai-2.5-27B-GGUF Ternary-Bonsai-2.5-27B-Q2_0.gguf"
    ["Ternary-Bonsai-2-9B-Q2_0.gguf"]="prism-ml/Ternary-Bonsai-2-9B-gguf Ternary-Bonsai-2-9B-Q2_0.gguf"
    ["Ternary-Bonsai-2-4B-Q2_0.gguf"]="prism-ml/Ternary-Bonsai-2-4B-gguf Ternary-Bonsai-2-4B-Q2_0.gguf"
    ["Ternary-Bonsai-2-2B-Q2_0.gguf"]="prism-ml/Ternary-Bonsai-2-2B-gguf Ternary-Bonsai-2-2B-Q2_0.gguf"
)

# ── Argument parsing ──────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --suite)      SUITE_FILTER="$2"; shift 2 ;;
        --reqs)       REQS="$2";         shift 2 ;;
        --only)       ONLY_MODEL="$2";   shift 2 ;;
        --ngl)        NGL_OVERRIDE="$2"; shift 2 ;;
        --skip-smoke) SKIP_SMOKE=1;      shift ;;
        --skip-build) SKIP_BUILD=1;      shift ;;
        --dry-run)    DRY_RUN=1;         shift ;;
        --resume)     RESUME_DIR="$2";   shift 2 ;;
        --no-power)   NO_POWER=1;        shift ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

if [[ "$SUITE_FILTER" != "all" && "$SUITE_FILTER" != "vram" && "$SUITE_FILTER" != "hybrid" ]]; then
    echo "ERROR: --suite must be 'all', 'vram', or 'hybrid' (got: $SUITE_FILTER)"
    exit 1
fi

# ── Sweep setup ───────────────────────────────────────────────────────────────
SWEEP_DATE=$(date +%Y%m%d-%H%M)
if [ -n "$RESUME_DIR" ]; then
    BASE_ARTIFACT="$RESUME_DIR"
else
    BASE_ARTIFACT="$SCRIPT_DIR/artifacts/rtx4050-${SUITE_FILTER}-${SWEEP_DATE}"
fi
TIMING_LOG="$BASE_ARTIFACT/model_timing.log"

# ── Helpers ───────────────────────────────────────────────────────────────────
banner() { echo ""; echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"; echo "  $*"; echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"; }
log()    { echo "  [$(date +%H:%M:%S)] $*"; }

# ── Power + VRAM + Temp + Clock monitoring via nvidia-smi ─────────────────────
start_combo_power() {
    local artifact_dir="$1"
    [ "$NO_POWER" = 1 ] && return
    [ "$DRY_RUN" = 1 ] && return
    if ! command -v nvidia-smi &>/dev/null; then
        log "nvidia-smi not found — skipping GPU telemetry"
        return
    fi
    [ -f "$POWER_PIDFILE" ] && kill "$(cat "$POWER_PIDFILE")" 2>/dev/null || true
    rm -f "$POWER_PIDFILE"
    nvidia-smi --query-gpu=timestamp,power.draw,temperature.gpu,clocks.sm,memory.used \
        --format=csv,noheader,nounits -lms 50 \
        > "$artifact_dir/nvidia_smi.log" 2>/dev/null &
    echo $! > "$POWER_PIDFILE"
}

stop_combo_power() {
    [ "$NO_POWER" = 1 ] && return
    if [ -f "$POWER_PIDFILE" ]; then
        kill "$(cat "$POWER_PIDFILE")" 2>/dev/null || true
        rm -f "$POWER_PIDFILE"
    fi
}

# ── System RAM RSS sampling (KB) every 50 ms ──────────────────────────────────
start_combo_rss() {
    local artifact_dir="$1" target_pid="$2"
    [ "$DRY_RUN" = 1 ] && return
    [ -f "$RSS_PIDFILE" ] && kill "$(cat "$RSS_PIDFILE")" 2>/dev/null || true
    rm -f "$RSS_PIDFILE"
    (
        while kill -0 "$target_pid" 2>/dev/null; do
            ps -o rss= -p "$target_pid" 2>/dev/null || true
            sleep 0.05
        done
    ) > "$artifact_dir/rss.log" &
    echo $! > "$RSS_PIDFILE"
}

stop_combo_rss() {
    [ -f "$RSS_PIDFILE" ] && kill "$(cat "$RSS_PIDFILE")" 2>/dev/null || true
    rm -f "$RSS_PIDFILE"
}

kill_server() {
    if [ -f "$SERVER_PIDFILE" ]; then
        kill "$(cat "$SERVER_PIDFILE")" 2>/dev/null || true
        rm -f "$SERVER_PIDFILE"
    fi
    pkill -f "llama-server.*$LLAMACPP_PORT" 2>/dev/null || true
    sleep 3
}

launch_server() {
    local model_path="$1" ctx_size="$2" ngl="$3" srv_log="$4"
    "$LLAMACPP_BIN" -m "$model_path" --host 0.0.0.0 --port "$LLAMACPP_PORT" \
        -ngl "$ngl" --parallel 1 -c "$ctx_size" \
        -fa 1 --ignore-eos --no-cache-prompt --cache-ram 0 \
        >> "$srv_log" 2>&1 &
    echo $! > "$SERVER_PIDFILE"
}

ensure_server_alive() {
    local model_path="$1" ctx_size="$2" ngl="$3" srv_log="$4"
    local code
    code=$(curl -s "http://localhost:$LLAMACPP_PORT/v1/models" --max-time 3 \
           -o /dev/null -w "%{http_code}" 2>/dev/null || true)
    [ "$code" = "200" ] && return 0
    log "Server not responding (HTTP $code) — restarting..."
    kill_server
    launch_server "$model_path" "$ctx_size" "$ngl" "$srv_log"
    local deadline=$(($(date +%s) + SERVER_STARTUP_TIMEOUT))
    while [ "$(date +%s)" -lt "$deadline" ]; do
        local pid; pid=$(cat "$SERVER_PIDFILE" 2>/dev/null || echo "")
        if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
            log "Server crashed during startup — see $srv_log"
            return 1
        fi
        code=$(curl -s "http://localhost:$LLAMACPP_PORT/v1/models" --max-time 2 \
               -o /dev/null -w "%{http_code}" 2>/dev/null || true)
        if [ "$code" = "200" ]; then
            log "Server ready!"
            return 0
        fi
        sleep 2
    done
    log "Server timed out after ${SERVER_STARTUP_TIMEOUT}s"
    return 1
}

smoke_test() {
    local model_tag="$1"
    local resp
    resp=$(curl -sf --max-time 60 "http://localhost:$LLAMACPP_PORT/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "{\"model\":\"$model_tag\",\"messages\":[{\"role\":\"user\",\"content\":\"Say OK.\"}],\"max_tokens\":8}" 2>/dev/null || true)
    if echo "$resp" | grep -q '"choices"'; then
        log "Smoke test passed"
        return 0
    fi
    log "Smoke test FAILED: $resp"
    return 1
}

# ── Unpack model table ────────────────────────────────────────────────────────
MODEL_NAMES=()
MODEL_SUITES=()
MODEL_QUANTS=()
MODEL_NGLS=()
MODEL_PATHS=()
MODEL_TOKENIZERS=()
MODEL_CTX_SIZES=()
for entry in "${MODELS[@]}"; do
    IFS='|' read -r _n _s _q _ngl _p _t _c <<< "$entry"
    MODEL_NAMES+=("$_n")
    MODEL_SUITES+=("$_s")
    MODEL_QUANTS+=("$_q")
    MODEL_NGLS+=("${NGL_OVERRIDE:-$_ngl}")
    MODEL_PATHS+=("$_p")
    MODEL_TOKENIZERS+=("$_t")
    MODEL_CTX_SIZES+=("${_c:-$CONTEXT_SIZE}")
done

# ── Plan summary ──────────────────────────────────────────────────────────────
banner "RTX 4050 Laptop Single-Node Benchmark"
echo "  Suite     : $SUITE_FILTER"
echo "  Requests  : $REQS per run"
echo "  Prompts   : ${PROMPT_LENGTHS[*]}"
echo "  Gen lens  : ${GEN_LENGTHS[*]}"
echo "  Artifacts : $BASE_ARTIFACT"
[ -n "$ONLY_MODEL" ]   && echo "  Filter    : $ONLY_MODEL"
[ -n "$NGL_OVERRIDE" ] && echo "  NGL       : $NGL_OVERRIDE (override)"
[ "$DRY_RUN"  = 1 ]    && echo "  Mode      : DRY RUN"
[ "$NO_POWER" = 1 ]    && echo "  Power     : DISABLED"
[ -n "$RESUME_DIR" ]   && echo "  Mode      : RESUME ($RESUME_DIR)"

# ── Pre-flight: hardware, venv (aiperf/hf), and llama.cpp CUDA build ──────────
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

    # Auto-create ~/venv and install aiperf + huggingface_hub if missing
    if [ -z "$AIPERF_BIN" ] || [ -z "$HF_CLI" ]; then
        TARGET_VENV="${VENV_DIR:-$HOME/venv}"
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

    # Auto-clone / pull / build llama.cpp (CUDA SM_89) unless --skip-build
    if [ "$SKIP_BUILD" = 1 ]; then
        [ -x "$LLAMACPP_BIN" ] || { echo "ERROR: --skip-build passed but $LLAMACPP_BIN not found"; exit 1; }
        log "  llama-server (--skip-build): $LLAMACPP_BIN"
    else
        command -v cmake &>/dev/null || { echo "ERROR: cmake not found (sudo apt install cmake build-essential)"; exit 1; }
        command -v nvcc  &>/dev/null || { echo "ERROR: nvcc not found — install CUDA Toolkit for SM_${CUDA_ARCH}"; exit 1; }
        banner "Building llama.cpp (CUDA SM_${CUDA_ARCH}, Release)"
        if [ ! -d "$LLAMACPP_SRC_DIR/.git" ]; then
            log "Cloning llama.cpp into $LLAMACPP_SRC_DIR..."
            git clone https://github.com/ggml-org/llama.cpp.git "$LLAMACPP_SRC_DIR"
        else
            ( cd "$LLAMACPP_SRC_DIR" && git pull --ff-only ) || log "  git pull skipped/offline — building existing checkout"
        fi
        cmake -S "$LLAMACPP_SRC_DIR" -B "$LLAMACPP_SRC_DIR/build" \
            -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" -DCMAKE_BUILD_TYPE=Release
        cmake --build "$LLAMACPP_SRC_DIR/build" --config Release -j"$(nproc)" --target llama-server
        [ -x "$LLAMACPP_BIN" ] || { echo "ERROR: build finished but $LLAMACPP_BIN not found"; exit 1; }
        log "  Build OK: $LLAMACPP_BIN"
    fi
fi

# ── Pre-flight: download missing GGUFs ────────────────────────────────────────
banner "Pre-flight: checking / downloading missing GGUFs"
mkdir -p "$GGUF_DIR"
for i in "${!MODEL_NAMES[@]}"; do
    [ "$SUITE_FILTER" != "all" ] && [ "${MODEL_SUITES[$i]}" != "$SUITE_FILTER" ] && continue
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

[ "$DRY_RUN" != 1 ] && mkdir -p "$BASE_ARTIFACT"
SKIPPED_MODELS=()
BENCH_MODELS=()

# ── Sweep ─────────────────────────────────────────────────────────────────────
TOTAL_PER_MODEL=$(( ${#PROMPT_LENGTHS[@]} * ${#GEN_LENGTHS[@]} ))

for i in "${!MODEL_NAMES[@]}"; do
    MODEL_NAME="${MODEL_NAMES[$i]}"
    MODEL_SUITE="${MODEL_SUITES[$i]}"
    MODEL_QUANT="${MODEL_QUANTS[$i]}"
    MODEL_NGL="${MODEL_NGLS[$i]}"
    MODEL_PATH="${MODEL_PATHS[$i]}"
    MODEL_TOKENIZER="${MODEL_TOKENIZERS[$i]}"
    MODEL_CTX_SIZE="${MODEL_CTX_SIZES[$i]}"

    [ "$SUITE_FILTER" != "all" ] && [ "$MODEL_SUITE" != "$SUITE_FILTER" ] && continue
    [[ -n "$ONLY_MODEL" && "${MODEL_NAME,,}" != *"${ONLY_MODEL,,}"* ]] && continue

    if [ "$DRY_RUN" = 1 ]; then
        banner "[DRY] $MODEL_NAME  ($MODEL_SUITE | $MODEL_QUANT | -ngl $MODEL_NGL)"
        for GEN in "${GEN_LENGTHS[@]}"; do
            for CTX in "${PROMPT_LENGTHS[@]}"; do
                echo "    prompt=$CTX  gen=$GEN  ctx=$MODEL_CTX_SIZE"
            done
        done
        continue
    fi

    if [ ! -f "$MODEL_PATH" ]; then
        log "[SKIP] $MODEL_NAME — missing $MODEL_PATH"
        SKIPPED_MODELS+=("$MODEL_NAME (missing GGUF)")
        continue
    fi

    banner "Model: $MODEL_NAME  ($MODEL_SUITE | $MODEL_QUANT | -ngl $MODEL_NGL)"
    MODEL_TAG="$MODEL_NAME"
    SERVER_LOG="$BASE_ARTIFACT/${MODEL_NAME}_server.log"

    kill_server
    launch_server "$MODEL_PATH" "$MODEL_CTX_SIZE" "$MODEL_NGL" "$SERVER_LOG"
    if ! ensure_server_alive "$MODEL_PATH" "$MODEL_CTX_SIZE" "$MODEL_NGL" "$SERVER_LOG"; then
        SKIPPED_MODELS+=("$MODEL_NAME (server failed startup)")
        kill_server
        continue
    fi

    if [ "$SKIP_SMOKE" != 1 ]; then
        if ! smoke_test "$MODEL_TAG"; then
            SKIPPED_MODELS+=("$MODEL_NAME (smoke test failed)")
            kill_server
            continue
        fi
    fi

    BENCH_MODELS+=("$MODEL_NAME")
    RUN_NUM=0
    for GEN in "${GEN_LENGTHS[@]}"; do
        for CTX in "${PROMPT_LENGTHS[@]}"; do
            RUN_NUM=$((RUN_NUM + 1))
            ARTIFACT_DIR="$BASE_ARTIFACT/llamacpp/$MODEL_NAME/gen${GEN}/ctx${CTX}"
            mkdir -p "$ARTIFACT_DIR"
            if [ -f "$ARTIFACT_DIR/profile_export_aiperf.json" ]; then
                log "  [$RUN_NUM/$TOTAL_PER_MODEL] prompt=$CTX gen=$GEN  [RESUME SKIP]"
                continue
            fi
            [ "$CTX" -ge "$MODEL_CTX_SIZE" ] && { log "  [$RUN_NUM/$TOTAL_PER_MODEL] prompt=$CTX >= ctx $MODEL_CTX_SIZE [SKIP]"; continue; }
            log "  [$RUN_NUM/$TOTAL_PER_MODEL] prompt=$CTX  gen=$GEN  reqs=$REQS"
            if ! ensure_server_alive "$MODEL_PATH" "$MODEL_CTX_SIZE" "$MODEL_NGL" "$SERVER_LOG"; then
                SKIPPED_MODELS+=("$MODEL_NAME (server died at gen=$GEN ctx=$CTX)")
                stop_combo_power
                break 2
            fi
            printf '{"model":"%s","suite":"%s","quant":"%s","backend":"llama.cpp","ngl":%d,"gen":%d,"ctx":%d}\n' \
                "$MODEL_NAME" "$MODEL_SUITE" "$MODEL_QUANT" "$MODEL_NGL" "$GEN" "$CTX" > "$ARTIFACT_DIR/combo_info.json"

            start_combo_power "$ARTIFACT_DIR"
            start_combo_rss "$ARTIFACT_DIR" "$(cat "$SERVER_PIDFILE")"
            TERM=dumb "$AIPERF_BIN" profile \
                --model                         "$MODEL_TAG" \
                --streaming \
                --endpoint-type                 'chat' \
                --url                           "http://localhost:$LLAMACPP_PORT" \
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
                || log "  aiperf failed (ctx=$CTX gen=$GEN)"
            stop_combo_rss
            stop_combo_power
            [ "$RUN_NUM" -lt "$TOTAL_PER_MODEL" ] && { log "  Cooldown ${COOLDOWN_COMBO}s..."; sleep "$COOLDOWN_COMBO"; }
        done
    done

    kill_server
    log "Cooling ${COOLDOWN_MODEL}s..."
    sleep "$COOLDOWN_MODEL"
done

if [ "$DRY_RUN" = 1 ]; then
    banner "Dry run complete"; exit 0
fi
if [ "${#BENCH_MODELS[@]}" = 0 ]; then
    echo "  No models benchmarked."; exit 0
fi

# ── Generate report.md ────────────────────────────────────────────────────────
banner "Generating report.md"

cat > "$REPORT_PY" << 'PYEOF'
import sys, json, os, glob, statistics
from datetime import datetime

base_dir = sys.argv[1]
report_path = os.path.join(base_dir, "report.md")

def load_nvidia_smi(log_path):
    rows = []
    if not os.path.exists(log_path):
        return rows
    for line in open(log_path):
        parts = [p.strip() for p in line.strip().split(",")]
        if len(parts) < 5:
            continue
        try:
            ts = datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            pw = float(parts[1])
            temp = float(parts[2])
            clk = float(parts[3])
            vram = float(parts[4])
            rows.append((ts, pw, temp, clk, vram))
        except ValueError:
            continue
    return rows

def load_decode_windows(jsonl_path):
    wins = []
    if not os.path.exists(jsonl_path):
        return wins
    for line in open(jsonl_path):
        try:
            d = json.loads(line)
            s = d.get("request_ack_ns") or d.get("request_start_ns")
            e = d.get("request_end_ns")
            if s and e:
                wins.append((s / 1e9, e / 1e9))
        except Exception:
            continue
    return wins

def load_rss_mb(rss_path):
    vals = []
    if not os.path.exists(rss_path):
        return None
    for line in open(rss_path):
        s = line.strip()
        if s.isdigit():
            vals.append(int(s) / 1024.0)
    return max(vals) if vals else None

cells = []
for jf in sorted(glob.glob(os.path.join(base_dir, "llamacpp", "*", "gen*", "ctx*", "profile_export_aiperf.json"))):
    cdir = os.path.dirname(jf)
    info_f = os.path.join(cdir, "combo_info.json")
    info = json.load(open(info_f)) if os.path.exists(info_f) else {}
    d = json.load(open(jf))
    tps = (d.get("output_token_throughput_per_user") or {}).get("p50")
    osl = (d.get("output_sequence_length") or {}).get("p50") or info.get("gen")
    ttft = (d.get("time_to_first_token") or {}).get("p50")
    itl = (d.get("inter_token_latency") or {}).get("p50")
    e2e = (d.get("request_latency") or {}).get("p50")

    smi = load_nvidia_smi(os.path.join(cdir, "nvidia_smi.log"))
    wins = load_decode_windows(os.path.join(cdir, "profile_export.jsonl"))
    dec_pw = None
    if smi and wins:
        dec_samples = [r[1] for r in smi if any(a <= r[0] <= b for a, b in wins)]
        if dec_samples:
            dec_pw = statistics.median(dec_samples)
    if dec_pw is None and smi:
        dec_pw = statistics.median(r[1] for r in smi)

    tok_j = None
    if osl and dec_pw and tps and dec_pw > 0 and tps > 0:
        p50_decode_s = osl / tps
        tok_j = osl / (dec_pw * p50_decode_s)

    peak_vram = max((r[4] for r in smi), default=None)
    peak_temp = max((r[2] for r in smi), default=None)
    avg_clk = statistics.mean(r[3] for r in smi) if smi else None
    peak_rss = load_rss_mb(os.path.join(cdir, "rss.log"))

    cells.append({
        "model": info.get("model", "?"),
        "suite": info.get("suite", "?"),
        "ngl": info.get("ngl", "?"),
        "ctx": info.get("ctx", "?"),
        "gen": info.get("gen", "?"),
        "tok_s": tps,
        "tok_j": tok_j,
        "ttft_ms": ttft,
        "itl_ms": itl,
        "e2e_ms": e2e,
        "dec_pw": dec_pw,
        "vram_mb": peak_vram,
        "rss_mb": peak_rss,
        "temp_c": peak_temp,
        "clk_mhz": avg_clk,
    })

lines = [
    "# RTX 4050 Laptop Single-Node Benchmark Report",
    "",
    f"Generated: {datetime.now().isoformat(timespec='seconds')}",
    "",
    "| Model | Suite | -ngl | ctx | gen | tok/s (p50) | tok/J (decode) | TTFT (ms) | ITL (ms) | Decode W | Peak VRAM (MB) | Peak RSS (MB) | Peak GPU C | Avg SM MHz |",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]
def f(v, n=1):
    return "-" if v is None else f"{v:.{n}f}"

for c in cells:
    lines.append(
        f"| {c['model']} | {c['suite']} | {c['ngl']} | {c['ctx']} | {c['gen']} | "
        f"{f(c['tok_s'],2)} | {f(c['tok_j'],3)} | {f(c['ttft_ms'],1)} | {f(c['itl_ms'],2)} | "
        f"{f(c['dec_pw'],1)} | {f(c['vram_mb'],0)} | {f(c['rss_mb'],0)} | {f(c['temp_c'],0)} | {f(c['clk_mhz'],0)} |"
    )

with open(report_path, "w") as out:
    out.write("\n".join(lines) + "\n")
print(f"Wrote {report_path} ({len(cells)} cells)")
PYEOF

python3 "$REPORT_PY" "$BASE_ARTIFACT"
banner "Done! Report: $BASE_ARTIFACT/report.md"
