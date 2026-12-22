#!/bin/bash
# benchmark_non_reasoning.sh — LLM benchmark: Mac Mini M4 16GB
#
# Per model: ONE server launch → smoke → aiperf sweep.
# Sweeps: prompt in {256,512,1024,2048,4096} × gen in {256,512,1024}
# Power measured via macOS powermetrics (requires sudo; skip with --no-power)
# Backends: llamacpp (GGUF, default) or mlxlm (MLX 4-bit) — same aiperf
# sweep/methodology either way, so report.md rows are directly comparable.
#
# Usage:
#   bash benchmark_non_reasoning.sh                    # llamacpp, all models
#   bash benchmark_non_reasoning.sh --backend mlxlm    # MLX-LM instead of llama.cpp
#   bash benchmark_non_reasoning.sh --reqs 20
#   bash benchmark_non_reasoning.sh --only qwen3-8b
#   bash benchmark_non_reasoning.sh --skip-smoke
#   bash benchmark_non_reasoning.sh --dry-run
#   bash benchmark_non_reasoning.sh --resume DIR
#   bash benchmark_non_reasoning.sh --no-power         # skip powermetrics (no sudo needed)
#   bash benchmark_non_reasoning.sh --stream           # download one model at a time,
#                                                       # benchmark it, delete it, repeat —
#                                                       # keeps disk usage to ~one model's
#                                                       # worth instead of the whole set.
#                                                       # Only deletes what --stream itself
#                                                       # downloaded, never a pre-existing file.

set -euo pipefail

export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"

# ── Ensure tmux is installed ──────────────────────────────────────────────────
if ! command -v tmux &>/dev/null; then
    echo "tmux not found — installing via brew..."
    brew install tmux
fi

# ── Ensure hf CLI is available ────────────────────────────────────────────────
# huggingface_hub ≥1.0 ships the CLI as `hf` (not `huggingface-cli`).
VENV_PYTHON="$HOME/venv/bin/python3"
VENV_HF_CLI="$HOME/venv/bin/hf"
if [ ! -f "$VENV_HF_CLI" ]; then
    echo "hf CLI not found — installing huggingface_hub into ~/venv..."
    "$VENV_PYTHON" -m pip install -U "huggingface_hub"
fi
if [ ! -f "$VENV_HF_CLI" ]; then
    echo "ERROR: hf CLI not available after install."
    echo "  Try: $VENV_PYTHON -m pip install -U huggingface_hub"
    exit 1
fi

# ── Auto-relaunch inside tmux if not already there ────────────────────────────
if [ -z "${TMUX:-}" ]; then
    SESSION="non-reasoning-bench"
    tmux kill-session -t "$SESSION" 2>/dev/null || true
    tmux new-session -d -s "$SESSION" \
        "bash $(realpath "$0") $(printf '%q ' "$@"); echo 'Done — press Enter to exit'; read"
    echo "Launched in tmux session '$SESSION'"
    echo "Attach with:  tmux attach -t $SESSION"
    exit 0
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── Config ────────────────────────────────────────────────────────────────────
BACKEND="llamacpp"    # llamacpp | mlxlm
REQS=20
ONLY_MODEL=""
SKIP_SMOKE=0
DRY_RUN=0
RESUME_DIR=""
NO_POWER=0
STREAM_MODELS=0   # --stream: download one model, benchmark it, delete it, repeat
CONCURRENCY=1
SLICE_DURATION=30
RANDOM_SEED=42
REQUEST_TIMEOUT=180
COOLDOWN_COMBO=10
COOLDOWN_MODEL=30
SERVER_STARTUP_TIMEOUT=300

PROMPT_LENGTHS=(256 512 1024 2048 4096)
GEN_LENGTHS=(256 512 1024)
CONTEXT_SIZE=6144   # max_prompt(4096) + max_gen(1024) + 1024 headroom

LLAMACPP_BIN="${LLAMACPP_BIN:-$HOME/llama.cpp/build/bin/llama-server}"
LLAMACPP_PORT=8080

MLX_LM_BIN="${MLX_LM_BIN:-$HOME/Desktop/smolbenchmark/venv/bin/mlx_lm.server}"
MLX_PORT=8080
MLX_DIR="$HOME/mlx-models"

GGUF_DIR="$HOME/gguf-models"
POWER_PIDFILE="/tmp/blog_bench_power.pid"
RSS_PIDFILE="/tmp/blog_bench_rss.pid"
SERVER_PIDFILE="/tmp/blog_bench_server.pid"

# ── Model table: name|quant|gguf_path|tokenizer|ctx_size|mlx_path ────────────
# GGUF source notes (searched June 2025):
#   Granite  → ibm-granite org publishes official GGUFs; 4.0-tiny is MoE so using 4.1 (dense)
#   Nemotron → NVIDIA does NOT publish GGUFs; bartowski is the canonical community source
#   Qwen     → Qwen org publishes official GGUFs for all three models
#   Gemma 3  → Google publishes QAT Q4_0 only; ggml-org (llama.cpp team) has Q4_K_M for 4B/9B/12B
# mlx_path is blank where no 4-bit MLX conversion is published (both Nemotron
# models — mlx-community only has newer Nemotron-Nano-9B-v2/Nano-4B, not these
# exact checkpoints) — those are skipped for --backend mlxlm.
declare -a MODELS=(
    "granite41-3b|Q4_K_M|$GGUF_DIR/granite41-3b-q4_k_m.gguf|ibm-granite/granite-4.1-3b|6144|$MLX_DIR/granite-4.1-3b-4bit"
    "granite41-8b|Q4_K_M|$GGUF_DIR/granite41-8b-q4_k_m.gguf|ibm-granite/granite-4.1-8b|6144|$MLX_DIR/granite-4.1-8b-4bit"
    "nemotron-mini-4b|Q4_K_M|$GGUF_DIR/nemotron-mini-4b-q4_k_m.gguf|nvidia/Nemotron-Mini-4B-Instruct|4096|"
    "nemotron-nano-8b|Q4_K_M|$GGUF_DIR/nemotron-nano-8b-q4_k_m.gguf|nvidia/Llama-3.1-Nemotron-Nano-8B-v1|6144|"
    "qwen3-4b|Q4_K_M|$GGUF_DIR/Qwen3-4B-Q4_K_M.gguf|Qwen/Qwen3-4B|6144|$MLX_DIR/Qwen3-4B-4bit"
    "qwen3-8b|Q4_K_M|$GGUF_DIR/Qwen3-8B-Q4_K_M.gguf|Qwen/Qwen3-8B|6144|$MLX_DIR/Qwen3-8B-4bit"
    "qwen2.5-7b|Q4_K_M|$GGUF_DIR/Qwen2.5-7B-Instruct-Q4_K_M.gguf|Qwen/Qwen2.5-7B-Instruct|6144|$MLX_DIR/Qwen2.5-7B-Instruct-4bit"
    "gemma3-4b|Q4_K_M|$GGUF_DIR/gemma3-4b-q4_k_m.gguf|google/gemma-3-4b-it|6144|$MLX_DIR/gemma-3-4b-it-4bit"
    "gemma3-12b|Q4_K_M|$GGUF_DIR/gemma3-12b-q4_k_m.gguf|google/gemma-3-12b-it|6144|$MLX_DIR/gemma-3-12b-it-4bit"
)

# ── GGUF download sources: local_filename -> "hf_repo hf_filename" ────────────
declare -A GGUF_SOURCES=(
    # IBM Granite 4.1 — official ibm-granite org GGUFs (dense, not MoE)
    ["granite41-3b-q4_k_m.gguf"]="ibm-granite/granite-4.1-3b-GGUF granite-4.1-3b-Q4_K_M.gguf"
    ["granite41-8b-q4_k_m.gguf"]="ibm-granite/granite-4.1-8b-GGUF granite-4.1-8b-Q4_K_M.gguf"

    # NVIDIA Nemotron — no official NVIDIA GGUF repo exists; bartowski is canonical
    ["nemotron-mini-4b-q4_k_m.gguf"]="bartowski/Nemotron-Mini-4B-Instruct-GGUF Nemotron-Mini-4B-Instruct-Q4_K_M.gguf"
    # bartowski prefixes the file with "nvidia_" — confirmed June 2026
    ["nemotron-nano-8b-q4_k_m.gguf"]="bartowski/nvidia_Llama-3.1-Nemotron-Nano-8B-v1-GGUF nvidia_Llama-3.1-Nemotron-Nano-8B-v1-Q4_K_M.gguf"

    # Qwen — Qwen3 from official Qwen org; Qwen2.5-7B from bartowski (Qwen org only has split files)
    ["Qwen3-4B-Q4_K_M.gguf"]="Qwen/Qwen3-4B-GGUF Qwen3-4B-Q4_K_M.gguf"
    ["Qwen3-8B-Q4_K_M.gguf"]="Qwen/Qwen3-8B-GGUF Qwen3-8B-Q4_K_M.gguf"
    ["Qwen2.5-7B-Instruct-Q4_K_M.gguf"]="bartowski/Qwen2.5-7B-Instruct-GGUF Qwen2.5-7B-Instruct-Q4_K_M.gguf"

    # Gemma 3 — ggml-org (llama.cpp maintainers) publishes Q4_K_M; Google only publishes QAT Q4_0
    # Note: Gemma 3 has no 9B variant; available sizes are 1b, 4b, 12b, 27b
    ["gemma3-4b-q4_k_m.gguf"]="ggml-org/gemma-3-4b-it-GGUF gemma-3-4b-it-Q4_K_M.gguf"
    ["gemma3-12b-q4_k_m.gguf"]="ggml-org/gemma-3-12b-it-GGUF gemma-3-12b-it-Q4_K_M.gguf"
)

# ── MLX download sources: local_dirname -> hf_repo ────────────────────────────
declare -A MLX_SOURCES=(
    ["granite-4.1-3b-4bit"]="mlx-community/granite-4.1-3b-4bit"
    ["granite-4.1-8b-4bit"]="mlx-community/granite-4.1-8b-4bit"
    ["Qwen3-4B-4bit"]="mlx-community/Qwen3-4B-4bit"
    ["Qwen3-8B-4bit"]="mlx-community/Qwen3-8B-4bit"
    ["Qwen2.5-7B-Instruct-4bit"]="mlx-community/Qwen2.5-7B-Instruct-4bit"
    ["gemma-3-4b-it-4bit"]="mlx-community/gemma-3-4b-it-4bit"
    ["gemma-3-12b-it-4bit"]="mlx-community/gemma-3-12b-it-4bit"
)

# ── Argument parsing ──────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --backend)    BACKEND="$2";     shift 2 ;;
        --reqs)       REQS="$2";        shift 2 ;;
        --only)       ONLY_MODEL="$2";  shift 2 ;;
        --skip-smoke) SKIP_SMOKE=1;     shift ;;
        --dry-run)    DRY_RUN=1;        shift ;;
        --resume)     RESUME_DIR="$2";  shift 2 ;;
        --no-power)   NO_POWER=1;       shift ;;
        --stream)     STREAM_MODELS=1;  shift ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

[[ "$BACKEND" =~ ^(llamacpp|mlxlm)$ ]] || \
    { echo "ERROR: --backend must be llamacpp|mlxlm"; exit 1; }

# ── Cache sudo for the full run (powermetrics needs it) ───────────────────────
# Must run after argument parsing so --no-power actually skips it.
if [ "$NO_POWER" != 1 ]; then
    sudo -v
    ( while true; do sudo -n -v; sleep 60; done ) &
    SUDO_KEEPALIVE_PID=$!
    trap 'kill "$SUDO_KEEPALIVE_PID" 2>/dev/null || true' EXIT
fi

# ── Sweep setup ───────────────────────────────────────────────────────────────
SWEEP_DATE=$(date +%Y%m%d-%H%M)
if [ -n "$RESUME_DIR" ]; then
    BASE_ARTIFACT="$RESUME_DIR"
else
    BASE_ARTIFACT="$HOME/Desktop/smolbenchmark/benchmark-mac-mini-m4/non-reasoning-models/artifacts/mac-m4-${SWEEP_DATE}"
fi
TIMING_LOG="$BASE_ARTIFACT/model_timing.log"

# ── Helpers ───────────────────────────────────────────────────────────────────
banner() { echo ""; echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"; echo "  $*"; echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"; }
log()    { echo "  [$(date +%H:%M:%S)] $*"; }

# ── Power monitoring via macOS powermetrics ───────────────────────────────────
start_combo_powermetrics() {
    local artifact_dir="$1"
    [ "$NO_POWER" = 1 ] && return
    [ -f "$POWER_PIDFILE" ] && sudo kill "$(cat "$POWER_PIDFILE")" 2>/dev/null || true
    rm -f "$POWER_PIDFILE"
    [ "$DRY_RUN" = 1 ] && return
    sudo powermetrics --samplers cpu_power,gpu_power,thermal \
        -i 50 -n 99999 \
        > "$artifact_dir/powermetrics.log" 2>/dev/null &
    echo $! > "$POWER_PIDFILE"
}

stop_combo_powermetrics() {
    [ "$NO_POWER" = 1 ] && return
    if [ -f "$POWER_PIDFILE" ]; then
        sudo kill "$(cat "$POWER_PIDFILE")" 2>/dev/null || true
        rm -f "$POWER_PIDFILE"
    fi
    sudo pkill -f "powermetrics" 2>/dev/null || true
}

# ── RSS sampling — peak physical RAM used by inference process per combo ──────
# Samples the target PID's RSS (KB) every 50 ms, writes one value per line.
# Report reads the max — that's peak model+KV-cache footprint during the run.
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
    pkill -f "mlx_lm.server.*--port $MLX_PORT" 2>/dev/null || true
    sleep 5
}

# Launches the server for the active $BACKEND. mlx-lm has no equivalents for
# -ngl/-t/-fa/--prio/--mlock (MLX always runs fully on GPU, no thread/priority
# knobs). --prompt-cache-size 0 / --decode-concurrency 1 --prompt-concurrency 1
# mirror llama.cpp's --no-cache-prompt --cache-ram 0 / --parallel 1 for a fair
# single-request, no-cache comparison (same reasoning as the MoE benchmark).
launch_server() {
    local model_path="$1" ctx_size="$2" srv_log="$3"
    if [ "$BACKEND" = "llamacpp" ]; then
        "$LLAMACPP_BIN" -m "$model_path" --host 0.0.0.0 --port "$LLAMACPP_PORT" \
            -ngl 99 --parallel 1 -c "$ctx_size" \
            -t 1 -fa 1 --prio 2 --mlock \
            --no-cache-prompt --cache-ram 0 \
            >> "$srv_log" 2>&1 &
    else
        "$MLX_LM_BIN" --model "$model_path" --host 0.0.0.0 --port "$MLX_PORT" \
            --prompt-cache-size 0 \
            --decode-concurrency 1 --prompt-concurrency 1 \
            >> "$srv_log" 2>&1 &
    fi
    echo $! > "$SERVER_PIDFILE"
}

server_port() { [ "$BACKEND" = "llamacpp" ] && echo "$LLAMACPP_PORT" || echo "$MLX_PORT"; }

ensure_server_alive() {
    local model_path="$1" ctx_size="$2" srv_log="$3"
    local port; port=$(server_port)
    local code
    code=$(curl -s "http://localhost:$port/v1/models" --max-time 3 \
           -o /dev/null -w "%{http_code}" 2>/dev/null || true)
    [ "$code" = "200" ] && return 0

    log "  [!] server not responding (HTTP $code) — restarting..."
    kill_server
    sleep 3
    launch_server "$model_path" "$ctx_size" "$srv_log"
    local elapsed=0
    while [ "$elapsed" -lt "$SERVER_STARTUP_TIMEOUT" ]; do
        sleep 2; elapsed=$((elapsed + 2))
        ! kill -0 "$(cat "$SERVER_PIDFILE" 2>/dev/null)" 2>/dev/null && \
            log "  [RESTART FAIL] server died" && return 1
        code=$(curl -s "http://localhost:$port/v1/models" --max-time 3 \
               -o /dev/null -w "%{http_code}" 2>/dev/null || true)
        [ "$code" = "200" ] && log "  [RESTART OK] t=${elapsed}s" && return 0
    done
    log "  [RESTART FAIL] timed out after ${SERVER_STARTUP_TIMEOUT}s"; return 1
}

# ── Per-model download (used both by the upfront pre-flight and by --stream) ──
# Downloads model index $1's weights if missing. Sets DOWNLOADED_THIS_CALL=1 if
# a download actually happened (so --stream knows it's safe to delete
# afterward), 0 if the file/dir was already present (never delete those).
download_model_if_missing() {
    local i="$1"
    DOWNLOADED_THIS_CALL=0
    if [ "$BACKEND" = "llamacpp" ]; then
        local local_name; local_name=$(basename "${MODEL_PATHS[$i]}")
        [ -z "${GGUF_SOURCES[$local_name]:-}" ] && return 0
        local local_path="$GGUF_DIR/$local_name"
        if [ -f "$local_path" ]; then log "  [OK]   $local_name"; return 0; fi
        mkdir -p "$GGUF_DIR"
        local hf_repo hf_file
        read -r hf_repo hf_file <<< "${GGUF_SOURCES[$local_name]}"
        log "  [DL]   $local_name  ←  $hf_repo / $hf_file"
        if "$VENV_HF_CLI" download "$hf_repo" "$hf_file" --local-dir "$GGUF_DIR"; then
            local tmp_path="$GGUF_DIR/$hf_file"
            [ "$tmp_path" != "$local_path" ] && [ -f "$tmp_path" ] && mv "$tmp_path" "$local_path"
            if [ -f "$local_path" ]; then
                log "  [DONE] $local_name"; DOWNLOADED_THIS_CALL=1; return 0
            else
                log "  [FAIL] $local_name not found after download"; return 1
            fi
        else
            log "  [FAIL] Could not download $local_name"; return 1
        fi
    else
        local mlx_path="${MODEL_MLX_PATHS[$i]}"
        [ -z "$mlx_path" ] && return 0
        local local_name; local_name=$(basename "$mlx_path")
        [ -z "${MLX_SOURCES[$local_name]:-}" ] && return 0
        if [ -d "$mlx_path" ]; then log "  [OK]   $local_name"; return 0; fi
        mkdir -p "$MLX_DIR"
        local hf_repo="${MLX_SOURCES[$local_name]}"
        log "  [DL]   $local_name  ←  $hf_repo"
        if "$VENV_HF_CLI" download "$hf_repo" --local-dir "$mlx_path"; then
            log "  [DONE] $local_name"; DOWNLOADED_THIS_CALL=1; return 0
        else
            log "  [FAIL] Could not download $local_name"; return 1
        fi
    fi
}

# Deletes model index $1's on-disk weights, only when --stream is active and
# this run is the one that downloaded them (never touches a pre-existing file).
cleanup_model_if_streamed() {
    local i="$1"
    [ "$STREAM_MODELS" = 1 ] || return 0
    [ "${MODEL_WAS_DOWNLOADED:-0}" = 1 ] || return 0
    local path
    if [ "$BACKEND" = "llamacpp" ]; then path="${MODEL_PATHS[$i]}"; else path="${MODEL_MLX_PATHS[$i]}"; fi
    [ -z "$path" ] && return 0
    log "  [STREAM] Deleting $path to free disk space..."
    rm -rf "$path"
}

# Stops the run immediately on any failure, so a broken model doesn't get
# silently skipped while the sweep quietly continues for hours — the failure
# is on screen (and in the tmux pane) the moment it happens, not discovered
# after the fact in report.md. Cleans up the running server/telemetry first;
# deliberately does NOT delete a --stream-downloaded model on abort, so it's
# still there to inspect. Re-run with --resume to continue past whatever
# already finished (a fixed --only <model> narrows a retry to just the failure).
abort() {
    log "  [ABORT] $1"
    stop_combo_powermetrics 2>/dev/null || true
    stop_combo_rss 2>/dev/null || true
    kill_server 2>/dev/null || true
    echo ""
    echo "  ┌─────────────────────────────────────────────────────┐"
    echo "  │  RUN STOPPED: $1"
    echo "  └─────────────────────────────────────────────────────┘"
    exit 1
}

# ── Smoke test ────────────────────────────────────────────────────────────────
smoke_test() {
    local url="$1" model_tag="$2"
    log "  ── Smoke ─────────────────────────────────────────────"
    local pass=1
    for tok_count in 32 256 512; do
        log "  Sending ~${tok_count}-tok prompt..."
        local payload
        payload=$(python3 -c "
import json, sys
content = 'The quick brown fox jumped over the lazy dog. ' * $((tok_count / 8 + 1))
print(json.dumps({'model': sys.argv[1], 'messages': [{'role': 'user', 'content': content}], 'max_tokens': 32}))
" "$model_tag")
        set +e
        local resp curl_exit
        resp=$(curl -s "$url/v1/chat/completions" \
            -H "Content-Type: application/json" \
            -d "$payload" \
            --max-time 120 2>/dev/null)
        curl_exit=$?
        set -e
        if [ "$curl_exit" != 0 ]; then
            log "  [!] curl failed (exit $curl_exit) at ~${tok_count} tok"
            pass=0; break
        fi
        set +e
        echo "$resp" | python3 -c \
            "import sys,json; d=json.load(sys.stdin); assert d.get('choices',[{}])[0].get('message')" \
            2>/dev/null
        local py_exit=$?
        set -e
        if [ "$py_exit" = 0 ]; then
            log "  [OK] ~${tok_count} tok"
        else
            log "  [!] ~${tok_count} tok — bad response: ${resp:0:120}"
            pass=0; break
        fi
    done
    log "  ──────────────────────────────────────────────────────"
    return $((1 - pass))
}

# ── Parse model table ─────────────────────────────────────────────────────────
declare -a MODEL_NAMES MODEL_QUANTS MODEL_PATHS MODEL_TOKENIZERS MODEL_CTX_SIZES MODEL_MLX_PATHS

for entry in "${MODELS[@]}"; do
    IFS='|' read -r n q p t c m <<< "$entry"
    MODEL_NAMES+=("$n")
    MODEL_QUANTS+=("$q")
    MODEL_PATHS+=("$p")
    MODEL_TOKENIZERS+=("$t")
    MODEL_CTX_SIZES+=("${c:-$CONTEXT_SIZE}")
    MODEL_MLX_PATHS+=("$m")
done

# ── Print config banner ───────────────────────────────────────────────────────
banner "LLM Benchmark  |  Mac Mini M4 16GB"
echo "  Date      : $(date -Iseconds)"
echo "  Backend   : $BACKEND"
echo "  Requests  : $REQS per run"
echo "  Prompts   : ${PROMPT_LENGTHS[*]}"
echo "  Gen lens  : ${GEN_LENGTHS[*]}"
echo "  Artifacts : $BASE_ARTIFACT"
[ -n "$ONLY_MODEL" ] && echo "  Filter    : $ONLY_MODEL"
[ "$DRY_RUN"  = 1  ] && echo "  Mode      : DRY RUN"
[ "$NO_POWER" = 1  ] && echo "  Power     : DISABLED"
[ -n "$RESUME_DIR" ] && echo "  Mode      : RESUME ($RESUME_DIR)"

# ── Initial cleanup ───────────────────────────────────────────────────────────
banner "Cleanup"
pkill -f "llama-server.*$LLAMACPP_PORT" 2>/dev/null && log "killed llama-server" || true
pkill -f "mlx_lm.server.*--port $MLX_PORT" 2>/dev/null && log "killed mlx_lm.server" || true
stop_combo_powermetrics 2>/dev/null || true
rm -f "$SERVER_PIDFILE"
sleep 2

if [ "$STREAM_MODELS" = 1 ]; then
    banner "Pre-flight: skipped (--stream downloads one model at a time inside the sweep)"
elif [ "$BACKEND" = "llamacpp" ]; then
    # Only fetches sources for models that pass --only, so a filtered run doesn't
    # re-download unrelated multi-GB GGUFs for models it won't even benchmark.
    banner "Pre-flight: checking / downloading missing GGUFs"
    mkdir -p "$GGUF_DIR"
    for i in "${!MODEL_NAMES[@]}"; do
        [[ -n "$ONLY_MODEL" && "${MODEL_NAMES[$i],,}" != *"${ONLY_MODEL,,}"* ]] && continue
        download_model_if_missing "$i" || abort "could not download ${MODEL_NAMES[$i]}"
    done
else
    banner "Pre-flight: checking / downloading missing MLX models"
    mkdir -p "$MLX_DIR"
    for i in "${!MODEL_NAMES[@]}"; do
        [[ -n "$ONLY_MODEL" && "${MODEL_NAMES[$i],,}" != *"${ONLY_MODEL,,}"* ]] && continue
        download_model_if_missing "$i" || abort "could not download ${MODEL_NAMES[$i]}"
    done
fi

# ── Activate aiperf venv ──────────────────────────────────────────────────────
AIPERF_BIN="$HOME/Desktop/smolbenchmark/venv/bin/aiperf"
[ -f "$AIPERF_BIN" ] || { echo "ERROR: aiperf not found at $AIPERF_BIN"; echo "  Run: pip install 'aiperf @ git+https://github.com/ai-dynamo/aiperf.git' inside ~/Desktop/smolbenchmark/venv/"; exit 1; }
source "$HOME/Desktop/smolbenchmark/venv/bin/activate"

mkdir -p "$BASE_ARTIFACT"

SKIPPED_MODELS=()
BENCH_MODELS=()

# ══════════════════════════════════════════════════════════════════════════════
# Sweep — same for llamacpp and mlxlm backends (aiperf hits an OpenAI-compatible
# /v1/chat/completions endpoint either way)
# ══════════════════════════════════════════════════════════════════════════════
run_backend() {
    banner "Backend: $BACKEND"
    local PORT; PORT=$(server_port)
    if [ "$BACKEND" = "llamacpp" ]; then
        [ -f "$LLAMACPP_BIN" ] || { log "[SKIP] llama-server not found: $LLAMACPP_BIN"; return; }
    else
        [ -f "$MLX_LM_BIN" ] || { log "[SKIP] mlx_lm.server not found: $MLX_LM_BIN"; return; }
    fi

    for i in "${!MODEL_NAMES[@]}"; do
        local MODEL_NAME="${MODEL_NAMES[$i]}"
        local MODEL_QUANT="${MODEL_QUANTS[$i]}"
        local MODEL_TOKENIZER="${MODEL_TOKENIZERS[$i]}"
        local MODEL_CTX_SIZE="${MODEL_CTX_SIZES[$i]}"
        local MODEL_PATH MODEL_TAG
        if [ "$BACKEND" = "llamacpp" ]; then
            MODEL_PATH="${MODEL_PATHS[$i]}"
            MODEL_TAG="$MODEL_NAME"   # llama-server ignores the "model" field, any tag works
        else
            MODEL_PATH="${MODEL_MLX_PATHS[$i]}"
            MODEL_TAG="$MODEL_PATH"   # mlx_lm.server routes multi-model requests by exact path match
        fi

        [[ -n "$ONLY_MODEL" && "${MODEL_NAME,,}" != *"${ONLY_MODEL,,}"* ]] && continue
        [ -z "$MODEL_PATH" ] && { log "[SKIP] $BACKEND: $MODEL_NAME — no path configured for this backend"; continue; }
        [ "$DRY_RUN" = 1 ] && { log "[DRY RUN] $BACKEND: $MODEL_NAME  path=$([ -e "$MODEL_PATH" ] && echo OK || echo MISSING)"; continue; }

        local missing=0
        for G in "${GEN_LENGTHS[@]}"; do
            for P in "${PROMPT_LENGTHS[@]}"; do
                [ ! -f "$BASE_ARTIFACT/$BACKEND/$MODEL_NAME/gen${G}/ctx${P}/profile_export_aiperf.json" ] && \
                    missing=$((missing + 1))
            done
        done
        if [ "$missing" = 0 ]; then
            log "  [RESUME SKIP] $BACKEND/$MODEL_NAME — all combos done"
            BENCH_MODELS+=("$BACKEND:$i")
            continue
        fi

        echo ""
        echo "  ┌─────────────────────────────────────────────────────┐"
        printf "  │  %-8s / %-40s│\n" "$BACKEND" "$MODEL_NAME ($MODEL_QUANT)"
        printf "  │  ctx=%-47s│\n" "$MODEL_CTX_SIZE"
        echo "  └─────────────────────────────────────────────────────┘"

        local MODEL_WAS_DOWNLOADED=0
        if [ "$STREAM_MODELS" = 1 ]; then
            log "  [STREAM] Downloading $MODEL_NAME..."
            download_model_if_missing "$i" || abort "could not download $MODEL_NAME"
            MODEL_WAS_DOWNLOADED=$DOWNLOADED_THIS_CALL
        fi

        if [ ! -e "$MODEL_PATH" ]; then
            abort "$MODEL_NAME model not found: $MODEL_PATH"
        fi

        local SERVER_LOG="$BASE_ARTIFACT/$BACKEND/${MODEL_NAME}-server.log"
        mkdir -p "$(dirname "$SERVER_LOG")"
        log "Launching $BACKEND server on :$PORT..."
        launch_server "$MODEL_PATH" "$MODEL_CTX_SIZE" "$SERVER_LOG"
        log "  PID: $(cat "$SERVER_PIDFILE")"

        local READY=0 ELAPSED=0
        while [ "$ELAPSED" -lt "$SERVER_STARTUP_TIMEOUT" ]; do
            sleep 2; ELAPSED=$((ELAPSED + 2))
            if ! kill -0 "$(cat "$SERVER_PIDFILE" 2>/dev/null)" 2>/dev/null; then
                log "  [!] Server died at t=${ELAPSED}s (OOM?)"
                grep -E "error|OOM|failed|Metal" "$SERVER_LOG" | tail -5 | sed 's/^/      /'
                kill_server; break
            fi
            local CODE
            CODE=$(curl -s "http://localhost:$PORT/v1/models" --max-time 3 \
                   -o /dev/null -w "%{http_code}" 2>/dev/null || true)
            if   [ "$CODE" = "200" ]; then READY=1; log "  [OK] HTTP 200 at t=${ELAPSED}s"; break
            elif [ "$CODE" = "503" ]; then log "  t=${ELAPSED}s: loading weights..."
            else                           log "  t=${ELAPSED}s: HTTP $CODE"; fi
        done

        if [ "$READY" = 0 ]; then
            abort "$MODEL_NAME server did not start"
        fi

        if [ "$SKIP_SMOKE" = 1 ]; then
            log "  [SMOKE SKIP]"
        else
            if ! smoke_test "http://localhost:$PORT" "$MODEL_TAG"; then
                abort "$MODEL_NAME failed smoke test"
            fi
            log "  [SMOKE PASS]"
        fi

        BENCH_MODELS+=("$BACKEND:$i")

        local RUN_NUM=0
        local TOTAL_RUNS=$(( ${#GEN_LENGTHS[@]} * ${#PROMPT_LENGTHS[@]} ))
        for GEN in "${GEN_LENGTHS[@]}"; do
            for CTX in "${PROMPT_LENGTHS[@]}"; do
                RUN_NUM=$((RUN_NUM + 1))
                local ARTIFACT_DIR="$BASE_ARTIFACT/$BACKEND/$MODEL_NAME/gen${GEN}/ctx${CTX}"
                mkdir -p "$ARTIFACT_DIR"
                [ -f "$ARTIFACT_DIR/profile_export_aiperf.json" ] && \
                    { log "  [$RUN_NUM/$TOTAL_RUNS] prompt=$CTX gen=$GEN  [RESUME SKIP]"; continue; }
                [ "$CTX" -ge "$MODEL_CTX_SIZE" ] && \
                    { log "  [$RUN_NUM/$TOTAL_RUNS] prompt=$CTX gen=$GEN  [SKIP: prompt >= ctx_size $MODEL_CTX_SIZE]"; continue; }
                log "  [$RUN_NUM/$TOTAL_RUNS] prompt=$CTX  gen=$GEN  reqs=$REQS"
                if ! ensure_server_alive "$MODEL_PATH" "$MODEL_CTX_SIZE" "$SERVER_LOG"; then
                    stop_combo_powermetrics
                    abort "$MODEL_NAME server unrecoverable at gen=$GEN ctx=$CTX"
                fi
                printf '{"model":"%s","quant":"%s","backend":"%s","gen":%d,"ctx":%d}\n' \
                    "$MODEL_NAME" "$MODEL_QUANT" "$BACKEND" "$GEN" "$CTX" > "$ARTIFACT_DIR/combo_info.json"
                start_combo_powermetrics "$ARTIFACT_DIR"
                start_combo_rss "$ARTIFACT_DIR" "$(cat "$SERVER_PIDFILE")"
                # TERM=dumb prevents textual from reading mouse/special bytes that
                # cause UnicodeDecodeError in its input thread inside tmux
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
                    || { stop_combo_rss; stop_combo_powermetrics; abort "$MODEL_NAME: aiperf failed at gen=$GEN ctx=$CTX"; }
                stop_combo_rss
                stop_combo_powermetrics
                [ "$RUN_NUM" -lt "$TOTAL_RUNS" ] && { log "  Cooldown ${COOLDOWN_COMBO}s..."; sleep "$COOLDOWN_COMBO"; }
            done
        done

        kill_server
        cleanup_model_if_streamed "$i"
        log "Cooling ${COOLDOWN_MODEL}s..."
        sleep "$COOLDOWN_MODEL"
    done
}

# ── Run ───────────────────────────────────────────────────────────────────────
banner "Running benchmarks"
run_backend

stop_combo_powermetrics

if [ "$DRY_RUN" = 1 ]; then
    banner "Dry run complete"; exit 0
fi
if [ "${#BENCH_MODELS[@]}" = 0 ]; then
    echo "  No models benchmarked."; exit 0
fi

# ── Generate report.md ────────────────────────────────────────────────────────
banner "Generating report.md"

SKIPPED_STR=""
for s in "${SKIPPED_MODELS[@]}"; do SKIPPED_STR="${SKIPPED_STR}${s}||"; done

python3 "$SCRIPT_DIR/lib/generate_report.py" "$BASE_ARTIFACT" "$SKIPPED_STR"

banner "Done"
echo "  Artifacts : $BASE_ARTIFACT"
echo "  Report    : $BASE_ARTIFACT/report.md"
echo ""

deactivate 2>/dev/null || true
