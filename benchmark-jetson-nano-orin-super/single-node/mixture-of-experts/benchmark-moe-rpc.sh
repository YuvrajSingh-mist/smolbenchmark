#!/bin/bash
# benchmark-moe-rpc.sh — 3-node llama.cpp RPC cluster benchmark for MoE models
# that don't fit on a single Jetson Orin Nano Super 8GB.
#
# Head node (this box) pools memory with two RPC workers (jetson2, jetson3) over
# the network via llama.cpp's --rpc backend. Per model: ONE server launch → smoke
# → aiperf sweep. Sweeps: prompt in {128,512,1024,2048} × gen in {64,128,256}.
# Key metric: output tok/J (output tokens per joule), from aiperf + tegrastats.
#
# Usage:
#   bash benchmark-moe-rpc.sh --power-mode 1          # 25W — recommended
#   bash benchmark-moe-rpc.sh --power-mode 1 --only gpt-oss
#   bash benchmark-moe-rpc.sh --reqs 5
#   bash benchmark-moe-rpc.sh --skip-smoke
#   bash benchmark-moe-rpc.sh --dry-run
#   bash benchmark-moe-rpc.sh --resume DIR --power-mode 1
#
# NOTE: llama.cpp must be built with -DGGML_RPC=ON -DGGML_CUDA=ON on THIS node
# (llama-server) and on jetson2 + jetson3 (rpc-server only). Each cluster model
# is ~12-20GB — too big to keep all resident at once on top of the rest of the
# repo's artifacts, so they are downloaded just-in-time and deleted after their
# sweep. Without --power-mode, the default 4-mode power sweep will re-download
# every cluster model once per mode (~4x bandwidth) — pass --power-mode explicitly
# to avoid that.

set -euo pipefail

# Pip installs user-local binaries here; add unconditionally so all sub-shells see it
export PATH="$HOME/.local/bin:$PATH"

# ── Ensure tmux is installed ──────────────────────────────────────────────────
if ! command -v tmux &>/dev/null; then
    echo "tmux not found — installing..."
    sudo apt-get update -qq && sudo apt-get install -y tmux
fi

# ── Ensure Hugging Face CLI is installed ──────────────────────────────────────
if ! command -v hf &>/dev/null; then
    echo "Hugging Face CLI (hf) not found — installing..."

    if command -v apt-get &>/dev/null; then
        echo "Attempting system package install..."
        sudo apt-get update -qq && sudo apt-get install -y python3-huggingface-hub 2>/dev/null || true
        export PATH="$HOME/.local/bin:$PATH"
    fi

    if ! command -v hf &>/dev/null; then
        echo "System package not available, using pip..."
        if command -v pip3 &>/dev/null; then
            PIP_CMD="pip3"
        elif command -v pip &>/dev/null; then
            PIP_CMD="pip"
        else
            echo "ERROR: Neither pip3 nor pip found. Install with:"
            echo "  sudo apt-get install -y python3-pip"
            exit 1
        fi
        $PIP_CMD install --break-system-packages -U "huggingface_hub[cli]" || \
        $PIP_CMD install --user -U "huggingface_hub[cli]"
        export PATH="$HOME/.local/bin:$PATH"
    fi

    if ! command -v hf &>/dev/null; then
        echo "ERROR: hf command still not available after install attempts."
        echo "Try manually: pip3 install --break-system-packages 'huggingface_hub[cli]'"
        exit 1
    fi
    echo "Hugging Face CLI installed successfully."
fi

# ── Auto-relaunch inside tmux if not already there ────────────────────────────
if [ -z "${TMUX:-}" ]; then
    SESSION="moe-rpc-bench"
    tmux kill-session -t "$SESSION" 2>/dev/null || true
    tmux new-session -d -s "$SESSION" \
        "bash $(realpath "$0") $(printf '%q ' "$@"); echo 'Done — press Enter to exit'; read"
    echo "Launched in tmux session '$SESSION'"
    echo "Attach with:  tmux attach -t $SESSION"
    exit 0
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── Config ────────────────────────────────────────────────────────────────────
REQS=20
ONLY_MODEL=""
SKIP_SMOKE=0
DRY_RUN=0
RESUME_DIR=""
POWER_MODE=0
POWER_MODE_NAME="15w"
POWER_MODE_EXPLICIT=0
CONCURRENCY=1
SLICE_DURATION=30
RANDOM_SEED=42
REQUEST_TIMEOUT=180
COOLDOWN_COMBO=10
COOLDOWN_MODEL=30
SERVER_STARTUP_TIMEOUT=300

PROMPT_LENGTHS=(128 512 1024 2048)
GEN_LENGTHS=(64 128 256)
CONTEXT_SIZE=2560   # max_prompt(2048) + max_gen(256) = 2304, padded to 2560

LLAMACPP_BIN="${LLAMACPP_BIN:-$HOME/llama.cpp/build/bin/llama-server}"
LLAMACPP_PORT=8080

# ── RPC cluster config ────────────────────────────────────────────────────────
# ssh aliases below must exist in ~/.ssh/config and be reachable key-auth, no password.
RPC_WORKER_HOSTS=(jetson2 jetson3)
RPC_WORKER_ADDRS=("10.10.1.2:50052" "10.10.1.3:50052")
RPC_SERVER_BIN="$HOME/llama.cpp/build/bin/ggml-rpc-server"   # same path expected on all 3 nodes
RPC_GGUF_DIR="$HOME/cluster-gguf-models"                # JIT scratch dir, cleaned per combo
RPC_ENDPOINTS=$(IFS=,; echo "${RPC_WORKER_ADDRS[*]}")

TEGRA_PIDFILE="/tmp/moe_bench_tegrastats.pid"
COMBO_TEGRA_PIDFILE="/tmp/moe_bench_combo_tegrastats.pid"
SERVER_PIDFILE="/tmp/moe_bench_server.pid"

# ── Cluster MoE model table: name|quant|hf_repo|hf_file|tokenizer|ctx_size ────
# Downloaded just-in-time — NOT bulk pre-fetched, since the whole set doesn't
# fit resident on disk alongside everything else on the head node.
declare -a CLUSTER_MODELS=(
    "gpt-oss-20b|Q4_K_M|unsloth/gpt-oss-20b-GGUF|gpt-oss-20b-Q4_K_M.gguf|openai/gpt-oss-20b|2560"
    "qwen3-30b-a3b|Q4_K_M|bartowski/Qwen_Qwen3-30B-A3B-GGUF|Qwen_Qwen3-30B-A3B-Q4_K_M.gguf|Qwen/Qwen3-30B-A3B|2560"
    "granite4-32b-a9b|Q4_K_M|bartowski/ibm-granite_granite-4.0-h-small-GGUF|ibm-granite_granite-4.0-h-small-Q4_K_M.gguf|ibm-granite/granite-4.0-h-small|2560"
)

# ── Argument parsing ──────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --reqs)        REQS="$2";         shift 2 ;;
        --only)        ONLY_MODEL="$2";   shift 2 ;;
        --skip-smoke)  SKIP_SMOKE=1;      shift ;;
        --dry-run)     DRY_RUN=1;         shift ;;
        --resume)      RESUME_DIR="$2";   shift 2 ;;
        --maxn)        POWER_MODE=2; POWER_MODE_NAME="maxn"; POWER_MODE_EXPLICIT=1; shift ;;
        --power-mode)  POWER_MODE="$2"; POWER_MODE_EXPLICIT=1
                       case "$POWER_MODE" in
                           0) POWER_MODE_NAME="15w"  ;;
                           1) POWER_MODE_NAME="25w"  ;;
                           2) POWER_MODE_NAME="maxn" ;;
                           3) POWER_MODE_NAME="7w"   ;;
                           *) POWER_MODE_NAME="pwr${POWER_MODE}" ;;
                       esac
                       shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

# ── Sweep setup ───────────────────────────────────────────────────────────────
SWEEP_DATE=$(date +%Y%m%d-%H%M)
if [ -n "$RESUME_DIR" ] || [ "$POWER_MODE_EXPLICIT" = 1 ]; then
    SWEEP_MODES=("$POWER_MODE")
    SWEEP_NAMES=("$POWER_MODE_NAME")
else
    SWEEP_MODES=(2 1 0 3)
    SWEEP_NAMES=(maxn 25w 15w 7w)
    echo "  [WARN] No --power-mode given — defaulting to a 4-mode sweep. Each cluster"
    echo "         model is deleted after its sweep, so this re-downloads all 3 models"
    echo "         once per mode (~4x, up to ~200GB total). Pass --power-mode to avoid this."
fi
# BASE_ARTIFACT and TIMING_LOG are resolved per-mode inside the sweep loop

# ── Helpers ───────────────────────────────────────────────────────────────────
banner() { echo ""; echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"; echo "  $*"; echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"; }
log()    { echo "  [$(date +%H:%M:%S)] $*"; }

stop_tegrastats() {
    [ -f "$TEGRA_PIDFILE" ] && sudo kill "$(cat "$TEGRA_PIDFILE")" 2>/dev/null || true
    rm -f "$TEGRA_PIDFILE"
    [ -f "$COMBO_TEGRA_PIDFILE" ] && sudo kill "$(cat "$COMBO_TEGRA_PIDFILE")" 2>/dev/null || true
    rm -f "$COMBO_TEGRA_PIDFILE"
    sudo pkill -f "tegrastats" 2>/dev/null || true
}

# Per-combo tegrastats: each aiperf run gets its own tegrastats.log in its artifact dir.
# This makes resume safe — done combos keep their power data, new combos get fresh captures.
start_combo_tegrastats() {
    local artifact_dir="$1"
    [ -f "$COMBO_TEGRA_PIDFILE" ] && sudo kill "$(cat "$COMBO_TEGRA_PIDFILE")" 2>/dev/null || true
    rm -f "$COMBO_TEGRA_PIDFILE"
    [ "$DRY_RUN" = 1 ] && return
    sudo tegrastats --interval 500 --logfile "$artifact_dir/tegrastats.log" &
    echo $! > "$COMBO_TEGRA_PIDFILE"
}

stop_combo_tegrastats() {
    [ -f "$COMBO_TEGRA_PIDFILE" ] && sudo kill "$(cat "$COMBO_TEGRA_PIDFILE")" 2>/dev/null || true
    rm -f "$COMBO_TEGRA_PIDFILE"
}

# Snapshot RSS (VmRSS) of llama-server on the head node and rpc-server on each RPC
# worker. Appends to <artifact_dir>/rss.log. Cheap point-in-time read via /proc,
# called once before and once after each aiperf run rather than backgrounded.
sample_rss_snapshot() {
    local artifact_dir="$1" label="$2"
    [ "$DRY_RUN" = 1 ] && return
    {
        echo "=== $label $(date '+%Y-%m-%d %H:%M:%S') ==="
        if [ -f "$SERVER_PIDFILE" ] && kill -0 "$(cat "$SERVER_PIDFILE" 2>/dev/null)" 2>/dev/null; then
            local rss_kb
            rss_kb=$(awk '/VmRSS/{print $2}' "/proc/$(cat "$SERVER_PIDFILE")/status" 2>/dev/null || echo "?")
            printf "  head (%s): %s kB\n" "$(hostname)" "$rss_kb"
        fi
        for host in "${RPC_WORKER_HOSTS[@]}"; do
            local worker_rss
            worker_rss=$(ssh -o ConnectTimeout=5 "$host" \
                "pid=\$(pgrep -f rpc-server | head -1); [ -n \"\$pid\" ] && awk '/VmRSS/{print \$2}' /proc/\$pid/status || echo '?'" \
                2>/dev/null)
            printf "  %s: %s kB\n" "$host" "${worker_rss:-?}"
        done
    } >> "$artifact_dir/rss.log"
}

kill_llamacpp() {
    if [ -f "$SERVER_PIDFILE" ]; then
        kill "$(cat "$SERVER_PIDFILE")" 2>/dev/null || true
        rm -f "$SERVER_PIDFILE"
    fi
    pkill -f "llama-server.*$LLAMACPP_PORT" 2>/dev/null || true
    # Jetson unified memory doesn't release instantly
    sleep 12
    echo 1 | sudo tee /proc/sys/vm/compact_memory > /dev/null 2>&1 || true
    sleep 2
}

ensure_llamacpp_alive() {
    local model_path="$1" ctx_size="$2" srv_log="$3"
    local code
    code=$(curl -s "http://localhost:$LLAMACPP_PORT/v1/models" --max-time 3 \
           -o /dev/null -w "%{http_code}" 2>/dev/null || true)
    [ "$code" = "200" ] && return 0

    log "  [!] llama-server not responding (HTTP $code) — restarting..."
    kill_llamacpp
    echo 1 | sudo tee /proc/sys/vm/compact_memory > /dev/null 2>&1 || true
    sleep 3
    "$LLAMACPP_BIN" -m "$model_path" --host 0.0.0.0 --port "$LLAMACPP_PORT" \
        --rpc "$RPC_ENDPOINTS" \
        -ngl 99 --parallel 1 -c "$ctx_size" \
        --no-cache-prompt --cache-ram 0 \
        >> "$srv_log" 2>&1 &
    echo $! > "$SERVER_PIDFILE"
    local elapsed=0
    while [ "$elapsed" -lt "$SERVER_STARTUP_TIMEOUT" ]; do
        sleep 2; elapsed=$((elapsed + 2))
        ! kill -0 "$(cat "$SERVER_PIDFILE" 2>/dev/null)" 2>/dev/null && \
            log "  [RESTART FAIL] server died" && return 1
        code=$(curl -s "http://localhost:$LLAMACPP_PORT/v1/models" --max-time 3 \
               -o /dev/null -w "%{http_code}" 2>/dev/null || true)
        [ "$code" = "200" ] && log "  [RESTART OK] t=${elapsed}s" && return 0
    done
    log "  [RESTART FAIL] timed out after ${SERVER_STARTUP_TIMEOUT}s"; return 1
}

# ── RPC cluster: worker lifecycle (jetson2, jetson3) ─────────────────────────
check_tcp() { timeout 2 bash -c "echo >/dev/tcp/${1}/${2}" 2>/dev/null; }

start_rpc_workers() {
    banner "Starting RPC workers"
    for idx in "${!RPC_WORKER_HOSTS[@]}"; do
        local host="${RPC_WORKER_HOSTS[$idx]}" addr="${RPC_WORKER_ADDRS[$idx]}"
        local ip="${addr%:*}" port="${addr#*:}"
        log "  [$host] stopping stale rpc-server (if any)..."
        ssh -o ConnectTimeout=5 "$host" "pkill -f rpc-server 2>/dev/null; sleep 1" || true
        log "  [$host] launching rpc-server on $addr..."
        ssh -o ConnectTimeout=5 "$host" \
            "nohup $RPC_SERVER_BIN --host $ip -p $port >/tmp/rpc-server.log 2>&1 & disown; sleep 1; pgrep -f rpc-server >/dev/null" \
            || { log "  [FAIL] Could not launch rpc-server on $host (is llama.cpp built with -DGGML_RPC=ON there?)"; return 1; }
        local elapsed=0
        while [ "$elapsed" -lt 30 ]; do
            check_tcp "$ip" "$port" && { log "  [OK] $host:$port listening"; break; }
            sleep 2; elapsed=$((elapsed + 2))
        done
        [ "$elapsed" -ge 30 ] && { log "  [FAIL] $host:$port never came up"; return 1; }
    done
    return 0
}

stop_rpc_workers() {
    for host in "${RPC_WORKER_HOSTS[@]}"; do
        ssh -o ConnectTimeout=5 "$host" "pkill -f rpc-server 2>/dev/null" || true
    done
}

# Keep worker power/clock state in sync with the head node's current sweep mode,
# so cluster thermal/power numbers aren't confounded by mismatched nvpmodel settings.
sync_worker_power_mode() {
    for host in "${RPC_WORKER_HOSTS[@]}"; do
        ssh -o ConnectTimeout=5 "$host" \
            "echo yes | sudo nvpmodel -m $POWER_MODE >/dev/null 2>&1; sudo jetson_clocks >/dev/null 2>&1" \
            || log "  [!] Could not sync power mode $POWER_MODE on $host"
    done
}

# ── Smoke test ─────────────────────────────────────────────────────────────────
smoke_test() {
    local url="$1" model_tag="$2"
    log "  ── Smoke ─────────────────────────────────────────────"
    local pass=1
    for tok_count in 32 256 512; do
        log "  Sending ~${tok_count}-tok prompt..."
        # Use Python's json.dumps to guarantee valid JSON — bash string interpolation
        # is not safe for JSON construction (special chars, newlines, quotes in content).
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

# ── Parse cluster model table ─────────────────────────────────────────────────
declare -a CLUSTER_MODEL_NAMES CLUSTER_MODEL_QUANTS CLUSTER_HF_REPOS CLUSTER_HF_FILES CLUSTER_MODEL_TOKENIZERS CLUSTER_MODEL_CTX_SIZES

for entry in "${CLUSTER_MODELS[@]}"; do
    IFS='|' read -r n q repo file t c <<< "$entry"
    CLUSTER_MODEL_NAMES+=("$n")
    CLUSTER_MODEL_QUANTS+=("$q")
    CLUSTER_HF_REPOS+=("$repo")
    CLUSTER_HF_FILES+=("$file")
    CLUSTER_MODEL_TOKENIZERS+=("$t")
    CLUSTER_MODEL_CTX_SIZES+=("${c:-$CONTEXT_SIZE}")
done

# ── Print config banner ───────────────────────────────────────────────────────
banner "MoE RPC Cluster Benchmark  |  3× Jetson Orin Nano Super 8GB"
echo "  Date      : $(date --iso-8601=seconds)"
echo "  Head      : $(hostname)"
echo "  Workers   : ${RPC_WORKER_HOSTS[*]}"
echo "  Requests  : $REQS per run"
echo "  Prompts   : ${PROMPT_LENGTHS[*]}"
echo "  Gen lens  : ${GEN_LENGTHS[*]}"
if [ "${#SWEEP_MODES[@]}" -gt 1 ]; then
    echo "  Power     : sweep ${SWEEP_NAMES[*]}"
else
    echo "  Power     : mode ${SWEEP_MODES[0]} (${SWEEP_NAMES[0]})"
fi
[ -n "$ONLY_MODEL" ] && echo "  Filter    : $ONLY_MODEL"
[ "$DRY_RUN"   = 1 ] && echo "  Mode      : DRY RUN"
[ -n "$RESUME_DIR" ] && echo "  Mode      : RESUME ($RESUME_DIR)"

# ── Initial cleanup (once) ────────────────────────────────────────────────────
banner "Cleanup"
pkill -f "llama-server.*$LLAMACPP_PORT" 2>/dev/null && log "killed llama-server" || true
sudo pkill -f "tegrastats" 2>/dev/null && log "killed tegrastats" || true
rm -f "$TEGRA_PIDFILE" "$SERVER_PIDFILE"
sleep 2
echo 1 | sudo tee /proc/sys/vm/compact_memory > /dev/null 2>&1 || true
CMA_FREE_KB=$(awk '/CmaFree/{print $2}' /proc/meminfo 2>/dev/null || echo 0)
log "CMA free: $(( CMA_FREE_KB / 1024 )) MiB"

# ── Activate aiperf venv (once) ──────────────────────────────────────────────
source "$HOME/venv/bin/activate" 2>/dev/null || \
source "$HOME/aiperf-env/bin/activate" 2>/dev/null || \
{ echo "ERROR: no aiperf venv found (~venv or ~aiperf-env)"; exit 1; }

declare -a SKIPPED_MODELS BENCH_MODELS

# ══════════════════════════════════════════════════════════════════════════════
# RPC cluster run (head=this node, workers=jetson2 jetson3)
# ══════════════════════════════════════════════════════════════════════════════
run_moe_cluster() {
    banner "MoE cluster: head=$(hostname), workers=${RPC_WORKER_HOSTS[*]}"
    [ -f "$LLAMACPP_BIN" ] || { log "[ABORT] llama-server not found: $LLAMACPP_BIN (build with -DGGML_RPC=ON -DGGML_CUDA=ON)"; return; }

    mkdir -p "$RPC_GGUF_DIR"
    start_rpc_workers || { log "[ABORT] RPC workers failed to start"; return; }
    sync_worker_power_mode

    for i in "${!CLUSTER_MODEL_NAMES[@]}"; do
        local MODEL_NAME="${CLUSTER_MODEL_NAMES[$i]}"
        local MODEL_QUANT="${CLUSTER_MODEL_QUANTS[$i]}"
        local HF_REPO="${CLUSTER_HF_REPOS[$i]}"
        local HF_FILE="${CLUSTER_HF_FILES[$i]}"
        local MODEL_TOKENIZER="${CLUSTER_MODEL_TOKENIZERS[$i]}"
        local MODEL_CTX_SIZE="${CLUSTER_MODEL_CTX_SIZES[$i]}"
        local COMBO_NAME="${MODEL_NAME}-${MODEL_QUANT}"
        local MODEL_PATH="$RPC_GGUF_DIR/${COMBO_NAME}.gguf"

        [[ -n "$ONLY_MODEL" && "${MODEL_NAME,,}" != *"${ONLY_MODEL,,}"* ]] && continue
        [ "$DRY_RUN" = 1 ] && { log "[DRY RUN] $COMBO_NAME  ($HF_REPO/$HF_FILE)"; continue; }

        # Resume: skip if all combos already done
        local missing=0
        for G in "${GEN_LENGTHS[@]}"; do
            for P in "${PROMPT_LENGTHS[@]}"; do
                [ ! -f "$BASE_ARTIFACT/llamacpp-rpc/$COMBO_NAME/gen${G}/ctx${P}/profile_export_aiperf.json" ] && \
                    missing=$((missing + 1))
            done
        done
        if [ "$missing" = 0 ]; then
            log "  [RESUME SKIP] $COMBO_NAME — all combos done"
            BENCH_MODELS+=("llamacpp-rpc:$i")
            continue
        fi

        echo ""
        echo "  ┌─────────────────────────────────────────────────────┐"
        printf "  │  %-52s│\n" "$COMBO_NAME"
        printf "  │  workers=%-43s│\n" "${RPC_WORKER_HOSTS[*]}"
        echo "  └─────────────────────────────────────────────────────┘"

        log "  Downloading $HF_FILE from $HF_REPO (JIT — deleted after this combo)..."
        if ! hf download "$HF_REPO" "$HF_FILE" --local-dir "$RPC_GGUF_DIR"; then
            log "  [SKIP] download failed: $HF_REPO/$HF_FILE"
            SKIPPED_MODELS+=("$COMBO_NAME (download failed)")
            continue
        fi
        mv "$RPC_GGUF_DIR/$HF_FILE" "$MODEL_PATH"

        local SERVER_LOG="$BASE_ARTIFACT/llamacpp-rpc/${COMBO_NAME}-server.log"
        mkdir -p "$(dirname "$SERVER_LOG")"
        log "Launching llama-server on :$LLAMACPP_PORT  --rpc $RPC_ENDPOINTS ..."
        "$LLAMACPP_BIN" -m "$MODEL_PATH" \
            --host 0.0.0.0 --port "$LLAMACPP_PORT" \
            --rpc "$RPC_ENDPOINTS" \
            -ngl 99 --parallel 1 -c "$MODEL_CTX_SIZE" \
            --no-cache-prompt --cache-ram 0 \
            > "$SERVER_LOG" 2>&1 &
        echo $! > "$SERVER_PIDFILE"
        log "  PID: $(cat "$SERVER_PIDFILE")"

        local READY=0 ELAPSED=0
        while [ "$ELAPSED" -lt "$SERVER_STARTUP_TIMEOUT" ]; do
            sleep 3; ELAPSED=$((ELAPSED + 3))
            if ! kill -0 "$(cat "$SERVER_PIDFILE" 2>/dev/null)" 2>/dev/null; then
                log "  [!] Server died at t=${ELAPSED}s (OOM across cluster?)"
                grep -E "error|OOM|failed|CUDA|RPC" "$SERVER_LOG" | tail -8 | sed 's/^/      /'
                kill_llamacpp; break
            fi
            local CODE
            CODE=$(curl -s "http://localhost:$LLAMACPP_PORT/v1/models" --max-time 3 \
                   -o /dev/null -w "%{http_code}" 2>/dev/null || true)
            if   [ "$CODE" = "200" ]; then READY=1; log "  [OK] HTTP 200 at t=${ELAPSED}s"; break
            elif [ "$CODE" = "503" ]; then log "  t=${ELAPSED}s: loading weights across cluster..."
            else                           log "  t=${ELAPSED}s: HTTP $CODE"; fi
        done

        if [ "$READY" = 0 ]; then
            log "  [FAIL] $COMBO_NAME — server did not start"
            SKIPPED_MODELS+=("$COMBO_NAME (server failed)")
            kill_llamacpp; rm -f "$MODEL_PATH"; continue
        fi

        if [ "$SKIP_SMOKE" = 1 ]; then
            log "  [SMOKE SKIP]"
        else
            if ! smoke_test "http://localhost:$LLAMACPP_PORT" "$MODEL_NAME"; then
                log "  [SMOKE FAIL] $COMBO_NAME — skipping"
                SKIPPED_MODELS+=("$COMBO_NAME (smoke failed)")
                kill_llamacpp; rm -f "$MODEL_PATH"; continue
            fi
            log "  [SMOKE PASS]"
        fi

        BENCH_MODELS+=("llamacpp-rpc:$i")

        local RUN_NUM=0
        local TOTAL_RUNS=$(( ${#GEN_LENGTHS[@]} * ${#PROMPT_LENGTHS[@]} ))
        for GEN in "${GEN_LENGTHS[@]}"; do
            for CTX in "${PROMPT_LENGTHS[@]}"; do
                RUN_NUM=$((RUN_NUM + 1))
                local ARTIFACT_DIR="$BASE_ARTIFACT/llamacpp-rpc/$COMBO_NAME/gen${GEN}/ctx${CTX}"
                mkdir -p "$ARTIFACT_DIR"
                [ -f "$ARTIFACT_DIR/profile_export_aiperf.json" ] && \
                    { log "  [$RUN_NUM/$TOTAL_RUNS] prompt=$CTX gen=$GEN  [RESUME SKIP]"; continue; }
                log "  [$RUN_NUM/$TOTAL_RUNS] prompt=$CTX  gen=$GEN  reqs=$REQS"
                if ! ensure_llamacpp_alive "$MODEL_PATH" "$MODEL_CTX_SIZE" "$SERVER_LOG"; then
                    log "  [ABORT] Cannot recover server"
                    SKIPPED_MODELS+=("$COMBO_NAME (server unrecoverable at gen=$GEN ctx=$CTX)")
                    stop_combo_tegrastats
                    break 2
                fi
                printf '{"model":"%s","quant":"%s","backend":"llamacpp-rpc","gen":%d,"ctx":%d}\n' \
                    "$MODEL_NAME" "$MODEL_QUANT" "$GEN" "$CTX" > "$ARTIFACT_DIR/combo_info.json"
                start_combo_tegrastats "$ARTIFACT_DIR"
                sample_rss_snapshot "$ARTIFACT_DIR" "pre-aiperf"
                aiperf profile \
                    --model                         "$MODEL_NAME" \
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
                sample_rss_snapshot "$ARTIFACT_DIR" "post-aiperf"
                stop_combo_tegrastats
                [ "$RUN_NUM" -lt "$TOTAL_RUNS" ] && { log "  Cooldown ${COOLDOWN_COMBO}s..."; sleep "$COOLDOWN_COMBO"; }
            done
        done

        kill_llamacpp
        rm -f "$MODEL_PATH"
        log "  [CLEANUP] Deleted $MODEL_PATH"
        log "Cooling ${COOLDOWN_MODEL}s..."
        sleep "$COOLDOWN_MODEL"
    done

    stop_rpc_workers
}

# ══════════════════════════════════════════════════════════════════════════════
# POWER MODE SWEEP: MAXN → 25W → 15W → 7W
# ══════════════════════════════════════════════════════════════════════════════
for _sweep_idx in "${!SWEEP_MODES[@]}"; do
    POWER_MODE="${SWEEP_MODES[$_sweep_idx]}"
    POWER_MODE_NAME="${SWEEP_NAMES[$_sweep_idx]}"

    if [ -n "$RESUME_DIR" ]; then
        BASE_ARTIFACT="$RESUME_DIR"
    else
        BASE_ARTIFACT="$HOME/Desktop/benchmark/smolbenchmark/benchmark-jetson-nano-orin-super/multi-node/mixture-of-experts/artifacts/blog-all-${SWEEP_DATE}-${POWER_MODE_NAME}"
    fi
    TIMING_LOG="$BASE_ARTIFACT/model_timing.log"
    mkdir -p "$BASE_ARTIFACT"

    SKIPPED_MODELS=()
    BENCH_MODELS=()

    banner "Power mode $(( _sweep_idx + 1 ))/${#SWEEP_MODES[@]}: $POWER_MODE_NAME  →  $BASE_ARTIFACT"

    # ── Power mode + clock lock ───────────────────────────────────────────────
    if [ "$DRY_RUN" = 0 ]; then
        log "Setting nvpmodel -m $POWER_MODE ($POWER_MODE_NAME)..."
        current_mode_id=$(sudo nvpmodel -q 2>/dev/null | awk 'NR==2{print $1}' || echo "-1")
        if [ "$current_mode_id" = "$POWER_MODE" ]; then
            log "Already at mode $POWER_MODE ($POWER_MODE_NAME) — skipping nvpmodel"
        else
            nvp_out=$(echo "yes" | sudo nvpmodel -m "$POWER_MODE" 2>&1) && true || true
            log "nvpmodel: $(echo "$nvp_out" | tr '\n' ' ')"
            sleep 1
        fi
        active_mode=$(sudo nvpmodel -q 2>/dev/null | head -1 || echo "unknown")
        log "Active power mode: $active_mode"
        if ! echo "$active_mode" | grep -qi "${POWER_MODE_NAME}"; then
            log "ERROR: active mode ($active_mode) does not match requested $POWER_MODE_NAME."
            log "  The device may still need a reboot. Run:"
            log "    echo yes | sudo nvpmodel -m $POWER_MODE && sudo reboot"
            log "  Then re-run with:  bash benchmark-moe-rpc.sh --power-mode $POWER_MODE"
            stop_combo_tegrastats; exit 1
        fi
        log "Power mode verified OK: $active_mode"
        sudo jetson_clocks       2>/dev/null && log "jetson_clocks OK"       || log "jetson_clocks not available"
        sudo jetson_clocks --fan 2>/dev/null && log "jetson_clocks --fan OK" || log "fan control not available"
    fi

    # ── Run cluster benchmark ─────────────────────────────────────────────────
    banner "Running MoE cluster benchmarks (power=$POWER_MODE_NAME)"
    run_moe_cluster

    stop_combo_tegrastats  # safety: ensure no combo tegrastats left running
    stop_rpc_workers       # safety: ensure no stray rpc-server processes

    if [ "$DRY_RUN" = 1 ]; then
        banner "Dry run complete ($POWER_MODE_NAME)"; continue
    fi
    if [ "${#BENCH_MODELS[@]}" = 0 ]; then
        echo "  No models benchmarked for $POWER_MODE_NAME."; continue
    fi

    # ── Generate report.md ────────────────────────────────────────────────────
    banner "Generating report.md ($POWER_MODE_NAME)"

    SKIPPED_STR=""
    for s in "${SKIPPED_MODELS[@]}"; do SKIPPED_STR="${SKIPPED_STR}${s}||"; done

    python3 "$SCRIPT_DIR/generate_rpc_report.py" "$BASE_ARTIFACT" "$SKIPPED_STR"

    banner "Done — $POWER_MODE_NAME"
    echo "  Artifacts : $BASE_ARTIFACT"
    echo "  Report    : $BASE_ARTIFACT/report.md"
    echo ""
done

deactivate 2>/dev/null || true

banner "All power modes complete"
echo "  Modes     : ${SWEEP_NAMES[*]}"
echo ""
echo "  Dashboard (optional):"
echo "    source ~/venv/bin/activate"
echo "    AIPERF_DASHBOARD_HOST=0.0.0.0 aiperf plot <artifact_dir> --dashboard --port 8050"
echo ""
