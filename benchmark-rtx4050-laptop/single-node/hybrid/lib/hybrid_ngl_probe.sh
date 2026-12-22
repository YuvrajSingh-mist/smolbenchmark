#!/usr/bin/env bash
# Find unified hybrid -ngl / num_gpu for RTX 4050: one N for all hybrid MoE models;
# per model N_fair = min(max_llamacpp, max_ollama); unified = min(N_fair) across models.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/lib/common.sh"
# shellcheck source=../engines/llamacpp.sh
source "$SCRIPT_DIR/engines/llamacpp.sh"
# shellcheck source=../engines/ollama.sh
source "$SCRIPT_DIR/engines/ollama.sh"

LLAMACPP_BIN="${LLAMACPP_BIN:-$HOME/llama.cpp/build/bin/llama-server}"
LLAMACPP_PORT=8080
OLLAMA_PORT=11434
SERVER_PIDFILE="/tmp/hybrid_ngl_probe_llama.pid"
SERVER_STARTUP_TIMEOUT=300
GGUF_DIR="${GGUF_DIR:-$HOME/gguf-models}"
CTX=32768

HYBRID_PROBE_ORDER=(32 30 28 26 24 22 20 18 16 14 12 10 8 6 4 2 0)
NAMES=(lfm2.5-8b-a1b mellum2.1-12b-a2.5b gemma-4-12b-it ministral-3-14b-instruct-2512 ling-mini-2.0 gpt-oss-20b)

gguf_path() {
    case "$1" in
        lfm2.5-8b-a1b) echo "$GGUF_DIR/LFM2.5-8B-A1B-Q4_K_M.gguf" ;;
        mellum2.1-12b-a2.5b) echo "$GGUF_DIR/Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf" ;;
        gemma-4-12b-it) echo "$GGUF_DIR/gemma-4-12b-it-Q4_K_M.gguf" ;;
        ministral-3-14b-instruct-2512) echo "$GGUF_DIR/Ministral-3-14B-Instruct-2512-Q4_K_M.gguf" ;;
        ling-mini-2.0) echo "$GGUF_DIR/Ling-mini-2.0-Q4_K_M.gguf" ;;
        gpt-oss-20b) echo "$GGUF_DIR/gpt-oss-20b-Q4_K_M.gguf" ;;
        *) return 1 ;;
    esac
}

llama_model_id() {
    curl -sf "http://localhost:$LLAMACPP_PORT/v1/models" | python3 -c "
import json,sys
d=json.load(sys.stdin)
ids=[m['id'] for m in d.get('data',[])]
print(ids[0] if ids else '')
" 2>/dev/null || true
}

try_llamacpp() {
    local name="$1" ngl="$2" path
    path=$(gguf_path "$name")
    [ -f "$path" ] || { log "missing $path"; return 1; }
    kill_llamacpp
    local log="/tmp/hybrid_probe_${name}_llama_ngl${ngl}.log"
    : > "$log"
    launch_llamacpp "$path" "$CTX" "$ngl" "$log" "$name"
    ensure_llamacpp_alive "$path" "$CTX" "$ngl" "$log" "$name" || return 1
    local mid; mid=$(llama_model_id)
    [ -n "$mid" ] || return 1
    smoke_test "$LLAMACPP_PORT" "$mid" || return 1
    kill_llamacpp
    sleep 2
    return 0
}

try_ollama() {
    local name="$1" ngl="$2" path
    path=$(gguf_path "$name")
    ensure_ollama_running || return 1
    local tag
    tag=$(import_ollama_model "$name" "$path" "$CTX" "$ngl") || return 1
    smoke_test "$OLLAMA_PORT" "$tag" || { ollama rm "local-${name}" 2>/dev/null || true; return 1; }
    curl -s "http://localhost:$OLLAMA_PORT/api/generate" -d "{\"model\":\"$tag\",\"keep_alive\":0}" >/dev/null 2>&1 || true
    ollama rm "local-${name}" 2>/dev/null || true
    sleep 2
    return 0
}

max_ngl() {
    local backend="$1" name="$2" n
    for n in "${HYBRID_PROBE_ORDER[@]}"; do
        if [ "$backend" = llamacpp ]; then
            try_llamacpp "$name" "$n" && { echo "$n"; return; }
        else
            try_ollama "$name" "$n" && { echo "$n"; return; }
        fi
        log "  FAIL $backend $name ngl=$n"
    done
    echo 0
}

banner "Hybrid -ngl probe (ctx=$CTX, same N policy for all models)"
fair_min=99
for name in "${NAMES[@]}"; do
    log "Probing $name ..."
    # log() is stdout — capture only the numeric line max_ngl echoes last
    ml=$(max_ngl llamacpp "$name" | tail -1)
    log "  llama max=$ml; probing ollama..."
    mo=$(max_ngl ollama "$name" | tail -1)
    ml=${ml//[!0-9]/}; mo=${mo//[!0-9]/}
    ml=${ml:-0}; mo=${mo:-0}
    f=$(( ml < mo ? ml : mo ))
    if [ "$f" -lt "$fair_min" ]; then fair_min=$f; fi
    printf 'MODEL %s  llamacpp_max=%s  ollama_max=%s  fair=%s\n' "$name" "$ml" "$mo" "$f"
done
unified=$fair_min
[ "$unified" -eq 99 ] && unified=0
echo ""
echo "UNIFIED_HYBRID_NGL=$unified"