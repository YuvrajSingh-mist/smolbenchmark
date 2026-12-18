#!/opt/homebrew/bin/bash
# benchmark-pipette-ios-chat.sh
#
# Benchmarks Pipette iOS's in-app OpenAI-compatible chat server (Metal/CPU).
# Port forward via iproxy (usbmux); CPU vs Metal via POST /admin/load
# (n_gpu_layers 0 vs 99) — no UI taps between passes.
#
# Prep:
#   1. Build+install the pipette-clients iOS fork (OpenServer/ + Settings toggle)
#   2. On device: Settings → Debugging → Local OpenAI benchmark server ON
#      (keep app foreground; disable Low Power Mode / idle lock)
#   3. Download a GGUF in Models; note absolute path (Settings → Debugging → Data Root
#      + models/.../blobs/....gguf) or: headlessrun models
#   4. brew install libimobiledevice  # provides iproxy
#
# Usage:
#   bash benchmark-pipette-ios-chat.sh --backend both --model-path /var/mobile/.../model.gguf
#   bash benchmark-pipette-ios-chat.sh --backend cpu --reqs 5
#   bash benchmark-pipette-ios-chat.sh --dry-run

set -euo pipefail

if [ -z "${TMUX:-}" ]; then
    SESSION="pipette-ios-bench"
    SELF="$(realpath "$0")"
    ARGS="$(printf '%q ' "$@")"
    ENV_FWDS=""
    for v in AIPERF_BIN BATTERY_WH MODEL_PATH; do
        [ -n "${!v:-}" ] && ENV_FWDS+="export $v=$(printf '%q' "${!v}"); "
    done
    tmux kill-session -t "$SESSION" 2>/dev/null || true
    tmux new-session -d -s "$SESSION" \
        "/opt/homebrew/bin/bash -c '${ENV_FWDS}/opt/homebrew/bin/bash ${SELF} ${ARGS}; echo; echo === Done — press Enter to exit ===; read'"
    echo "Launched in tmux session '$SESSION'."
    echo "Attach with:  tmux attach -t $SESSION"
    exit 0
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
REPO_VENV_AIPERF="${SMOL_VENV:-$REPO_ROOT/.venv}/bin/aiperf"
[ -x "$REPO_VENV_AIPERF" ] || REPO_VENV_AIPERF="$REPO_ROOT/.venv/bin/aiperf"
[ -x "$REPO_VENV_AIPERF" ] || REPO_VENV_AIPERF="$REPO_ROOT/venv/bin/aiperf"

BACKEND="both"          # cpu | metal | both
MODEL_LABEL="pipette-model"
MODEL_PATH="${MODEL_PATH:-}"
CONTEXT_SIZE=4096
N_UBATCH=512
REQS=10
CONCURRENCY=1
ONLY_COMBO=""
SKIP_SMOKE=0
DRY_RUN=0
RESUME_DIR=""
REQUEST_TIMEOUT=300
COOLDOWN_COMBO=10
COOLDOWN_BACKEND=45
SERVER_STARTUP_TIMEOUT=60

HOST_PORT=8080
DEVICE_PORT=8080
PROMPT_LENGTHS=(128 512)
GEN_LENGTHS=(64 128)

AIPERF_BIN="${AIPERF_BIN:-}"
if [ -z "$AIPERF_BIN" ]; then
    if [ -x "$REPO_VENV_AIPERF" ]; then AIPERF_BIN="$REPO_VENV_AIPERF"
    else AIPERF_BIN="$(which aiperf 2>/dev/null || true)"; fi
fi

while [ $# -gt 0 ]; do
    case "$1" in
        --backend)        case "$2" in cpu|metal|gpu|both) BACKEND="$2" ;; *) echo "bad --backend"; exit 1 ;; esac; shift 2 ;;
        --model)          MODEL_LABEL="$2"; shift 2 ;;
        --model-path)     MODEL_PATH="$2"; shift 2 ;;
        --context-size)   CONTEXT_SIZE="$2"; shift 2 ;;
        --reqs)           REQS="$2"; shift 2 ;;
        --prompt-lengths) PROMPT_LENGTHS=($2); shift 2 ;;
        --gen-lengths)    GEN_LENGTHS=($2); shift 2 ;;
        --only-combo)     ONLY_COMBO="$2"; shift 2 ;;
        --host-port)      HOST_PORT="$2"; shift 2 ;;
        --device-port)    DEVICE_PORT="$2"; shift 2 ;;
        --skip-smoke)     SKIP_SMOKE=1; shift ;;
        --dry-run)        DRY_RUN=1; shift ;;
        --resume)         RESUME_DIR="$2"; shift 2 ;;
        -h|--help)        sed -n '1,40p' "$0"; exit 0 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

[ "$BACKEND" = "gpu" ] && BACKEND="metal"

if [ -n "$RESUME_DIR" ]; then
    BASE_ARTIFACT="$RESUME_DIR"
else
    BASE_ARTIFACT="${SCRIPT_DIR}/artifacts/pipette-ios-chat/$(date +%Y%m%d-%H%M)"
fi

log()  { printf '%s\n' "$*"; }
err()  { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

[ -n "$AIPERF_BIN" ] && [ -x "$AIPERF_BIN" ] || err "aiperf not found (set AIPERF_BIN)"
[ -n "$MODEL_PATH" ] || [ "$DRY_RUN" = "1" ] || err "Pass --model-path <absolute on-device .gguf path>"

echo "=== Pipette iOS OpenAI chat benchmark ==="
echo "Backend:      $BACKEND"
echo "Model path:   ${MODEL_PATH:-"(dry-run)"}"
echo "Model label:  $MODEL_LABEL"
echo "Artifact dir: $BASE_ARTIFACT"
mkdir -p "$BASE_ARTIFACT"
echo "device=ios" > "${BASE_ARTIFACT}/device-info.txt"

ngl_for() {
    case "$1" in
        cpu) echo 0 ;;
        metal) echo 99 ;;
        *) echo 0 ;;
    esac
}

IPROXY_PID=""
start_iproxy() {
    [ "$DRY_RUN" = "1" ] && return 0
    command -v iproxy >/dev/null || err "iproxy not found — brew install libimobiledevice"
    # Kill stale
    pkill -f "iproxy ${HOST_PORT} ${DEVICE_PORT}" 2>/dev/null || true
    iproxy "${HOST_PORT}" "${DEVICE_PORT}" >/tmp/iproxy-pipette.log 2>&1 &
    IPROXY_PID=$!
    log "  iproxy ${HOST_PORT} → device:${DEVICE_PORT} (pid $IPROXY_PID)"
}

stop_iproxy() {
    [ -n "${IPROXY_PID:-}" ] && kill "$IPROXY_PID" 2>/dev/null || true
    pkill -f "iproxy ${HOST_PORT} ${DEVICE_PORT}" 2>/dev/null || true
}

wait_for_server() {
    [ "$DRY_RUN" = "1" ] && return 0
    local url="http://localhost:${HOST_PORT}/healthz"
    log "  Waiting for OpenAI server (Settings → Local OpenAI benchmark server ON)…"
    for i in $(seq 1 "$SERVER_STARTUP_TIMEOUT"); do
        code=$(curl -s "$url" --max-time 2 -o /dev/null -w "%{http_code}" 2>/dev/null || echo 000)
        [ "$code" = "200" ] && { log "  Server up (${i}s)"; return 0; }
        sleep 1
    done
    err "Server did not come up on ${url}. Unlock iPhone, open Pipette, enable Local OpenAI server, keep foreground."
}

admin_load() {
    local ngl="$1"
    [ "$DRY_RUN" = "1" ] && { log "  [DRY] /admin/load n_gpu_layers=$ngl"; return 0; }
    local body
    body=$(printf '{"model_path":"%s","n_gpu_layers":%s,"context_size":%s,"n_ubatch":%s,"model":"%s"}' \
        "$MODEL_PATH" "$ngl" "$CONTEXT_SIZE" "$N_UBATCH" "$MODEL_LABEL")
    log "  /admin/load n_gpu_layers=$ngl (0=CPU, 99=Metal)"
    curl -sS "http://localhost:${HOST_PORT}/admin/load" \
        -H "Content-Type: application/json" \
        -d "$body" --max-time 600 | tee "${BASE_ARTIFACT}/admin_load_ngl${ngl}.json"
    echo
}

SERVER_URL="http://localhost:${HOST_PORT}"

run_combo() {
    local be="$1"; local ct="$2"; local gen="$3"
    local combo_dir="${BASE_ARTIFACT}/${be}/gen${gen}/ctx${ct}"
    mkdir -p "$combo_dir"
    if [ -f "${combo_dir}/profile_export_aiperf.json" ]; then
        log "  [SKIP] ${be} ctx=${ct} gen=${gen}"; return 0
    fi
    if [ "$DRY_RUN" = "1" ]; then
        log "  [DRY] aiperf ${be} ctx=${ct} gen=${gen}"; return 0
    fi
    if [ "$SKIP_SMOKE" = "0" ]; then
        curl -s "${SERVER_URL}/v1/chat/completions" --max-time "$REQUEST_TIMEOUT" \
            -H "Content-Type: application/json" \
            -d "{\"model\":\"${MODEL_LABEL}\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi\"}],\"max_tokens\":8,\"stream\":true}" \
            -o /dev/null -w "  [SMOKE] HTTP %{http_code}\n" || true
    fi
    log "  aiperf ${be} ctx=${ct} gen=${gen} reqs=${REQS}"
    "$AIPERF_BIN" profile \
        --endpoint-type chat \
        --url "$SERVER_URL" \
        --model-names "$MODEL_LABEL" \
        --streaming \
        --prompt-input-tokens-mean "$ct" \
        --prompt-output-tokens-mean "$gen" \
        --request-count "$REQS" \
        --concurrency "$CONCURRENCY" \
        --use-legacy-max-tokens \
        --artifact-dir "$combo_dir" \
        || log "  aiperf failed"
    sleep "$COOLDOWN_COMBO"
}

run_backend() {
    local be="$1"
    local ngl; ngl=$(ngl_for "$be")
    local be_dir="${BASE_ARTIFACT}/${be}"
    mkdir -p "$be_dir"
    log ""; log "── Backend: ${be} (n_gpu_layers=${ngl}) ──"
    admin_load "$ngl"
    for ct in "${PROMPT_LENGTHS[@]}"; do
        for gen in "${GEN_LENGTHS[@]}"; do
            [ -n "$ONLY_COMBO" ] && [ "$ONLY_COMBO" != "${ct}:${gen}" ] && continue
            run_combo "$be" "$ct" "$gen"
        done
    done
    echo "backend=$be" > "${be_dir}/battery.log"
    echo "n_gpu_layers=$ngl" >> "${be_dir}/battery.log"
    echo "note=iOS has no whole-device battery-slope W in this harness yet" >> "${be_dir}/battery.log"
}

trap stop_iproxy EXIT
start_iproxy
wait_for_server

case "$BACKEND" in
    both)
        run_backend cpu
        [ "$DRY_RUN" = "0" ] && { log "  Cooling ${COOLDOWN_BACKEND}s…"; sleep "$COOLDOWN_BACKEND"; }
        run_backend metal
        ;;
    cpu|metal) run_backend "$BACKEND" ;;
esac
trap - EXIT
stop_iproxy

echo; echo "=== Done. Artifacts in ${BASE_ARTIFACT} ==="
EG_REPORT="$(cd "${SCRIPT_DIR}/../.." && pwd)/benchmark-tablets/generate_edge_gallery_report.py"
if [ -f "$EG_REPORT" ]; then
    python3 "$EG_REPORT" "$BASE_ARTIFACT" "$BASE_ARTIFACT/REPORT.md" 2>/dev/null \
        && echo "    REPORT.md written" || true
fi
