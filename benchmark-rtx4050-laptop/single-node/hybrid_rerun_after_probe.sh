#!/usr/bin/env bash
# Wait for cool GPU → probe unified -ngl → patch benchmark.sh → cool → hybrid sweep.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
MAX_TEMP=38
PROBE_LOG="/tmp/hybrid_ngl_probe.log"

wait_cool() {
    local t
    while true; do
        t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
        t=${t%.*}
        log "GPU temp ${t}°C (target < ${MAX_TEMP}°C)"
        [ -n "$t" ] && [ "$t" -le "$MAX_TEMP" ] 2>/dev/null && break
        sleep 30
    done
}

log() { echo "[$(date +%H:%M:%S)] $*"; }

log "Waiting for GPU < ${MAX_TEMP}°C before probe..."
wait_cool
log "Running hybrid_ngl_probe.sh (see $PROBE_LOG)..."
bash "$SCRIPT_DIR/hybrid_ngl_probe.sh" 2>&1 | tee "$PROBE_LOG"
N=$(grep -E '^UNIFIED_HYBRID_NGL=' "$PROBE_LOG" | tail -1 | cut -d= -f2)
if [ -z "$N" ] || [ "$N" -le 0 ]; then
    log "ERROR: probe did not yield UNIFIED_HYBRID_NGL"
    exit 1
fi
log "Patching HYBRID_NGL_UNIFIED=$N in benchmark.sh"
sed -i "s/^HYBRID_NGL_UNIFIED=.*/HYBRID_NGL_UNIFIED=$N/" "$SCRIPT_DIR/benchmark.sh"
grep '^HYBRID_NGL_UNIFIED=' "$SCRIPT_DIR/benchmark.sh"

log "N probe complete — run hybrid sweep separately: benchmark.sh --suite hybrid --skip-build"