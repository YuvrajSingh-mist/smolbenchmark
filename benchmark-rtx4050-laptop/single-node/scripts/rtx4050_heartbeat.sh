#!/usr/bin/env bash
# Append status lines to artifact heartbeat.log (default every 15 minutes).
# Usage: rtx4050_heartbeat.sh <artifact-dir> [interval_seconds]
set -euo pipefail

ART="${1:?artifact dir required}"
INTERVAL="${2:-${HEARTBEAT_INTERVAL_SEC:-900}}"
LOG="$ART/heartbeat.log"

mkdir -p "$ART"
echo "$(date -Iseconds) HEARTBEAT_START interval=${INTERVAL}s" >> "$LOG"

log_line() {
  local done_n llamacpp_n ollama_n exl_n live_cells bench_n aiperf_n gpu cur ts
  done_n=$(find "$ART" -name profile_export_aiperf.json 2>/dev/null | wc -l | tr -d ' ')
  llamacpp_n=$(find "$ART/llamacpp" -name profile_export_aiperf.json 2>/dev/null | wc -l | tr -d ' ')
  ollama_n=$(find "$ART/ollama" -name profile_export_aiperf.json 2>/dev/null | wc -l | tr -d ' ')
  exl_n=$(find "$ART/exllamav3" -name profile_export_aiperf.json 2>/dev/null | wc -l | tr -d ' ')
  live_cells=$(find "$ART" -name nvidia_smi.log -mmin -$((INTERVAL / 60 + 2)) 2>/dev/null | wc -l | tr -d ' ')
  bench_n=$(pgrep -fc 'benchmark\.sh' 2>/dev/null || true)
  aiperf_n=$(pgrep -fc '[a]iperf' 2>/dev/null || true)
  gpu=$(nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,power.draw,memory.used \
    --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || echo "n/a")
  cur=$(find "$ART" -name nvidia_smi.log -mmin -$((INTERVAL / 60 + 2)) -printf '%T@ %p\n' 2>/dev/null \
    | sort -rn | head -1 | cut -d' ' -f2- | sed "s|^$ART/||" || true)
  ts=$(date '+%Y-%m-%d %H:%M:%S')
  echo "${ts} done=${done_n} (llamacpp=${llamacpp_n} ollama=${ollama_n} exllama=${exl_n}) live_cells=${live_cells} bench=${bench_n} aiperf=${aiperf_n} gpu=[${gpu}] cur=${cur:-none}" >> "$LOG"
}

log_line
while true; do
  sleep "$INTERVAL"
  log_line
done