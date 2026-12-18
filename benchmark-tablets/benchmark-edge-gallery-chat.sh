#!/opt/homebrew/bin/bash
# benchmark-edge-gallery-chat.sh
#
# Benchmarks the Edge Gallery (LiteRT-LM) fork's OpenAI-compatible chat server
# on an Android phone/tablet (adb-connected). The server runs IN-PROCESS inside
# the app (openserver/OpenAiLlmServer.kt), serving /v1/chat/completions over SSE.
#
#   app (OnePlus 10R / tablet, com.google.aiedge.gallery)
#     └─ OpenAI server @ device:808x (Settings → "Local benchmark server")
#          │  adb forward tcp:<host> → tcp:<device>
#          ▼
#        host aiperf profile --endpoint-type chat --url http://localhost:<host>
#             --extra-inputs accelerator:cpu|gpu   ← CPU vs GPU without UI taps
#
# Prep (one-time):
#   1. Install the fork APK from google-edge-gallery/ (this folder)
#   2. AI Chat → download/import a model (e.g. LFM2.5-230M-int8 / Qwen2.5-1.5B-Instruct)
#   3. Settings → toggle "Local benchmark server" ON
#   4. Prefer WiFi-ADB (Tailscale) unplugged for battery-slope W
#
# Usage (from benchmark-tablets/):
#   bash benchmark-edge-gallery-chat.sh --backend both --serial <pad>:5555
#   bash benchmark-edge-gallery-chat.sh --backend cpu --reqs 20
#   bash benchmark-edge-gallery-chat.sh --backend gpu --model LFM2.5-230M-int8
#   bash benchmark-edge-gallery-chat.sh --resume artifacts/edge-gallery-chat/YYYYMMDD-HHMM
#   bash benchmark-edge-gallery-chat.sh --dry-run
#
# Metrics (REPORT.md): TTFT/ITL/decode/prefill tok/s + SoC °C via dumpsys
# thermalservice (ColorOS blocks sysfs) + optional whole-device battery-slope W.
# Decode-only tok/J (Mac MoE BLOG formula) is NOT measurable on unrooted Android.
#
# Caveats recorded on purpose:
#   - No per-request power timestamps → tok/J uses WHOLE-DEVICE battery % slope
#     over the backend pass (proxy). Combo-level W is duration-weighted share of
#     that same energy pool (also a proxy — see CAVEATS.md in the artifact dir).
#   - Warmup removes cold-start from aiperf; model load phase is timed separately.
#   - BatteryManager currentNow / chargeCounter sampled when dumpsys exposes them.

set -euo pipefail

# ── Auto-relaunch inside tmux ─────────────────────────────────────────────────
if [ -z "${TMUX:-}" ]; then
    SESSION="edge-gallery-bench"
    SELF="$(realpath "$0")"
    ARGS="$(printf '%q ' "$@")"
    ENV_FWDS=""
    for v in AIPERF_BIN BATTERY_WH THERMAL_INTERVAL APP_PKG WARMUP_REQS COMFORT_C; do
        [ -n "${!v:-}" ] && ENV_FWDS+="export $v=$(printf '%q' "${!v}"); "
    done
    tmux kill-session -t "$SESSION" 2>/dev/null || true
    tmux new-session -d -s "$SESSION" \
        "/opt/homebrew/bin/bash -c '${ENV_FWDS}/opt/homebrew/bin/bash ${SELF} ${ARGS}; echo; echo === Done — press Enter to exit ===; read'"
    echo "Launched in tmux session '$SESSION'."
    echo "Attach with:  tmux attach -t $SESSION"
    exit 0
fi

# ── Config ────────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_VENV_AIPERF="/Users/yuvrajsingh1/Data/smolbenchmark/venv/bin/aiperf"

MODEL_LABEL="Qwen2.5-1.5B-Instruct"
BACKEND="both"             # cpu | gpu | both
TOKENIZER=""
BATTERY_WH="${BATTERY_WH:-}"  # e.g. 19.4 for OnePlus 10R ~5000mAh×3.87V
REQS=20
CONCURRENCY=1
ONLY_COMBO=""
SKIP_SMOKE=0
DRY_RUN=0
RESUME_DIR=""
REQUEST_TIMEOUT=300
COOLDOWN_COMBO=10
COOLDOWN_BACKEND=45
SERVER_STARTUP_TIMEOUT=20
THERMAL_INTERVAL="${THERMAL_INTERVAL:-1}"
WARMUP_REQS="${WARMUP_REQS:-2}"          # aiperf --warmup-request-count (0=off)
COMFORT_C="${COMFORT_C:-47.9}"           # battery °C comfort flag in thermal summary
RECORD_LOAD_PHASE=1                      # time first accelerator load per backend

PROMPT_LENGTHS=(128 512 1024)
GEN_LENGTHS=(64 128)
DETECT_PORTS="8080 8081 8082 8083 8084 8085 8086 8087 8088 8089"

ADB="adb"
SERIAL=""
AIPERF_BIN="${AIPERF_BIN:-}"
if [ -z "$AIPERF_BIN" ]; then
    if [ -x "$REPO_VENV_AIPERF" ]; then AIPERF_BIN="$REPO_VENV_AIPERF"
    elif [ -x "$HOME/Desktop/smolbenchmark/venv/bin/aiperf" ]; then AIPERF_BIN="$HOME/Desktop/smolbenchmark/venv/bin/aiperf"
    else AIPERF_BIN="$(which aiperf 2>/dev/null || true)"; fi
fi

APP_PKG="${APP_PKG:-com.google.aiedge.gallery}"

# ── Args ──────────────────────────────────────────────────────────────────────
while [ $# -gt 0 ]; do
    case "$1" in
        --model)          MODEL_LABEL="$2"; shift 2 ;;
        --backend)        case "$2" in cpu|gpu|both) BACKEND="$2" ;; *) echo "--backend must be cpu|gpu|both (got '$2')"; exit 1 ;; esac; shift 2 ;;
        --tokenizer)      TOKENIZER="$2"; shift 2 ;;
        --reqs)           REQS="$2"; shift 2 ;;
        --concurrency)    CONCURRENCY="$2"; shift 2 ;;
        --prompt-lengths) PROMPT_LENGTHS=($2); shift 2 ;;
        --gen-lengths)    GEN_LENGTHS=($2); shift 2 ;;
        --only-combo)     ONLY_COMBO="$2"; shift 2 ;;
        --serial)         SERIAL="$2"; shift 2 ;;
        --skip-smoke)     SKIP_SMOKE=1; shift ;;
        --warmup)         WARMUP_REQS="$2"; shift 2 ;;
        --no-warmup)      WARMUP_REQS=0; shift ;;
        --no-load-phase)  RECORD_LOAD_PHASE=0; shift ;;
        --comfort-c)      COMFORT_C="$2"; shift 2 ;;
        --dry-run)        DRY_RUN=1; shift ;;
        --resume)         RESUME_DIR="$2"; shift 2 ;;
        -h|--help)        sed -n '1,50p' "$0"; exit 0 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

if [ -n "$SERIAL" ]; then ADB="adb -s $SERIAL"; fi

tokenizer_for() {
    [ -n "$TOKENIZER" ] && { echo "$TOKENIZER"; return; }
    case "$MODEL_LABEL" in
        Qwen*)           echo "Qwen/Qwen2.5-1.5B-Instruct" ;;
        DeepSeek*)       echo "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B" ;;
        Gemma3-1B-IT)    echo "google/gemma-3-1b-it" ;;
        LFM2.5-230M*|LFM2.5*) echo "LiquidAI/LFM2.5-230M" ;;
        *)               echo "" ;;
    esac
}
RESOLVED_TOKENIZER=$(tokenizer_for)

# ── Resolve artifact dir ──────────────────────────────────────────────────────
if [ -n "$RESUME_DIR" ]; then
    BASE_ARTIFACT="$RESUME_DIR"
    echo "  [RESUME] Reusing artifact dir: $BASE_ARTIFACT"
else
    BASE_ARTIFACT="${SCRIPT_DIR}/artifacts/edge-gallery-chat/$(date +%Y%m%d-%H%M)"
fi
DEVICE_INFO_FILE="${BASE_ARTIFACT}/device-info.txt"

log()  { printf '%s\n' "$*"; }
err()  { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
ts()   { date '+%Y-%m-%d %H:%M:%S'; }

# ── Prereqs ───────────────────────────────────────────────────────────────────
command -v "${ADB%% *}" >/dev/null || err "adb not found in PATH"
[ -n "$AIPERF_BIN" ] && [ -x "$AIPERF_BIN" ] || err "aiperf not found (set AIPERF_BIN). Tried $REPO_VENV_AIPERF"

if [ -n "$SERIAL" ]; then
    DEVICE="$SERIAL"
    $ADB get-state >/dev/null 2>&1 || err "Serial $SERIAL not attached/authorized"
else
    DEVICE=$($ADB devices | awk 'NR==2{print $1}')
    [ -z "$DEVICE" ] && err "No adb device attached"
fi

echo "=== Edge Gallery (LiteRT-LM) chat benchmark ==="
echo "Device:            $DEVICE"
echo "Model:             $MODEL_LABEL  (must be downloaded in the app)"
echo "Backend:           $BACKEND"
echo "Requests/combo:    $REQS   concurrency: $CONCURRENCY"
echo "Prompt lengths:    ${PROMPT_LENGTHS[*]}"
echo "Gen lengths:       ${GEN_LENGTHS[*]}"
echo "Artifact dir:      $BASE_ARTIFACT"
echo "aiperf:            $AIPERF_BIN"
mkdir -p "$BASE_ARTIFACT"
{
    $ADB shell getprop ro.product.model
    $ADB shell getprop ro.product.device
    $ADB shell getprop ro.hardware
    $ADB shell getprop ro.hardware.egl
    $ADB shell getprop ro.build.version.release
} > "$DEVICE_INFO_FILE" 2>/dev/null || true

# ── Find the in-app server port ───────────────────────────────────────────────
find_server_port() {
    for p in $DETECT_PORTS; do
        $ADB forward "tcp:${p}" "tcp:${p}" >/dev/null 2>&1 || true
        body=$(curl -s "http://localhost:${p}/v1/models" --max-time 3 2>/dev/null || true)
        if echo "$body" | grep -qF "$MODEL_LABEL"; then
            echo "$p"
            return 0
        fi
    done
    return 1
}

HOST_PORT=""
if [ "$DRY_RUN" = "0" ]; then
    for i in $(seq 1 "$SERVER_STARTUP_TIMEOUT"); do
        HOST_PORT=$(find_server_port) && break
        log "  Waiting for Edge Gallery server (Settings → Local benchmark server)… ($i)"
        sleep 1
    done
    [ -n "$HOST_PORT" ] || err "Server not found on ports ${DETECT_PORTS}. Open app → Settings → toggle 'Local benchmark server' ON, and ensure '$MODEL_LABEL' is downloaded."
    log "  Server found on port ${HOST_PORT}"
else
    HOST_PORT=8081
fi
SERVER_URL="http://localhost:${HOST_PORT}"

# ── Thermal sampler: dumpsys thermalservice (ColorOS blocks sysfs temps) ──────
# Columns: ts_epoch_s,cpu_c,gpu_c,npu_c,ddr_c,pmic_c,batt_c,cpu_max_mhz,rss_mb
# Prefer HAL dumpsys; fall back to sysfs when readable.
SAMPLER_PIDFILE=""
DEVICE_POLL="/data/local/tmp/soc_thermal_poll.sh"
DEVICE_OUT=""

start_sampler() {
    local backend_tag="$1"
    local thermal_log="$2"
    [ "$DRY_RUN" = "1" ] && return 0
    DEVICE_OUT="/data/local/tmp/soc_thermal_${backend_tag}.out"
    SAMPLER_PIDFILE="/tmp/edge_gallery_thermal_${backend_tag}.pid"
    local tmp_poll
    tmp_poll=$(mktemp /tmp/soc_thermal_poll_XXXX.sh)
    cat > "$tmp_poll" <<'DEVPOLL'
#!/system/bin/sh
iv=$1; pkg=$2; out=$3
printf '%s\n' "# ts_epoch,cpu_c,gpu_c,npu_c,ddr_c,pmic_c,batt_c,cpu_max_mhz,rss_mb" > "$out"
while true; do
  cpu=0; gpu=0; npu=0; ddr=0; pmic=0; batt=0; fmax=0; best=0
  # Primary: dumpsys thermalservice HAL (works on ColorOS / OnePlus).
  # Parse lines like: Temperature{mValue=57.049, mType=0, mName=CPU, mStatus=0}
  dump=$(dumpsys thermalservice 2>/dev/null)
  if [ -n "$dump" ]; then
    # Prefer "Current temperatures from HAL" section; fall back to whole dump.
    section=$(printf '%s\n' "$dump" | sed -n '/Current temperatures from HAL:/,/^[^[:space:]T]/p' | sed '/^Current cooling/,$d')
    [ -z "$section" ] && section="$dump"
    cpu=$(printf '%s\n' "$section" | grep -oE 'mValue=[0-9.]+,[^}]*mName=CPU' | head -1 | sed 's/mValue=//;s/,.*//' | awk '{printf "%d",$1+0.5}')
    gpu=$(printf '%s\n' "$section" | grep -oE 'mValue=[0-9.]+,[^}]*mName=GPU' | head -1 | sed 's/mValue=//;s/,.*//' | awk '{printf "%d",$1+0.5}')
    npu=$(printf '%s\n' "$section" | grep -oE 'mValue=[0-9.]+,[^}]*mName=NPU' | head -1 | sed 's/mValue=//;s/,.*//' | awk '{printf "%d",$1+0.5}')
    batt=$(printf '%s\n' "$section" | grep -oE 'mValue=[0-9.]+,[^}]*mName=BATTERY' | head -1 | sed 's/mValue=//;s/,.*//' | awk '{printf "%d",$1+0.5}')
  fi
  # Fallback: sysfs (Qualcomm / some MediaTek builds)
  if [ "${cpu:-0}" -eq 0 ] && [ "${gpu:-0}" -eq 0 ]; then
    pmax=0; gmax=0; allmax=0
    for z in /sys/class/thermal/thermal_zone[0-9]*; do
      IFS= read -r t < "$z/type" 2>/dev/null || continue
      IFS= read -r v < "$z/temp" 2>/dev/null || continue
      case "$v" in ''|*[!0-9-]*) continue ;; esac
      [ "$v" -gt "$allmax" ] && allmax=$v
      case "$t" in
        *gpu*)                   [ "$v" -gt "$gmax" ] && gmax=$v ;;
        *npu*|*hexagon*|*-dsp*)  npu=$((v/1000)) ;;
        *cpu*|*cpuss*|*cluster*) [ "$v" -gt "$pmax" ] && pmax=$v ;;
        *ddr*)                   ddr=$((v/1000)) ;;
        *pmic*|pm8*_tz)          pmic=$((v/1000)) ;;
        *batt*)                  batt=$((v/1000)) ;;
      esac
    done
    [ "$pmax" -gt 0 ] && cpu=$((pmax/1000))
    [ "$gmax" -gt 0 ] && gpu=$((gmax/1000))
    [ "$cpu" -eq 0 ] && [ "$allmax" -gt 0 ] && cpu=$((allmax/1000))
    [ "$gpu" -eq 0 ] && [ "$allmax" -gt 0 ] && gpu=$((allmax/1000))
  fi
  for f in /sys/devices/system/cpu/cpu[0-7]/cpufreq/scaling_cur_freq; do
    IFS= read -r v < "$f" 2>/dev/null || continue
    [ -n "$v" ] && [ "$v" -gt "$fmax" ] && fmax=$v
  done
  for p in $(pgrep -f "$pkg" 2>/dev/null); do
    r=$(awk '/VmRSS/{print $2}' "/proc/$p/status" 2>/dev/null)
    [ "${r:-0}" -gt "$best" ] && best=$r
  done
  ts=$(date +%s)
  printf '%s\n' "$ts,${cpu:-0},${gpu:-0},${npu:-0},${ddr:-0},${pmic:-0},${batt:-0},$((fmax/1000)),$((best/1024))" >> "$out"
  sleep "$iv"
done
DEVPOLL
    $ADB push "$tmp_poll" "$DEVICE_POLL" >/dev/null 2>&1
    $ADB shell chmod +x "$DEVICE_POLL"
    rm -f "$tmp_poll"
    $ADB shell "rm -f $DEVICE_OUT"
    $ADB shell "nohup $DEVICE_POLL $THERMAL_INTERVAL '$APP_PKG' $DEVICE_OUT >/dev/null 2>&1 &"
    {
        while true; do
            $ADB shell "cat $DEVICE_OUT 2>/dev/null" | tr -d '\r' > "$thermal_log"
            sleep 2
        done
    } >/dev/null 2>&1 &
    echo $! > "$SAMPLER_PIDFILE"
    log "  SoC poller ${THERMAL_INTERVAL}s (dumpsys+sysfs) → $thermal_log"
}

stop_sampler() {
    local thermal_log="${1:-}"
    if [ -n "${SAMPLER_PIDFILE:-}" ] && [ -f "$SAMPLER_PIDFILE" ]; then
        kill "$(cat "$SAMPLER_PIDFILE")" 2>/dev/null || true
        rm -f "$SAMPLER_PIDFILE"
    fi
    $ADB shell "pkill -f soc_thermal_poll.sh" 2>/dev/null || true
    if [ -n "$thermal_log" ] && [ -n "${DEVICE_OUT:-}" ]; then
        $ADB shell "cat $DEVICE_OUT 2>/dev/null" | tr -d '\r' > "$thermal_log" 2>/dev/null || true
    fi
    $ADB shell "rm -f ${DEVICE_OUT:-/data/local/tmp/soc_thermal.out}" 2>/dev/null || true
}

battery_level() { $ADB shell "dumpsys battery 2>/dev/null | grep '^  level:'" 2>/dev/null | awk '{print $2}' | tr -d '\r'; }

# dumpsys battery snapshot → key=value lines (level, voltage, temperature×0.1°C, current uA if present)
battery_snapshot_kv() {
    $ADB shell "dumpsys battery 2>/dev/null" 2>/dev/null | tr -d '\r' | awk '
      /^  level:/ {print "level="$2}
      /^  voltage:/ {print "voltage_mv="$2}
      /^  temperature:/ {print "temperature_tenths_c="$2; printf "battery_c=%.1f\n", $2/10.0}
      /^  current now:/ || /^  currentNow:/ {print "current_ua="$3}
      /^  Charge counter:/ || /^  charge counter:/ {print "charge_counter_uah="$3}
      /^  status:/ {print "status="$2}
      /^  plugged:/ {print "plugged="$2}
    '
}

append_battery_timeseries() {
    local csv="$1"
    local be="$2"
    local phase="$3"   # backend_start|combo_start|combo_end|backend_end|load
    local combo="$4"   # e.g. gen64/ctx128 or -
    local ts
    ts=$(date +%s)
    if [ ! -f "$csv" ]; then
        echo "ts_epoch,backend,phase,combo,level,voltage_mv,battery_c,current_ua,charge_counter_uah,plugged" > "$csv"
    fi
    # parse kv into vars
    local level="" voltage_mv="" battery_c="" current_ua="" charge_counter_uah="" plugged=""
    while IFS='=' read -r k v; do
        case "$k" in
            level) level="$v" ;;
            voltage_mv) voltage_mv="$v" ;;
            battery_c) battery_c="$v" ;;
            current_ua) current_ua="$v" ;;
            charge_counter_uah) charge_counter_uah="$v" ;;
            plugged) plugged="$v" ;;
        esac
    done < <(battery_snapshot_kv)
    echo "${ts},${be},${phase},${combo},${level},${voltage_mv},${battery_c},${current_ua},${charge_counter_uah},${plugged}" >> "$csv"
}

# Time first chat completion after accelerator switch (= model load / cold engine init).
record_load_phase() {
    local be="$1"
    local out="$2"
    [ "$RECORD_LOAD_PHASE" = "1" ] || return 0
    [ "$DRY_RUN" = "0" ] || return 0
    local t0 t1 ms code
    t0=$(python3 -c 'import time; print(int(time.time()*1000))')
    code=$(curl -sS -m "$REQUEST_TIMEOUT" "${SERVER_URL}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "{\"model\":\"${MODEL_LABEL}\",\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}],\"stream\":false,\"max_tokens\":8,\"accelerator\":\"${be}\"}" \
        -o /tmp/eg_load_phase_body.json -w "%{http_code}" 2>/dev/null || echo 000)
    t1=$(python3 -c 'import time; print(int(time.time()*1000))')
    ms=$((t1 - t0))
    {
        echo "{"
        echo "  \"backend\": \"${be}\","
        echo "  \"model\": \"${MODEL_LABEL}\","
        echo "  \"http_code\": ${code},"
        echo "  \"wall_ms\": ${ms},"
        echo "  \"note\": \"First completion after accelerator=${be}; includes LiteRT engine load if not already resident.\""
        echo "}"
    } > "$out"
    log "  [LOAD] ${be} first completion HTTP ${code} in ${ms} ms → $(basename "$out")"
}

# ── Per-combo sweep ───────────────────────────────────────────────────────────
run_combo() {
    local be="$1"; local ct="$2"; local gen="$3"
    local be_dir="${BASE_ARTIFACT}/${be}"
    local combo_dir="${BASE_ARTIFACT}/${be}/gen${gen}/ctx${ct}"
    local ts_csv="${be_dir}/battery_timeseries.csv"
    local combo_tag="gen${gen}/ctx${ct}"
    mkdir -p "$combo_dir"

    if [ -f "${combo_dir}/profile_export_aiperf.json" ]; then
        log "  [SKIP] ${be} ctx=${ct} gen=${gen} (resume: profile exists)"
        return 0
    fi

    if [ "$DRY_RUN" = "1" ]; then
        log "  [DRY] aiperf --url ${SERVER_URL} --model ${MODEL_LABEL} backend=${be} ctx=${ct} gen=${gen} reqs=${REQS} warmup=${WARMUP_REQS}"
        return 0
    fi

    if [ "$SKIP_SMOKE" = "0" ]; then
        smoke_body="{\"model\":\"${MODEL_LABEL}\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hello in one sentence\"}],\"stream\":true,\"max_tokens\":16,\"accelerator\":\"${be}\"}"
        code=$(curl -sN "${SERVER_URL}/v1/chat/completions" --max-time "$REQUEST_TIMEOUT" \
            -H "Content-Type: application/json" \
            -d "$smoke_body" \
            -o /dev/null -w "%{http_code}" 2>/dev/null || true)
        log "  [SMOKE] HTTP ${code} — ${MODEL_LABEL} ${be} ctx=${ct} gen=${gen}"
    fi

    local T0 T1 BAT0 BAT1
    T0=$(date +%s)
    append_battery_timeseries "$ts_csv" "$be" "combo_start" "$combo_tag"
    BAT0=$(battery_level)

    log "  aiperf sweep ${be} ctx=${ct} gen=${gen} reqs=${REQS} cc=${CONCURRENCY} warmup=${WARMUP_REQS}"
    export AIPERF_SERVICE_REGISTRATION_TIMEOUT=300
    local -a tok=()
    [ -n "$RESOLVED_TOKENIZER" ] && tok=(--tokenizer "$RESOLVED_TOKENIZER")
    local -a warm=()
    [ "${WARMUP_REQS}" -gt 0 ] 2>/dev/null && warm=(--warmup-request-count "$WARMUP_REQS")
    "$AIPERF_BIN" profile \
        --endpoint-type chat \
        --url "${SERVER_URL}" \
        --model-names "${MODEL_LABEL}" \
        --streaming \
        "${tok[@]}" \
        "${warm[@]}" \
        --prompt-input-tokens-mean "$ct" \
        --prompt-output-tokens-mean "$gen" \
        --request-count "$REQS" \
        --concurrency "$CONCURRENCY" \
        --extra-inputs "accelerator:${be}" \
        --use-legacy-max-tokens \
        --artifact-dir "$combo_dir" \
        || log "  aiperf failed (${be} ctx=${ct} gen=${gen})"

    T1=$(date +%s)
    BAT1=$(battery_level)
    append_battery_timeseries "$ts_csv" "$be" "combo_end" "$combo_tag"
    {
        echo "{"
        echo "  \"backend\": \"${be}\","
        echo "  \"ctx\": ${ct},"
        echo "  \"gen\": ${gen},"
        echo "  \"t_start_epoch\": ${T0},"
        echo "  \"t_end_epoch\": ${T1},"
        echo "  \"duration_s\": $((T1 - T0)),"
        echo "  \"battery_level_start\": \"${BAT0}\","
        echo "  \"battery_level_end\": \"${BAT1}\","
        echo "  \"warmup_request_count\": ${WARMUP_REQS},"
        echo "  \"note\": \"Host wall-clock timestamps. Power is NOT per-request; see CAVEATS.md.\""
        echo "}"
    } > "${combo_dir}/combo_meta.json"

    sleep "$COOLDOWN_COMBO"
}

run_backend() {
    local be="$1"
    local be_dir="${BASE_ARTIFACT}/${be}"
    local thermal_log="${be_dir}/thermal.log"
    local battery_log="${be_dir}/battery.log"
    local ts_csv="${be_dir}/battery_timeseries.csv"
    mkdir -p "$be_dir"

    log ""
    log "── Backend: ${be} ──"
    local BAT0="" BAT1="" T0 T1
    T0=$(date +%s); T1="$T0"
    if [ "$DRY_RUN" = "0" ]; then
        BAT0=$(battery_level)
        append_battery_timeseries "$ts_csv" "$be" "backend_start" "-"
        start_sampler "$be" "$thermal_log"
        record_load_phase "$be" "${be_dir}/load_phase.json"
        append_battery_timeseries "$ts_csv" "$be" "load" "-"
    fi

    for ct in "${PROMPT_LENGTHS[@]}"; do
        for gen in "${GEN_LENGTHS[@]}"; do
            if [ -n "$ONLY_COMBO" ] && [ "$ONLY_COMBO" != "${ct}:${gen}" ]; then continue; fi
            run_combo "$be" "$ct" "$gen"
        done
    done

    if [ "$DRY_RUN" = "0" ]; then
        stop_sampler "$thermal_log"
        T1=$(date +%s); BAT1=$(battery_level)
        append_battery_timeseries "$ts_csv" "$be" "backend_end" "-"
    fi

    local AVG_W="na" ENERGY_J="na" MAH_DROP="na"
    if [ "$DRY_RUN" = "0" ] && [ -n "$BATTERY_WH" ] && [ -n "$BAT0" ] && [ -n "$BAT1" ] && [ "$BAT1" -lt "$BAT0" ]; then
        local DUR=$((T1 - T0))
        local DPCT=$((BAT0 - BAT1))
        AVG_W=$(awk -v d="$DPCT" -v wh="$BATTERY_WH" -v s="$DUR" \
            'BEGIN{ if (s>0 && d>0) printf "%.2f", (d/100.0)*wh/(s/3600.0); else print "na" }')
        ENERGY_J=$(awk -v d="$DPCT" -v wh="$BATTERY_WH" \
            'BEGIN{ if (d>0) printf "%.1f", (d/100.0)*wh*3600.0; else print "na" }')
        # Nominal pack capacity in mAh ≈ Wh / Vnom; use 3.87 V (Li-ion) for phone packs.
        MAH_DROP=$(awk -v d="$DPCT" -v wh="$BATTERY_WH" \
            'BEGIN{ if (d>0) printf "%.1f", (d/100.0)*(wh/3.87)*1000.0; else print "na" }')
    fi
    {
        echo "backend=$be"
        echo "battery_level_start=$BAT0"
        echo "battery_level_end=$BAT1"
        echo "duration_s=$((T1 - T0))"
        echo "battery_wh=$BATTERY_WH"
        echo "avg_whole_device_w=$AVG_W"
        echo "energy_j_proxy=$ENERGY_J"
        echo "mah_drop_proxy=$MAH_DROP"
        echo "energy_method=battery_percent_slope"
        echo "caveat=whole_device_no_per_request_timestamps"
        echo "comfort_c=$COMFORT_C"
        echo "warmup_request_count=$WARMUP_REQS"
    } > "$battery_log"
    log "  battery ${BAT0}% → ${BAT1}% over $((T1 - T0))s → avg whole-device W: ${AVG_W} (ΔmAh≈${MAH_DROP})"
}

# ── Run ───────────────────────────────────────────────────────────────────────
trap 'stop_sampler ""' EXIT

case "$BACKEND" in
    both)
        run_backend cpu
        if [ "$DRY_RUN" = "0" ]; then
            log "  Cooling ${COOLDOWN_BACKEND}s before GPU pass…"
            sleep "$COOLDOWN_BACKEND"
        fi
        run_backend gpu
        ;;
    cpu|gpu)
        run_backend "$BACKEND"
        ;;
esac

trap - EXIT

# ── Caveats sidecar (always, so reports stay honest about proxies) ────────────
cat > "${BASE_ARTIFACT}/CAVEATS.md" <<EOF
# Measurement caveats — Edge Gallery Android bench

## Power / tok/J (important)

- There are **no per-request or per-token power timestamps** on unrooted Android.
- Headline energy uses a **whole-device battery % slope** over each backend pass:
  \`avg_W = (Δbattery%/100) × BATTERY_WH / duration_h\`
- **tok/J** = total output tokens / (avg_W × sum combo benchmark_duration).
  This is **system** energy (screen, radios, OS), **not** Mac MoE decode-only
  \`OSL_p50 / (decode_W × decode_s)\`. Do not cross-compare.
- Per-combo "W" / "tok/J" in REPORT.md (when present) are **duration-weighted
  shares** of that same backend energy pool — a **proxy**, not a meter reading.

## Cold start / load

- aiperf \`--warmup-request-count\` (default ${WARMUP_REQS}) runs before the timed
  profile so cold decode is less mixed into metrics.
- \`{cpu,gpu}/load_phase.json\` records wall time of the **first** chat completion
  after switching accelerator (includes LiteRT engine load when applicable).

## Thermal

- SoC °C from \`dumpsys thermalservice\` (ColorOS often blocks fine-grained sysfs).
- CPU MHz = max \`scaling_cur_freq\` across cores — **not** GPU clock.
- Comfort flag uses battery °C vs ${COMFORT_C} °C (handheld "uncomfortable" note).
- Peak TJ (max SoC °C) is reported; latency tables still show TTFT/ITL **p50**.

## What we did *not* automate here

- Perfetto traces, Clpeak OpenCL microbench, privileged BatteryManager ENERGY_COUNTER
  absolute mWh (needs system permissions / rooted / OEM APIs).
EOF

echo
echo "=== Done. Artifacts in ${BASE_ARTIFACT} ==="
if [ -f "${SCRIPT_DIR}/generate_edge_gallery_report.py" ]; then
    python3 "${SCRIPT_DIR}/generate_edge_gallery_report.py" "$BASE_ARTIFACT" "$BASE_ARTIFACT/REPORT.md" 2>/dev/null \
        && echo "    REPORT.md written (MoE-blog-style CPU vs GPU summary)" \
        || echo "    (report generator failed — artifacts still saved)"
fi
if [ -f "${SCRIPT_DIR}/generate_thermal_charts.py" ]; then
    python3 "${SCRIPT_DIR}/generate_thermal_charts.py" "$BASE_ARTIFACT" 2>/dev/null \
        && echo "    charts/ written (freq + temps SVG)" || true
fi
