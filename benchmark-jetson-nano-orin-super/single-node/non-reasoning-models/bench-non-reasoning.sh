#!/bin/bash
# bench-non-reasoning.sh — Blog benchmark: tiny LLMs on Jetson Orin Nano Super 8GB
#
# Per model: ONE server launch → smoke → aiperf sweep.
# Sweeps: prompt in {128,512,1024,2048} × gen in {64,128,256}
# Key metric: output tok/J (output tokens per joule), from aiperf + tegrastats.
#
# Usage:
#   bash bench-non-reasoning.sh                          # llamacpp only, all models
#   bash bench-non-reasoning.sh --backend ollama         # ollama only
#   bash bench-non-reasoning.sh --backend both           # llamacpp then ollama
#   bash bench-non-reasoning.sh --reqs 5
#   bash bench-non-reasoning.sh --only smollm2
#   bash bench-non-reasoning.sh --skip-smoke
#   bash bench-non-reasoning.sh --dry-run
#   bash bench-non-reasoning.sh --resume DIR             # resume: skips cells with >=18/20 valid requests;
#                                                        #   reruns timed-out/errored cells even if the file exists
#   bash bench-non-reasoning.sh --power-mode 1          # 0=15W 1=25W 2=MAXN 3=7W

set -euo pipefail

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

# ── Config ────────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

BACKEND="llamacpp"    # llamacpp | ollama | both
REQS=20
ONLY_MODEL=""
SKIP_SMOKE=0
DRY_RUN=0
RESUME_DIR=""
POWER_MODE=0
POWER_MODE_NAME="15w"
CONCURRENCY=1
SLICE_DURATION=30
RANDOM_SEED=42
REQUEST_TIMEOUT=180
COOLDOWN_COMBO=10
COOLDOWN_MODEL=30
COOLDOWN_BACKEND=45   # wait between llamacpp and ollama runs
SERVER_STARTUP_TIMEOUT=300

PROMPT_LENGTHS=(128 512 1024 2048)
GEN_LENGTHS=(64 128 256)
CONTEXT_SIZE=2560   # max_prompt(2048) + max_gen(256) = 2304, padded to 2560

LLAMACPP_BIN="${LLAMACPP_BIN:-$HOME/llama.cpp/build/bin/llama-server}"
LLAMACPP_PORT=8080
OLLAMA_PORT=11434

GGUF_DIR="$HOME/gguf-models"
TEGRA_PIDFILE="/tmp/blog_bench_tegrastats.pid"
SERVER_PIDFILE="/tmp/blog_bench_server.pid"

# ── Model table: name|quant|gguf_path|tokenizer|ctx_size ─────────────────────
declare -a MODELS=(
    "smollm2-135m|Q4_K_M|$GGUF_DIR/smollm2-135mq4_k_m.gguf|HuggingFaceTB/SmolLM2-135M-Instruct|2560"
    "smollm2-360m|Q8_0|$GGUF_DIR/smollm2-360mq8_0|HuggingFaceTB/SmolLM2-360M-Instruct|2560"
    "qwen2.5-0.5b|Q4_K_M|$GGUF_DIR/qwen2-5-0-5bq4_k_m|Qwen/Qwen2.5-0.5B-Instruct|2560"
    "qwen3-0.6b|Q8_0|$GGUF_DIR/qwen3-0-6bq8_0|Qwen/Qwen3-0.6B|2560"
    "llama3.2-1b|Q4_K_M|$GGUF_DIR/llama3-2-1bq4_k_m.gguf|meta-llama/Llama-3.2-1B-Instruct|2560"
    "gemma3-1b|Q4_K_M|$GGUF_DIR/gemma3-1b-q4_k_m.gguf|google/gemma-3-1b-it|2560"
"lfm2.5-350m|Q4_K_M|$GGUF_DIR/lfm2.5-350m-q4_k_m.gguf|LiquidAI/LFM2.5-350M|2560"
    "lfm2.5-1.2b|Q4_K_M|$GGUF_DIR/lfm2.5-1.2b-q4_k_m.gguf|LiquidAI/LFM2.5-1.2B-Instruct|2560"
)

# ── GGUF download sources: local_filename -> "hf_repo hf_filename" ────────────
declare -A GGUF_SOURCES=(
    ["smollm2-135mq4_k_m.gguf"]="bartowski/SmolLM2-135M-Instruct-GGUF SmolLM2-135M-Instruct-Q4_K_M.gguf"
    ["smollm2-360mq8_0"]="bartowski/SmolLM2-360M-Instruct-GGUF SmolLM2-360M-Instruct-Q8_0.gguf"
    ["qwen2-5-0-5bq4_k_m"]="Qwen/Qwen2.5-0.5B-Instruct-GGUF qwen2.5-0.5b-instruct-q4_k_m.gguf"
    ["qwen3-0-6bq8_0"]="Qwen/Qwen3-0.6B-GGUF qwen3-0.6b-q8_0.gguf"
    ["llama3-2-1bq4_k_m.gguf"]="bartowski/Llama-3.2-1B-Instruct-GGUF Llama-3.2-1B-Instruct-Q4_K_M.gguf"
    ["gemma3-1b-q4_k_m.gguf"]="lmstudio-community/gemma-3-1b-it-GGUF gemma-3-1b-it-Q4_K_M.gguf"
["lfm2.5-350m-q4_k_m.gguf"]="LiquidAI/LFM2.5-350M-GGUF LFM2.5-350M-Q4_K_M.gguf"
    ["lfm2.5-1.2b-q4_k_m.gguf"]="LiquidAI/LFM2.5-1.2B-Instruct-GGUF LFM2.5-1.2B-Instruct-Q4_K_M.gguf"
)

# ── Ollama per-model config: name -> "template_type" ─────────────────────────
# No registry fallback — GGUF must be present. If import fails, model is skipped.
# template_type: chatml | chatml-smollm2 | lfm | llama3 | gemma
# Stop tokens are set per template_type inside make_ollama_modelfile().
declare -A OLLAMA_CFG=(
    # SmolLM2 uses <|im_start|> as BOS token — needs both as stop tokens.
    # Source: HuggingFaceTB/SmolLM2-135M-Instruct tokenizer_config.json
    ["smollm2-135m"]="chatml-smollm2"
    ["smollm2-360m"]="chatml-smollm2"

    # Qwen2.5: standard ChatML, EOS=<|im_end|>, no BOS.
    # Source: Qwen/Qwen2.5-0.5B-Instruct tokenizer_config.json
    ["qwen2.5-0.5b"]="chatml"

    # Qwen3: standard ChatML, EOS=<|im_end|>, no BOS.
    # Source: Qwen/Qwen3-0.6B tokenizer_config.json
    ["qwen3-0.6b"]="chatml"

    # LFM2.5: ChatML with <|startoftext|> BOS, stop on <|im_end|> and <|endoftext|>.
    # Source: LiquidAI/LFM2.5-350M tokenizer_config.json + docs.liquid.ai chat template
    ["lfm2.5-350m"]="lfm"
    ["lfm2.5-1.2b"]="lfm"

    # Llama-3.2: uses header-based format. BOS=<|begin_of_text|> (added by tokenizer).
    # Stop: <|eot_id|>, <|start_header_id|>, <|end_header_id|>.
    # Source: meta-llama/Llama-3.2-1B-Instruct tokenizer_config.json + ollama.com/library/llama3.2
    ["llama3.2-1b"]="llama3"

    # Gemma3: NO system role support (raises exception in official template).
    # System messages merged into the user turn. BOS token=<bos> (added by tokenizer).
    # Stop: <end_of_turn>, <start_of_turn>. Role name is "model" not "assistant".
    # Source: google/gemma-3-1b-it tokenizer_config.json + ai.google.dev/gemma/docs
    ["gemma3-1b"]="gemma"
)

# ── Argument parsing ──────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --backend)     BACKEND="$2";      shift 2 ;;
        --reqs)        REQS="$2";         shift 2 ;;
        --only)        ONLY_MODEL="$2";   shift 2 ;;
        --skip-smoke)  SKIP_SMOKE=1;      shift ;;
        --dry-run)     DRY_RUN=1;         shift ;;
        --resume)      RESUME_DIR="$2";   shift 2 ;;
        --maxn)        POWER_MODE=2; POWER_MODE_NAME="maxn"; shift ;;
        --power-mode)  POWER_MODE="$2"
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

[[ "$BACKEND" =~ ^(llamacpp|ollama|both)$ ]] || { echo "ERROR: --backend must be llamacpp|ollama|both"; exit 1; }

# ── Resolve artifact dir ──────────────────────────────────────────────────────
if [ -n "$RESUME_DIR" ]; then
    [ ! -d "$RESUME_DIR" ] && echo "ERROR: --resume dir not found: $RESUME_DIR" && exit 1
    BASE_ARTIFACT="$RESUME_DIR"
    echo "  [RESUME] Reusing artifact dir: $BASE_ARTIFACT"
else
    BASE_ARTIFACT="$SCRIPT_DIR/artifacts/blog-all-$(date +%Y%m%d-%H%M)-${POWER_MODE_NAME}"
fi

TEGRA_LOG="$BASE_ARTIFACT/tegrastats.log"
TIMING_LOG="$BASE_ARTIFACT/model_timing.log"

# ── Helpers ───────────────────────────────────────────────────────────────────
banner() { echo ""; echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"; echo "  $*"; echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"; }
log()    { echo "  [$(date +%H:%M:%S)] $*"; }

stop_tegrastats() {
    [ -f "$TEGRA_PIDFILE" ] && sudo kill "$(cat "$TEGRA_PIDFILE")" 2>/dev/null || true
    rm -f "$TEGRA_PIDFILE"
    sudo pkill -f "tegrastats" 2>/dev/null || true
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

# ── Smoke test (shared between backends) ──────────────────────────────────────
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

# ── Ollama: build Modelfile content ──────────────────────────────────────────
# Args: $1=gguf_path  $2=template_type  $3=ctx_size
make_ollama_modelfile() {
    local gguf_path="$1" tmpl_type="$2" ctx_size="$3"

    # All templates share the same PARAMETER block at the top.
    # num_ctx: Ollama's context window. num_keep=-1: keep all tokens in context.
    # Print the FROM line and shared PARAMETERs first — every Modelfile must start with FROM.
    printf 'FROM %s\nPARAMETER num_ctx %s\nPARAMETER num_keep -1\n' \
        "$gguf_path" "$ctx_size"

    case "$tmpl_type" in

        # ── ChatML (Qwen2.5, Qwen3) ──────────────────────────────────────────
        # EOS=<|im_end|> only. No BOS token in these models.
        # Source: Qwen tokenizer_config.json (bos_token: null)
        chatml)
            cat <<'TMPL'
PARAMETER stop "<|im_end|>"
TEMPLATE """{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ if .Prompt }}<|im_start|>user
{{ .Prompt }}<|im_end|>
{{ end }}<|im_start|>assistant
{{ .Response }}<|im_end|>"""
TMPL
            ;;

        # ── ChatML SmolLM2 ────────────────────────────────────────────────────
        # BOS token is <|im_start|> (token_id=0 acts as BOS in SmolLM2 vocab).
        # Stop on both <|im_end|> and <|im_start|> to prevent run-on generation.
        # Source: HuggingFaceTB/SmolLM2-135M-Instruct tokenizer_config.json
        #   bos_token: "<|im_start|>", eos_token: "<|im_end|>"
        chatml-smollm2)
            cat <<'TMPL'
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|im_start|>"
TEMPLATE """{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ if .Prompt }}<|im_start|>user
{{ .Prompt }}<|im_end|>
{{ end }}<|im_start|>assistant
{{ .Response }}<|im_end|>"""
TMPL
            ;;

        # ── LFM2.5 ────────────────────────────────────────────────────────────
        # BOS=<|startoftext|> must be prepended explicitly (added_tokens_encoder).
        # EOS=<|im_end|>, also stop on <|endoftext|> which appears at sequence end.
        # Source: LiquidAI/LFM2.5-350M tokenizer_config.json + docs.liquid.ai
        lfm)
            cat <<'TMPL'
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"
TEMPLATE """<|startoftext|>{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ if .Prompt }}<|im_start|>user
{{ .Prompt }}<|im_end|>
{{ end }}<|im_start|>assistant
{{ .Response }}<|im_end|>"""
TMPL
            ;;

        # ── Llama 3.2 ─────────────────────────────────────────────────────────
        # BOS=<|begin_of_text|> is added automatically by the Llama tokenizer.
        # Stop on all three special tokens to prevent partial header generation.
        # Source: meta-llama/Llama-3.2-1B-Instruct tokenizer_config.json
        #   added_tokens: <|eot_id|>=128001, <|start_header_id|>=128006, <|end_header_id|>=128007
        llama3)
            cat <<'TMPL'
PARAMETER stop "<|eot_id|>"
PARAMETER stop "<|start_header_id|>"
PARAMETER stop "<|end_header_id|>"
TEMPLATE """{{ if .System }}<|start_header_id|>system<|end_header_id|>
{{ .System }}<|eot_id|>{{ end }}{{ if .Prompt }}<|start_header_id|>user<|end_header_id|>
{{ .Prompt }}<|eot_id|>{{ end }}<|start_header_id|>assistant<|end_header_id|>
{{ .Response }}<|eot_id|>"""
TMPL
            ;;

        # ── Gemma 3 ───────────────────────────────────────────────────────────
        # Official template RAISES an exception for system role — unsupported.
        # We merge .System into the user turn if provided (consistent with HF behavior).
        # BOS=<bos> (token_id=2) added automatically by the Gemma tokenizer.
        # Role name is "model" (not "assistant") — this is critical.
        # Source: google/gemma-3-1b-it tokenizer_config.json + ai.google.dev/gemma/docs
        gemma)
            cat <<'TMPL'
PARAMETER stop "<end_of_turn>"
PARAMETER stop "<start_of_turn>"
TEMPLATE """{{ if .Prompt }}<start_of_turn>user
{{ if .System }}{{ .System }}

{{ end }}{{ .Prompt }}<end_of_turn>
<start_of_turn>model
{{ end }}{{ .Response }}<end_of_turn>"""
TMPL
            ;;

        *)
            log "  [ERROR] Unknown template type: $tmpl_type"
            return 1
            ;;
    esac
}

# ── Ollama: import GGUF and return the tag to use ─────────────────────────────
# Prints the model tag to stdout. Returns 1 if both import and registry fail.
import_ollama_model() {
    local model_name="$1" gguf_path="$2" tmpl_type="$3" ctx_size="$4"
    local import_tag="local-${model_name}"

    # All log() calls in this function MUST go to stderr — this function is called
    # via $() command substitution, so stdout is captured as the return value (model tag).
    # Any log output on stdout would corrupt the model_tag variable.
    if [ ! -f "$gguf_path" ]; then
        log "  [FAIL] GGUF not found: $gguf_path" >&2
        return 1
    fi

    log "  Importing GGUF as $import_tag…" >&2
    local tmp_modelfile="/tmp/ollama_modelfile_${model_name}"
    make_ollama_modelfile "$gguf_path" "$tmpl_type" "$ctx_size" > "$tmp_modelfile"
    local err
    if err=$(ollama create "$import_tag" -f "$tmp_modelfile" 2>&1); then
        log "  [OK] Imported as $import_tag" >&2
        echo "$import_tag"
        return 0
    else
        log "  [FAIL] GGUF import failed: $(echo "$err" | head -2 | tr '\n' ' ')" >&2
        return 1
    fi
}

# ── Parse model table ─────────────────────────────────────────────────────────
declare -a MODEL_NAMES MODEL_QUANTS MODEL_PATHS MODEL_TOKENIZERS MODEL_CTX_SIZES

for entry in "${MODELS[@]}"; do
    IFS='|' read -r n q p t c <<< "$entry"
    MODEL_NAMES+=("$n")
    MODEL_QUANTS+=("$q")
    MODEL_PATHS+=("$p")
    MODEL_TOKENIZERS+=("$t")
    MODEL_CTX_SIZES+=("${c:-$CONTEXT_SIZE}")
done

# ── Print config banner ───────────────────────────────────────────────────────
banner "Blog LLM Benchmark  |  Jetson Orin Nano Super 8GB"
echo "  Date      : $(date --iso-8601=seconds)"
echo "  Backend   : $BACKEND"
echo "  Requests  : $REQS per run"
echo "  Prompts   : ${PROMPT_LENGTHS[*]}"
echo "  Gen lens  : ${GEN_LENGTHS[*]}"
echo "  Artifacts : $BASE_ARTIFACT"
echo "  Power     : mode $POWER_MODE ($POWER_MODE_NAME)"
[ -n "$ONLY_MODEL" ] && echo "  Filter    : $ONLY_MODEL"
[ "$DRY_RUN"   = 1 ] && echo "  Mode      : DRY RUN"
[ -n "$RESUME_DIR" ] && echo "  Mode      : RESUME"

mkdir -p "$BASE_ARTIFACT"

# ── Initial cleanup ───────────────────────────────────────────────────────────
banner "Cleanup"
pkill -f "llama-server.*$LLAMACPP_PORT" 2>/dev/null && log "killed llama-server" || true
sudo pkill -f "tegrastats" 2>/dev/null && log "killed tegrastats" || true
rm -f "$TEGRA_PIDFILE" "$SERVER_PIDFILE"
sleep 2
echo 1 | sudo tee /proc/sys/vm/compact_memory > /dev/null 2>&1 || true
CMA_FREE_KB=$(awk '/CmaFree/{print $2}' /proc/meminfo 2>/dev/null || echo 0)
log "CMA free: $(( CMA_FREE_KB / 1024 )) MiB"

# ── Pre-flight: download missing GGUFs ───────────────────────────────────────
banner "Pre-flight: checking / downloading missing GGUFs"
mkdir -p "$GGUF_DIR"
for local_name in "${!GGUF_SOURCES[@]}"; do
    local_path="$GGUF_DIR/$local_name"
    if [ -f "$local_path" ]; then
        log "  [OK]   $local_name"
        continue
    fi
    read -r hf_repo hf_file <<< "${GGUF_SOURCES[$local_name]}"
    log "  [DL]   $local_name  ←  $hf_repo / $hf_file"
    tmp_path="$GGUF_DIR/${hf_file}"
    if hf download "$hf_repo" "$hf_file" --local-dir "$GGUF_DIR" 2>&1 | tail -3; then
        [ -f "$tmp_path" ] && mv "$tmp_path" "$local_path" && log "  [DONE] $local_name"
    else
        log "  [FAIL] Could not download $local_name — model will be skipped"
    fi
done

# ── Power mode + clock lock ───────────────────────────────────────────────────
if [ "$DRY_RUN" = 0 ]; then
    banner "Power mode + clock lock  ($POWER_MODE_NAME / nvpmodel -m $POWER_MODE)"
    nvp_out="" nvp_exit=0
    nvp_out=$(sudo nvpmodel -m "$POWER_MODE" 2>&1) && nvp_exit=0 || nvp_exit=$?
    if [ "$nvp_exit" = 0 ]; then
        log "nvpmodel -m $POWER_MODE ($POWER_MODE_NAME) OK"
    elif echo "$nvp_out" | grep -qi "reboot"; then
        log "ERROR: nvpmodel -m $POWER_MODE requires a reboot — cannot proceed at wrong power mode."
        log "  Run: sudo nvpmodel -m $POWER_MODE && sudo reboot"
        log "  Then re-run with --resume if needed."
        stop_tegrastats; deactivate 2>/dev/null || true; exit 1
    else
        log "nvpmodel not available — continuing with current mode"
    fi
    sudo jetson_clocks       2>/dev/null && log "jetson_clocks OK"       || log "jetson_clocks not available"
    sudo jetson_clocks --fan 2>/dev/null && log "jetson_clocks --fan OK" || log "fan control not available"
    # Verify active mode matches requested mode
    active_mode=""
    active_mode=$(sudo nvpmodel -q 2>/dev/null | head -1 || echo "unknown")
    log "Active: $active_mode"
    if ! echo "$active_mode" | grep -qi "${POWER_MODE_NAME}"; then
        log "WARNING: active mode ($active_mode) may not match requested $POWER_MODE_NAME — check before trusting results."
    fi
fi

# ── Activate aiperf venv ──────────────────────────────────────────────────────
source "$HOME/venv/bin/activate" 2>/dev/null || \
source "$HOME/aiperf-env/bin/activate" 2>/dev/null || \
{ echo "ERROR: no aiperf venv found (~venv or ~aiperf-env)"; exit 1; }

# ── Start tegrastats ──────────────────────────────────────────────────────────
if [ "$DRY_RUN" = 0 ]; then
    banner "Start tegrastats"
    stop_tegrastats
    sudo tegrastats --interval 500 --logfile "$TEGRA_LOG" &
    echo $! > "$TEGRA_PIDFILE"
    log "tegrastats PID $(cat "$TEGRA_PIDFILE")"
fi

declare -a SKIPPED_MODELS=() BENCH_MODELS=()

# Returns 0 (true) if a cell JSON exists AND has >= 18/20 successful requests.
# Returns 1 if the file is missing, empty, or had too many timeouts/errors.
cell_valid() {
    local f="$1"
    [ -f "$f" ] || return 1
    python3 - "$f" <<'PYEOF'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    rc = d.get("request_count", {})
    cnt = rc.get("avg", 0) if isinstance(rc, dict) else float(rc or 0)
    errs = sum(e.get("count", 0) for e in d.get("error_summary", []))
    sys.exit(0 if cnt >= 18 and errs <= 2 else 1)
except Exception:
    sys.exit(1)
PYEOF
}

# ══════════════════════════════════════════════════════════════════════════════
# BACKEND: llama.cpp
# ══════════════════════════════════════════════════════════════════════════════
run_llamacpp() {
    banner "Backend: llama.cpp"
    [ -f "$LLAMACPP_BIN" ] || { log "[SKIP] llama-server not found: $LLAMACPP_BIN"; return; }

    for i in "${!MODEL_NAMES[@]}"; do
        local MODEL_NAME="${MODEL_NAMES[$i]}"
        local MODEL_QUANT="${MODEL_QUANTS[$i]}"
        local MODEL_PATH="${MODEL_PATHS[$i]}"
        local MODEL_TOKENIZER="${MODEL_TOKENIZERS[$i]}"
        local MODEL_CTX_SIZE="${MODEL_CTX_SIZES[$i]}"

        [[ -n "$ONLY_MODEL" && "${MODEL_NAME,,}" != *"${ONLY_MODEL,,}"* ]] && continue
        [ "$DRY_RUN" = 1 ] && { log "[DRY RUN] llamacpp: $MODEL_NAME  path=$([ -f "$MODEL_PATH" ] && echo OK || echo MISSING)"; continue; }

        # Resume: skip if all combos already done with valid data
        local missing=0
        for G in "${GEN_LENGTHS[@]}"; do
            for P in "${PROMPT_LENGTHS[@]}"; do
                cell_valid "$BASE_ARTIFACT/llamacpp/$MODEL_NAME/gen${G}/ctx${P}/profile_export_aiperf.json" \
                    || missing=$((missing + 1))
            done
        done
        if [ "$missing" = 0 ]; then
            log "  [RESUME SKIP] llamacpp/$MODEL_NAME — all combos done"
            BENCH_MODELS+=("llamacpp:$i")
            continue
        fi

        echo ""
        echo "  ┌─────────────────────────────────────────────────────┐"
        printf "  │  llamacpp / %-40s│\n" "$MODEL_NAME ($MODEL_QUANT)"
        printf "  │  ctx=%-47s│\n" "$MODEL_CTX_SIZE"
        echo "  └─────────────────────────────────────────────────────┘"

        if [ ! -f "$MODEL_PATH" ]; then
            log "  [SKIP] GGUF not found: $MODEL_PATH"
            SKIPPED_MODELS+=("llamacpp:$MODEL_NAME (file not found)")
            continue
        fi

        local SERVER_LOG="$BASE_ARTIFACT/llamacpp/${MODEL_NAME}-server.log"
        mkdir -p "$(dirname "$SERVER_LOG")"
        log "Launching llama-server on :$LLAMACPP_PORT..."
        "$LLAMACPP_BIN" -m "$MODEL_PATH" \
            --host 0.0.0.0 --port "$LLAMACPP_PORT" \
            -ngl 99 --parallel 1 -c "$MODEL_CTX_SIZE" \
            --no-cache-prompt --cache-ram 0 \
            > "$SERVER_LOG" 2>&1 &
        echo $! > "$SERVER_PIDFILE"
        log "  PID: $(cat "$SERVER_PIDFILE")"

        local READY=0 ELAPSED=0
        while [ "$ELAPSED" -lt "$SERVER_STARTUP_TIMEOUT" ]; do
            sleep 2; ELAPSED=$((ELAPSED + 2))
            if ! kill -0 "$(cat "$SERVER_PIDFILE" 2>/dev/null)" 2>/dev/null; then
                log "  [!] Server died at t=${ELAPSED}s (OOM?)"
                grep -E "error|OOM|failed|CUDA" "$SERVER_LOG" | tail -5 | sed 's/^/      /'
                kill_llamacpp; break
            fi
            local CODE
            CODE=$(curl -s "http://localhost:$LLAMACPP_PORT/v1/models" --max-time 3 \
                   -o /dev/null -w "%{http_code}" 2>/dev/null || true)
            if   [ "$CODE" = "200" ]; then READY=1; log "  [OK] HTTP 200 at t=${ELAPSED}s"; break
            elif [ "$CODE" = "503" ]; then log "  t=${ELAPSED}s: loading weights..."
            else                           log "  t=${ELAPSED}s: HTTP $CODE"; fi
        done

        if [ "$READY" = 0 ]; then
            log "  [FAIL] $MODEL_NAME — server did not start"
            SKIPPED_MODELS+=("llamacpp:$MODEL_NAME (server failed)")
            kill_llamacpp; continue
        fi

        if [ "$SKIP_SMOKE" = 1 ]; then
            log "  [SMOKE SKIP]"
        else
            if ! smoke_test "http://localhost:$LLAMACPP_PORT" "$MODEL_NAME"; then
                log "  [SMOKE FAIL] $MODEL_NAME — skipping"
                SKIPPED_MODELS+=("llamacpp:$MODEL_NAME (smoke failed)")
                kill_llamacpp; continue
            fi
            log "  [SMOKE PASS]"
        fi

        BENCH_MODELS+=("llamacpp:$i")
        echo "MODEL_START:llamacpp:${MODEL_NAME}:${MODEL_QUANT}:$(date +%s)" >> "$TIMING_LOG"

        local RUN_NUM=0
        local TOTAL_RUNS=$(( ${#GEN_LENGTHS[@]} * ${#PROMPT_LENGTHS[@]} ))
        for GEN in "${GEN_LENGTHS[@]}"; do
            for CTX in "${PROMPT_LENGTHS[@]}"; do
                RUN_NUM=$((RUN_NUM + 1))
                local ARTIFACT_DIR="$BASE_ARTIFACT/llamacpp/$MODEL_NAME/gen${GEN}/ctx${CTX}"
                mkdir -p "$ARTIFACT_DIR"
                cell_valid "$ARTIFACT_DIR/profile_export_aiperf.json" && \
                    { log "  [$RUN_NUM/$TOTAL_RUNS] prompt=$CTX gen=$GEN  [RESUME SKIP]"; continue; }
                log "  [$RUN_NUM/$TOTAL_RUNS] prompt=$CTX  gen=$GEN  reqs=$REQS"
                if ! ensure_llamacpp_alive "$MODEL_PATH" "$MODEL_CTX_SIZE" "$SERVER_LOG"; then
                    log "  [ABORT] Cannot recover server"
                    SKIPPED_MODELS+=("llamacpp:$MODEL_NAME (server unrecoverable at gen=$GEN ctx=$CTX)")
                    break 2
                fi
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
                [ "$RUN_NUM" -lt "$TOTAL_RUNS" ] && { log "  Cooldown ${COOLDOWN_COMBO}s..."; sleep "$COOLDOWN_COMBO"; }
            done
        done

        echo "MODEL_END:llamacpp:${MODEL_NAME}:${MODEL_QUANT}:$(date +%s)" >> "$TIMING_LOG"
        kill_llamacpp
        log "Cooling ${COOLDOWN_MODEL}s..."
        sleep "$COOLDOWN_MODEL"
    done
}

# ══════════════════════════════════════════════════════════════════════════════
# BACKEND: Ollama
# ══════════════════════════════════════════════════════════════════════════════
run_ollama() {
    banner "Backend: Ollama"
    command -v ollama &>/dev/null || { log "[SKIP] ollama not installed"; return; }

    # Free GPU memory from any stale llama-server before starting Ollama
    log "Stopping stale llama-server processes..."
    pkill -f "llama-server.*$LLAMACPP_PORT" 2>/dev/null || true
    sleep 5
    echo 3 | sudo tee /proc/sys/vm/drop_caches    > /dev/null 2>&1 || true
    echo 1 | sudo tee /proc/sys/vm/compact_memory > /dev/null 2>&1 || true
    sleep 3

    log "Ensuring Ollama daemon is running..."
    sudo systemctl start ollama 2>/dev/null || (OLLAMA_HOST=0.0.0.0 ollama serve &>/dev/null &)
    sleep 3

    local elapsed=0
    while [ "$elapsed" -lt 30 ]; do
        local code
        code=$(curl -s "http://localhost:$OLLAMA_PORT/api/tags" --max-time 3 \
               -o /dev/null -w "%{http_code}" 2>/dev/null || true)
        [ "$code" = "200" ] && log "  [OK] Ollama daemon ready" && break
        sleep 2; elapsed=$((elapsed + 2))
    done
    [ "$elapsed" -ge 30 ] && { log "[SKIP] Ollama daemon failed to start"; return; }

    for i in "${!MODEL_NAMES[@]}"; do
        local MODEL_NAME="${MODEL_NAMES[$i]}"
        local MODEL_QUANT="${MODEL_QUANTS[$i]}"
        local MODEL_PATH="${MODEL_PATHS[$i]}"
        local MODEL_TOKENIZER="${MODEL_TOKENIZERS[$i]}"
        local MODEL_CTX_SIZE="${MODEL_CTX_SIZES[$i]}"

        [[ -n "$ONLY_MODEL" && "${MODEL_NAME,,}" != *"${ONLY_MODEL,,}"* ]] && continue

        # Look up Ollama config for this model
        if [ -z "${OLLAMA_CFG[$MODEL_NAME]+x}" ]; then
            log "  [SKIP] No Ollama config for $MODEL_NAME"
            continue
        fi
        local tmpl_type="${OLLAMA_CFG[$MODEL_NAME]}"

        [ "$DRY_RUN" = 1 ] && { log "[DRY RUN] ollama: $MODEL_NAME  template=$tmpl_type"; continue; }

        # Resume: skip if all combos already done with valid data
        local missing=0
        for G in "${GEN_LENGTHS[@]}"; do
            for P in "${PROMPT_LENGTHS[@]}"; do
                cell_valid "$BASE_ARTIFACT/ollama/$MODEL_NAME/gen${G}/ctx${P}/profile_export_aiperf.json" \
                    || missing=$((missing + 1))
            done
        done
        if [ "$missing" = 0 ]; then
            log "  [RESUME SKIP] ollama/$MODEL_NAME — all combos done"
            BENCH_MODELS+=("ollama:$i")
            continue
        fi

        echo ""
        echo "  ┌─────────────────────────────────────────────────────┐"
        printf "  │  ollama / %-42s│\n" "$MODEL_NAME ($MODEL_QUANT)"
        printf "  │  template=%-42s│\n" "$tmpl_type  ctx=$MODEL_CTX_SIZE"
        echo "  └─────────────────────────────────────────────────────┘"

        # Import GGUF into Ollama — no fallback, error out if GGUF missing or import fails
        local model_tag
        if ! model_tag=$(import_ollama_model \
                "$MODEL_NAME" "$MODEL_PATH" "$tmpl_type" "$MODEL_CTX_SIZE"); then
            log "  [SKIP] $MODEL_NAME — GGUF import failed (see above)"
            SKIPPED_MODELS+=("ollama:$MODEL_NAME (GGUF import failed)")
            continue
        fi

        # Warm up: load model into GPU memory
        log "  Warmup (loading $model_tag into GPU)..."
        curl -s "http://localhost:$OLLAMA_PORT/api/generate" \
            -d "{\"model\":\"$model_tag\",\"prompt\":\"hi\",\"stream\":false,\"options\":{\"num_predict\":1}}" \
            --max-time 120 -o /dev/null 2>/dev/null || true

        if [ "$SKIP_SMOKE" = 1 ]; then
            log "  [SMOKE SKIP]"
        else
            if ! smoke_test "http://localhost:$OLLAMA_PORT" "$model_tag"; then
                log "  [SMOKE FAIL] $MODEL_NAME — skipping"
                SKIPPED_MODELS+=("ollama:$MODEL_NAME (smoke failed)")
                ollama stop "$model_tag" 2>/dev/null || true
                sleep 5; continue
            fi
            log "  [SMOKE PASS]"
        fi

        BENCH_MODELS+=("ollama:$i")
        echo "MODEL_START:ollama:${MODEL_NAME}:${MODEL_QUANT}:$(date +%s)" >> "$TIMING_LOG"

        local RUN_NUM=0
        local TOTAL_RUNS=$(( ${#GEN_LENGTHS[@]} * ${#PROMPT_LENGTHS[@]} ))
        for GEN in "${GEN_LENGTHS[@]}"; do
            for CTX in "${PROMPT_LENGTHS[@]}"; do
                RUN_NUM=$((RUN_NUM + 1))
                local ARTIFACT_DIR="$BASE_ARTIFACT/ollama/$MODEL_NAME/gen${GEN}/ctx${CTX}"
                mkdir -p "$ARTIFACT_DIR"
                cell_valid "$ARTIFACT_DIR/profile_export_aiperf.json" && \
                    { log "  [$RUN_NUM/$TOTAL_RUNS] prompt=$CTX gen=$GEN  [RESUME SKIP]"; continue; }
                log "  [$RUN_NUM/$TOTAL_RUNS] prompt=$CTX  gen=$GEN  reqs=$REQS"

                # Verify Ollama is still alive
                local code
                code=$(curl -s "http://localhost:$OLLAMA_PORT/api/tags" --max-time 5 \
                       -o /dev/null -w "%{http_code}" 2>/dev/null || true)
                if [ "$code" != "200" ]; then
                    log "  [!] Ollama not responding — aborting"
                    SKIPPED_MODELS+=("ollama:$MODEL_NAME (ollama died at gen=$GEN ctx=$CTX)")
                    break 2
                fi

                aiperf profile \
                    --model                         "$model_tag" \
                    --streaming \
                    --endpoint-type                 'chat' \
                    --url                           "http://localhost:$OLLAMA_PORT" \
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
                [ "$RUN_NUM" -lt "$TOTAL_RUNS" ] && { log "  Cooldown ${COOLDOWN_COMBO}s..."; sleep "$COOLDOWN_COMBO"; }
            done
        done

        echo "MODEL_END:ollama:${MODEL_NAME}:${MODEL_QUANT}:$(date +%s)" >> "$TIMING_LOG"
        log "Unloading $model_tag from GPU..."
        # OLLAMA_KEEP_ALIVE=0 ensures model is immediately evicted from GPU memory
        curl -s "http://localhost:$OLLAMA_PORT/api/generate" \
            -d "{\"model\":\"$model_tag\",\"keep_alive\":0,\"prompt\":\"\"}" \
            --max-time 10 -o /dev/null 2>/dev/null || true
        ollama stop "$model_tag" 2>/dev/null || true
        log "Cooling ${COOLDOWN_MODEL}s..."
        sleep "$COOLDOWN_MODEL"
    done
}

# ── Run backends ──────────────────────────────────────────────────────────────
banner "Running benchmarks (backend=$BACKEND)"

case "$BACKEND" in
    llamacpp) run_llamacpp ;;
    ollama)   run_ollama ;;
    both)
        run_llamacpp
        log "Backend cooldown ${COOLDOWN_BACKEND}s before Ollama..."
        sleep "$COOLDOWN_BACKEND"
        run_ollama
        ;;
esac

deactivate 2>/dev/null || true

# ── Stop tegrastats ───────────────────────────────────────────────────────────
if [ "$DRY_RUN" = 0 ]; then
    banner "Stop tegrastats"
    stop_tegrastats
fi

[ "$DRY_RUN" = 1 ] && banner "Dry run complete" && exit 0
[ "${#BENCH_MODELS[@]}" = 0 ] && echo "  No models benchmarked." && exit 1

# ── Generate report.md ────────────────────────────────────────────────────────
banner "Generating report.md"

SKIPPED_STR=""
for s in "${SKIPPED_MODELS[@]}"; do SKIPPED_STR="${SKIPPED_STR}${s}||"; done

python3 "$SCRIPT_DIR/generate_run_report_v1.py" "$BASE_ARTIFACT" "$TEGRA_LOG" "$TIMING_LOG" "$SKIPPED_STR"

banner "Done"
echo "  Artifacts : $BASE_ARTIFACT"
echo "  Report    : $BASE_ARTIFACT/report.md"
echo ""
echo "  Run again with Ollama:"
echo "    bash bench-non-reasoning.sh --backend ollama --resume $BASE_ARTIFACT"
echo ""
echo "  Dashboard (optional):"
echo "    source ~/venv/bin/activate"
echo "    AIPERF_DASHBOARD_HOST=0.0.0.0 aiperf plot $BASE_ARTIFACT --dashboard --port 8050"
echo ""
