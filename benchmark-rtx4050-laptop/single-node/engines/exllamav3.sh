#!/usr/bin/env bash
# ExLlamaV3 / TabbyAPI engine helpers (sourced by benchmark.sh).

kill_tabby() {
    if [ -f "$TABBY_PIDFILE" ]; then
        local tpid
        tpid=$(cat "$TABBY_PIDFILE" 2>/dev/null || true)
        if [ -n "$tpid" ]; then
            kill "$tpid" 2>/dev/null || true
            # Also kill children of the Tabby process group if still alive
            pkill -P "$tpid" 2>/dev/null || true
        fi
        rm -f "$TABBY_PIDFILE"
    fi
    if command -v fuser &>/dev/null; then
        fuser -k "${TABBY_PORT}/tcp" 2>/dev/null || true
    elif command -v lsof &>/dev/null; then
        lsof -ti ":${TABBY_PORT}" 2>/dev/null | xargs -r kill 2>/dev/null || true
    fi
    sleep 3
}

write_tabby_config() {
    local model_subdir="$1" ctx_size="$2" cfg_path="$3"
    # Mirror llama.cpp/Ollama: same max ctx, greedy sampling (temp 0).
    # cache_mode FP16 ≈ llama.cpp default KV; single-slot via max_batch_size 1.
    cat > "$cfg_path" <<EOF
network:
  host: 127.0.0.1
  port: ${TABBY_PORT}
  disable_auth: true
  api_servers: ["OAI"]
  web_ui: false
logging:
  log_prompt: false
  log_generation_params: false
  log_requests: false
  log_live_status: false
model:
  model_dir: ${EXL3_DIR}
  model_name: ${model_subdir}
  max_seq_len: ${ctx_size}
  cache_size: ${ctx_size}
  cache_mode: FP16
  max_batch_size: 1
  prompt_template: null
  use_generation_config: false
sampling:
  # TabbyAPI ≥ recent: inline overrides must be {override: ...} maps
  temperature:
    override: 0
  top_p:
    override: 1.0
  top_k:
    override: 0
  min_p:
    override: 0
EOF
}

launch_tabby() {
    local model_subdir="$1" ctx_size="$2" srv_log="$3"
    local cfg="/tmp/tabby_config_rtx4050.yml"
    write_tabby_config "$model_subdir" "$ctx_size" "$cfg"
    (
        cd "$TABBYAPI_DIR"
        # shellcheck disable=SC1091
        source "$TABBY_VENV/bin/activate"
        export CONFIG_PATH="$cfg"
        # Tabby reads config.yml in cwd by default — symlink/copy
        cp "$cfg" "$TABBYAPI_DIR/config.yml"
        python main.py
    ) >> "$srv_log" 2>&1 &
    echo $! > "$TABBY_PIDFILE"
}

ensure_tabby_alive() {
    local model_subdir="$1" ctx_size="$2" srv_log="$3"
    local code
    code=$(curl -s "http://localhost:$TABBY_PORT/v1/models" --max-time 3 \
           -o /dev/null -w "%{http_code}" 2>/dev/null || true)
    [ "$code" = "200" ] && return 0
    log "TabbyAPI not responding (HTTP $code) — (re)starting..."
    kill_tabby
    launch_tabby "$model_subdir" "$ctx_size" "$srv_log"
    local deadline=$(($(date +%s) + SERVER_STARTUP_TIMEOUT))
    while [ "$(date +%s)" -lt "$deadline" ]; do
        local pid; pid=$(cat "$TABBY_PIDFILE" 2>/dev/null || echo "")
        if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
            log "TabbyAPI crashed during startup — see $srv_log"
            return 1
        fi
        code=$(curl -s "http://localhost:$TABBY_PORT/v1/models" --max-time 2 \
               -o /dev/null -w "%{http_code}" 2>/dev/null || true)
        if [ "$code" = "200" ]; then
            log "TabbyAPI ready!"
            return 0
        fi
        sleep 2
    done
    log "TabbyAPI timed out after ${SERVER_STARTUP_TIMEOUT}s"
    return 1
}

exl3_model_dir() {
    local name="$1"
    echo "$EXL3_DIR/$name"
}

exl3_ready() {
    local name="$1" d
    d=$(exl3_model_dir "$name")
    # EXL3 packs usually contain *.safetensors + config
    [ -d "$d" ] || return 1
    find "$d" -maxdepth 2 -type f \( -name '*.safetensors' -o -name 'config.json' \) | head -1 | grep -q .
}

ensure_tabbyapi() {
    if [ ! -d "$TABBYAPI_DIR/.git" ] && [ ! -f "$TABBYAPI_DIR/main.py" ]; then
        banner "Cloning TabbyAPI into $TABBYAPI_DIR"
        git clone https://github.com/theroyallab/tabbyAPI.git "$TABBYAPI_DIR"
    fi
    # Official Tabby install: venv + pip install -U .[cu12] (prebuilt torch+exllamav3 wheels).
    TABBY_VENV="$TABBYAPI_DIR/venv"
    _tabby_ok=0
    if [ -x "$TABBY_VENV/bin/python" ] \
        && "$TABBY_VENV/bin/python" -c "from exllamav3.ext import exllamav3_ext" 2>/dev/null; then
        _tabby_ok=1
    fi
    if [ "$_tabby_ok" != 1 ]; then
        banner "Installing TabbyAPI via official .[cu12] (prebuilt ExLlamaV3 wheel)"
        mkdir -p "$TABBYAPI_DIR"
        if [ ! -x "$TABBY_VENV/bin/python" ]; then
            if command -v uv &>/dev/null; then
                ( cd "$TABBYAPI_DIR" && uv venv venv -p 3.12 ) || uv venv "$TABBY_VENV" --python 3.12
            else
                python3 -m venv "$TABBY_VENV"
            fi
        fi
        if command -v uv &>/dev/null; then
            ( cd "$TABBYAPI_DIR" && uv pip install -U ".[cu12]" )
        else
            # shellcheck disable=SC1091
            source "$TABBY_VENV/bin/activate"
            pip install -U pip wheel
            ( cd "$TABBYAPI_DIR" && pip install -U ".[cu12]" )
        fi
        if [ -n "${VENV_DIR:-}" ] && [ -f "$VENV_DIR/bin/activate" ]; then
            # shellcheck disable=SC1091
            source "$VENV_DIR/bin/activate"
        fi
    fi
    # Wheel lags main for new EXL3 dtypes (U16) and Ling gated-delta layouts — upgrade unless disabled.
    if command -v uv &>/dev/null; then
        # tokenizers 1.x removed Tokenizer.no_truncation() that exllamav3 1.7.x still calls
        uv pip install --python "$TABBY_VENV/bin/python" 'tokenizers>=0.21.0,<0.22.0' 2>/dev/null || true
    fi
    if [ "${EXLLAMAV3_GIT:-1}" = "1" ] && command -v uv &>/dev/null; then
        export PATH="${HOME}/micromamba/envs/tools/bin:/usr/bin:/bin:${PATH}"
        log "  Upgrading exllamav3 from GitHub (EXLLAMAV3_GIT=1; needs git + github.com)..."
        if ! uv pip install --python "$TABBY_VENV/bin/python" -U \
            "exllamav3 @ git+https://github.com/turboderp-org/exllamav3.git" 2>/tmp/exllama_git_upgrade.log; then
            log "  WARN: exllamav3 git upgrade failed — see /tmp/exllama_git_upgrade.log (using PyPI wheel)"
            uv pip install --python "$TABBY_VENV/bin/python" -U exllamav3 2>/dev/null || true
        fi
    fi
    if ! "$TABBY_VENV/bin/python" -c "from exllamav3.ext import exllamav3_ext" 2>/tmp/exllama_import.log; then
        return 1
    fi
    if [ "${EXLLAMAV3_PATCH_TABBY:-1}" = "1" ] && [ -f "$SCRIPT_DIR/scripts/patch_tabby_exllamav3.py" ]; then
        if ! "$TABBY_VENV/bin/python" "$SCRIPT_DIR/scripts/patch_tabby_exllamav3.py" "$TABBY_VENV/bin/python" 2>/tmp/exllama_patch.log; then
            log "  WARN: patch_tabby_exllamav3.py failed — see /tmp/exllama_patch.log"
        else
            log "  $(head -1 /tmp/exllama_patch.log)"
        fi
    fi
    _exv=$("$TABBY_VENV/bin/python" -c "import importlib.metadata as m; print(m.version('exllamav3'))" 2>/dev/null || echo unknown)
    log "  TabbyAPI: $TABBYAPI_DIR (venv=$TABBY_VENV, exllamav3=${_exv})"
    log "  EXL3 dir: $EXL3_DIR"
    mkdir -p "$EXL3_DIR"
    return 0
}
