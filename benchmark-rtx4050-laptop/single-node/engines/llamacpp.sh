#!/usr/bin/env bash
# llama.cpp CUDA engine helpers (sourced by benchmark.sh).

thinking_off_args() {
    local name="$1"
    case "$name" in
        # lfm*: Liquid chat template defaults enable_thinking=true
        qwen3.5-*|gemma4-*|ternary-bonsai-*|mellum*|smallthinker*|lfm*)
            echo --chat-template-kwargs '{"enable_thinking":false}'
            ;;
        *)
            echo ""
            ;;
    esac
}

kill_llamacpp() {
    if [ -f "$SERVER_PIDFILE" ]; then
        kill "$(cat "$SERVER_PIDFILE")" 2>/dev/null || true
        rm -f "$SERVER_PIDFILE"
    fi
    pkill -f "llama-server.*$LLAMACPP_PORT" 2>/dev/null || true
    sleep 3
}

launch_llamacpp() {
    local model_path="$1" ctx_size="$2" ngl="$3" srv_log="$4" model_name="${5:-}"
    # Fairness knobs mirrored across backends (see make_ollama_modelfile / write_tabby_config):
    #   parallel=1, ctx=max_seq, flash-attn on, greedy temp=0, ignore-eos, no prompt cache.
    ensure_cuda_env || true
    # shellcheck disable=SC2046
    "$LLAMACPP_BIN" -m "$model_path" --host 0.0.0.0 --port "$LLAMACPP_PORT" \
        -ngl "$ngl" --parallel 1 -c "$ctx_size" \
        -fa 1 --temp 0 --ignore-eos --no-cache-prompt --cache-ram 0 \
        $(thinking_off_args "$model_name") \
        >> "$srv_log" 2>&1 &
    echo $! > "$SERVER_PIDFILE"
}

ensure_llamacpp_alive() {
    local model_path="$1" ctx_size="$2" ngl="$3" srv_log="$4" model_name="${5:-}"
    local code
    code=$(curl -s "http://localhost:$LLAMACPP_PORT/v1/models" --max-time 3 \
           -o /dev/null -w "%{http_code}" 2>/dev/null || true)
    [ "$code" = "200" ] && return 0
    log "llama-server not responding (HTTP $code) — restarting..."
    kill_llamacpp
    launch_llamacpp "$model_path" "$ctx_size" "$ngl" "$srv_log" "$model_name"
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
            log "llama-server ready!"
            return 0
        fi
        sleep 2
    done
    log "llama-server timed out after ${SERVER_STARTUP_TIMEOUT}s"
    return 1
}

build_llamacpp() {
    # Always wire CUDA libs into LD_LIBRARY_PATH — needed at *runtime* too
    # (--skip-build still launches llama-server linked against libcudart.so.13).
    ensure_cuda_env || true
    if [ "$SKIP_BUILD" = 1 ]; then
        [ -x "$LLAMACPP_BIN" ] || { echo "ERROR: --skip-build passed but $LLAMACPP_BIN not found"; return 1; }
        if ldd "$LLAMACPP_BIN" 2>/dev/null | grep -qE 'libcudart\.so.*not found'; then
            echo "ERROR: llama-server cannot resolve libcudart (CUDA runtime not on LD_LIBRARY_PATH)."
            echo "       ensure_cuda_env failed — set CUDA_HOME or install nvidia cu13 wheels."
            return 1
        fi
        log "  llama-server (--skip-build): $LLAMACPP_BIN"
        log "  CUDA_HOME=${CUDA_HOME:-}  (runtime libs for llama-server)"
        return 0
    fi
    ensure_build_tools || return 1
    if ! command -v nvcc &>/dev/null; then
        echo "ERROR: nvcc not found after CUDA discovery."
        echo "       Install a CUDA toolkit, or put nvidia/cu13 wheels on PATH (e.g. prime-rl .venv)."
        return 1
    fi
    if [ -z "${CUDA_HOME:-}" ] || { [ ! -e "$CUDA_HOME/lib/libcudart.so" ] && [ ! -e "$CUDA_HOME/lib/libcudart.so.13" ] && [ ! -e "$CUDA_HOME/lib64/libcudart.so" ]; }; then
        echo "ERROR: nvcc is on PATH but libcudart was not found (incomplete CUDA toolkit)."
        echo "       Set CUDA_HOME to a full toolkit, or install nvidia-cuda-runtime via pip/uv."
        return 1
    fi
    log "  nvcc: $(command -v nvcc)  CUDA_HOME=${CUDA_HOME:-}"
    banner "Building llama.cpp ${LLAMACPP_REF} (CUDA SM_${CUDA_ARCH}, Release)"
    if [ ! -d "$LLAMACPP_SRC_DIR/.git" ]; then
        log "Cloning llama.cpp into $LLAMACPP_SRC_DIR..."
        git clone https://github.com/ggml-org/llama.cpp.git "$LLAMACPP_SRC_DIR"
    else
        ( cd "$LLAMACPP_SRC_DIR" && git fetch --tags --force ) || log "  git fetch skipped/offline"
    fi
    (
        cd "$LLAMACPP_SRC_DIR"
        git checkout -f "$LLAMACPP_REF"
        log "  llama.cpp at $(git describe --tags --always) ($(git rev-parse --short HEAD))"
    )
    # CUDA 13 rejects host GCC ≥16 (and allow-unsupported still breaks libstdc++).
    # Prefer micromamba gcc15 env or system gcc-15/14/13.
    _host_gcc=""
    _host_gxx=""
    if [ -x "$HOME/micromamba/envs/gcc15/bin/x86_64-conda-linux-gnu-gcc" ]; then
        _path_prepend "$HOME/micromamba/envs/gcc15/bin"
        export PATH
        _host_gcc="$HOME/micromamba/envs/gcc15/bin/x86_64-conda-linux-gnu-gcc"
        _host_gxx="$HOME/micromamba/envs/gcc15/bin/x86_64-conda-linux-gnu-g++"
    else
        for _g in /usr/bin/gcc-15 /usr/bin/gcc-14 /usr/bin/gcc-13; do
            if [ -x "$_g" ]; then
                _host_gcc="$_g"
                _host_gxx="${_g/gcc/g++}"
                break
            fi
        done
    fi
    CMAKE_HOST_ARGS=()
    CMAKE_CUDA_FLAG_ARGS=()
    if [ -n "$_host_gcc" ] && [ -x "$_host_gcc" ]; then
        log "  host C/C++: $_host_gcc ($("$_host_gcc" -dumpversion 2>/dev/null || true))"
        CMAKE_HOST_ARGS+=(-DCMAKE_C_COMPILER="$_host_gcc")
        if [ -x "$_host_gxx" ]; then
            CMAKE_HOST_ARGS+=(-DCMAKE_CXX_COMPILER="$_host_gxx")
            # nvcc must use g++ as host linker (libstdc++ / __cxa_guard_*)
            CMAKE_HOST_ARGS+=(-DCMAKE_CUDA_HOST_COMPILER="$_host_gxx")
            export CXX="$_host_gxx"
        fi
        export CC="$_host_gcc"
    else
        log "  WARN: no GCC ≤15 found — trying nvcc -allow-unsupported-compiler (may fail)"
        CMAKE_CUDA_FLAG_ARGS+=(-DCMAKE_CUDA_FLAGS="-allow-unsupported-compiler")
    fi
    # Clean stale CMake cache if host compiler / CUDA root changed
    rm -f "$LLAMACPP_SRC_DIR/build/CMakeCache.txt"
    _nvml_inc=""
    if [ -f "$HOME/.local/cuda-extras/usr/include/nvml.h" ]; then
        _nvml_inc="$HOME/.local/cuda-extras/usr/include"
    elif [ -f /usr/include/nvml.h ]; then
        _nvml_inc="/usr/include"
    fi
    if [ -n "$_nvml_inc" ]; then
        CMAKE_CUDA_FLAG_ARGS+=(-DCMAKE_CUDA_FLAGS="${CMAKE_CUDA_FLAGS:-} -I${_nvml_inc}")
        CMAKE_HOST_ARGS+=(-DCMAKE_CXX_FLAGS="${CMAKE_CXX_FLAGS:-} -I${_nvml_inc}")
    fi
    cmake -S "$LLAMACPP_SRC_DIR" -B "$LLAMACPP_SRC_DIR/build" \
        -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_COMPILER="${CMAKE_CUDA_COMPILER:-$(command -v nvcc)}" \
        ${CUDAToolkit_ROOT:+-DCUDAToolkit_ROOT="$CUDAToolkit_ROOT"} \
        ${CUDA_HOME:+-DCUDA_TOOLKIT_ROOT_DIR="$CUDA_HOME"} \
        "${CMAKE_CUDA_FLAG_ARGS[@]}" \
        "${CMAKE_HOST_ARGS[@]}"
    cmake --build "$LLAMACPP_SRC_DIR/build" --config Release -j"$(nproc)" --target llama-server
    unset _host_gcc _host_gxx _g _nvml_inc CMAKE_HOST_ARGS CMAKE_CUDA_FLAG_ARGS
    [ -x "$LLAMACPP_BIN" ] || { echo "ERROR: build finished but $LLAMACPP_BIN not found"; return 1; }
    log "  Build OK: $LLAMACPP_BIN  (pinned $LLAMACPP_REF ↔ Ollama v${REQUIRED_OLLAMA_VERSION})"
    return 0
}
