#!/usr/bin/env bash
# Shared helpers for RTX 4050 single-node benchmark (sourced by benchmark.sh).
# Expects: set -euo pipefail already; SCRIPT_DIR may be unset until caller sets it.

# ── Bootstrap PATH (user-local + common toolchains; runs again inside tmux) ───
mkdir -p "$HOME/.local/bin"
_path_prepend() {
    case ":$PATH:" in *":$1:"*) ;; *) PATH="$1${PATH:+:$PATH}" ;; esac
}
_path_prepend "$HOME/.local/bin"
_path_prepend "$HOME/.local/ollama/bin"
[ -d "$HOME/micromamba/envs/tools/bin" ] && _path_prepend "$HOME/micromamba/envs/tools/bin"
# pip/uv CUDA nvcc (prime-rl / nvidia-cu13 wheels)
for _cuda_bin in \
    "$HOME/Data/prime-rl/.venv/lib/python3.12/site-packages/nvidia/cu13/bin" \
    "$HOME/Data/smolbenchmark/venv/lib/python3.12/site-packages/nvidia/cu13/bin"
do
    [ -x "$_cuda_bin/nvcc" ] && _path_prepend "$_cuda_bin" && break
done
export PATH
unset _cuda_bin

# ── Resolve Python / hf / aiperf venv ─────────────────────────────────────────
VENV_DIR="${VENV_DIR:-}"
if [ -z "$VENV_DIR" ]; then
    for cand in \
        "$HOME/Data/smolbenchmark/venv" \
        "$HOME/Desktop/smolbenchmark/venv" \
        "$HOME/smolbenchmark/venv" \
        "$HOME/venv" \
        "$HOME/aiperf-env"
    do
        if [ -d "$cand/bin" ]; then
            VENV_DIR="$cand"
            break
        fi
    done
fi
if [ -n "$VENV_DIR" ] && [ -f "$VENV_DIR/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
    _path_prepend "$VENV_DIR/bin"
    export PATH
fi

HF_CLI="${HF_CLI:-$(command -v hf || true)}"
AIPERF_BIN="${AIPERF_BIN:-$(command -v aiperf || true)}"

log() { echo "  [$(date +%H:%M:%S)] $*"; }
banner() { echo ""; echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"; echo "  $*"; echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"; }

ensure_tmux() {
    command -v tmux &>/dev/null && return 0
    log "tmux not found — installing user-local copy..."
    local debdir tmp
    tmp=$(mktemp -d)
    debdir="$HOME/.local/tmux-root"
    mkdir -p "$debdir" "$HOME/.local/bin"
    (
        cd "$tmp"
        apt-get download tmux libevent-core-2.1-7t64 libtinfo6 >/dev/null 2>&1 \
            || apt-get download tmux >/dev/null 2>&1 \
            || true
        shopt -s nullglob
        for deb in ./*.deb; do dpkg-deb -x "$deb" "$debdir"; done
    )
    rm -rf "$tmp"
    if [ ! -x "$debdir/usr/bin/tmux" ]; then
        echo "ERROR: could not install tmux (no sudo). Install: sudo apt install tmux"
        return 1
    fi
    # wrapper (never overwrite the ELF via a symlink follow)
    printf '%s\n' '#!/bin/bash' \
        'export LD_LIBRARY_PATH="$HOME/.local/tmux-root/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"' \
        'exec "$HOME/.local/tmux-root/usr/bin/tmux" "$@"' \
        > "$HOME/.local/bin/tmux"
    chmod +x "$HOME/.local/bin/tmux"
    command -v tmux &>/dev/null
}

# Point CMake at pip/uv NVIDIA CUDA toolkit wheels when system CUDA is missing.
ensure_cuda_env() {
    if [ -n "${CUDA_HOME:-}" ] && [ -f "${CUDA_HOME}/lib64/libcudart.so" -o -f "${CUDA_HOME}/lib/libcudart.so" -o -f "${CUDA_HOME}/lib/libcudart.so.13" ]; then
        return 0
    fi
    local root=""
    for cand in \
        "$HOME/Data/prime-rl/.venv/lib/python3.12/site-packages/nvidia/cu13" \
        "$HOME/Data/smolbenchmark/venv/lib/python3.12/site-packages/nvidia/cu13" \
        "${VENV_DIR:-}/lib/python3.12/site-packages/nvidia/cu13"
    do
        if [ -x "$cand/bin/nvcc" ] && [ -e "$cand/lib/libcudart.so" -o -e "$cand/lib/libcudart.so.13" ]; then
            root="$cand"
            break
        fi
    done
    [ -n "$root" ] || return 1
    export CUDA_HOME="$root"
    export CUDAToolkit_ROOT="$root"
    export CUDACXX="$root/bin/nvcc"
    export CMAKE_CUDA_COMPILER="$root/bin/nvcc"
    _path_prepend "$root/bin"
    export PATH
    export LIBRARY_PATH="$root/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
    export LD_LIBRARY_PATH="$root/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    # Pip wheels ship versioned sonames only (libcudart.so.13). CMake's
    # FindCUDAToolkit looks for unversioned libcudart.so — create them.
    if [ -d "$root/lib" ]; then
        (
            cd "$root/lib"
            shopt -s nullglob
            for sover in ./*.so.[0-9]*; do
                base=$(echo "$sover" | sed -E 's/\.so\.[0-9].*/.so/')
                [ -e "$base" ] || ln -sfn "$(basename "$sover")" "$base"
            done
        )
        mkdir -p "$root/lib64" "$root/lib64/stubs" "$root/lib/stubs"
        [ -e "$root/lib64/libcudart.so" ] || ln -sfn ../lib/libcudart.so "$root/lib64/libcudart.so" 2>/dev/null || true
        # CUDA::cuda_driver — pip wheels omit driver stubs; point at system libcuda
        local sys_cuda=""
        for cand in /usr/lib/x86_64-linux-gnu/libcuda.so /usr/lib64/libcuda.so; do
            [ -e "$cand" ] && sys_cuda="$cand" && break
        done
        if [ -n "$sys_cuda" ]; then
            [ -e "$root/lib64/stubs/libcuda.so" ] || ln -sfn "$sys_cuda" "$root/lib64/stubs/libcuda.so"
            [ -e "$root/lib/stubs/libcuda.so" ] || ln -sfn "$sys_cuda" "$root/lib/stubs/libcuda.so"
            [ -e "$root/lib/libcuda.so" ] || ln -sfn "$sys_cuda" "$root/lib/libcuda.so"
            # Linker looks for libcuda.so.1 (driver SONAME)
            local sys_cuda1="${sys_cuda}.1"
            [ -e "$sys_cuda1" ] || sys_cuda1="$sys_cuda"
            [ -e "$root/lib/libcuda.so.1" ] || ln -sfn "$sys_cuda1" "$root/lib/libcuda.so.1"
            [ -e "$root/lib64/stubs/libcuda.so.1" ] || ln -sfn "$sys_cuda1" "$root/lib64/stubs/libcuda.so.1"
            export LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:$root/lib:$root/lib64/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"
            export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:$root/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        fi
    fi
    # nvml.h (llama.cpp CUDA) — often missing from pip CUDA wheels
    if [ ! -f /usr/include/nvml.h ] && [ ! -f "$HOME/.local/cuda-extras/usr/include/nvml.h" ]; then
        log "  fetching nvml.h (libnvidia-ml-dev) user-local..."
        local tmp
        tmp=$(mktemp -d)
        ( cd "$tmp" && apt-get download libnvidia-ml-dev >/dev/null 2>&1 || true
          mkdir -p "$HOME/.local/cuda-extras"
          shopt -s nullglob
          for deb in "$tmp"/*.deb; do dpkg-deb -x "$deb" "$HOME/.local/cuda-extras"; done
        )
        rm -rf "$tmp"
    fi
    if [ -f "$HOME/.local/cuda-extras/usr/include/nvml.h" ]; then
        export CPATH="$HOME/.local/cuda-extras/usr/include${CPATH:+:$CPATH}"
        export C_INCLUDE_PATH="$HOME/.local/cuda-extras/usr/include${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
        export CPLUS_INCLUDE_PATH="$HOME/.local/cuda-extras/usr/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
    fi
    log "  CUDA_HOME=$CUDA_HOME (pip nvidia/cu13)"
    return 0
}

ensure_build_tools() {
    # cmake / ninja / git — prefer venv or micromamba tools; install into venv via uv when possible
    if ! command -v cmake &>/dev/null; then
        log "cmake missing — installing into venv via uv/pip..."
        if command -v uv &>/dev/null && [ -n "${VENV_DIR:-}" ]; then
            uv pip install cmake ninja
        elif [ -n "${VENV_DIR:-}" ]; then
            pip install cmake ninja
        else
            echo "ERROR: cmake not found and no venv to install into"
            return 1
        fi
    fi
    if ! command -v ninja &>/dev/null; then
        log "ninja missing — installing into venv..."
        if command -v uv &>/dev/null; then uv pip install ninja
        else pip install ninja; fi
    fi
    if ! command -v git &>/dev/null; then
        if [ -x "$HOME/micromamba/envs/tools/bin/git" ]; then
            _path_prepend "$HOME/micromamba/envs/tools/bin"
            export PATH
        else
            echo "ERROR: git not found (needed to clone/checkout llama.cpp)"
            return 1
        fi
    fi
    command -v cmake &>/dev/null && command -v ninja &>/dev/null && command -v git &>/dev/null
}


# ── Power + VRAM + Temp + Clock monitoring via nvidia-smi ─────────────────────
start_combo_power() {
    local artifact_dir="$1"
    [ "$NO_POWER" = 1 ] && return
    [ "$DRY_RUN" = 1 ] && return
    if ! command -v nvidia-smi &>/dev/null; then
        log "nvidia-smi not found — skipping GPU telemetry"
        return
    fi
    [ -f "$POWER_PIDFILE" ] && kill "$(cat "$POWER_PIDFILE")" 2>/dev/null || true
    rm -f "$POWER_PIDFILE"
    nvidia-smi --query-gpu=timestamp,power.draw,temperature.gpu,clocks.sm,memory.used \
        --format=csv,noheader,nounits -lms 50 \
        > "$artifact_dir/nvidia_smi.log" 2>/dev/null &
    echo $! > "$POWER_PIDFILE"
}

stop_combo_power() {
    [ "$NO_POWER" = 1 ] && return
    if [ -f "$POWER_PIDFILE" ]; then
        kill "$(cat "$POWER_PIDFILE")" 2>/dev/null || true
        rm -f "$POWER_PIDFILE"
    fi
}

# ── System RAM RSS sampling (KB) every 50 ms ──────────────────────────────────
start_combo_rss() {
    local artifact_dir="$1" target_pid="$2"
    [ "$DRY_RUN" = 1 ] && return
    [ -z "$target_pid" ] && return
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

# ── Shared smoke / cleanup ────────────────────────────────────────────────────
smoke_test() {
    local port="$1" model_tag="$2"
    local resp
    resp=$(curl -sf --max-time 60 "http://localhost:$port/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "{\"model\":\"$model_tag\",\"messages\":[{\"role\":\"user\",\"content\":\"Say OK.\"}],\"max_tokens\":8}" 2>/dev/null || true)
    if echo "$resp" | grep -q '"choices"'; then
        log "Smoke test passed"
        return 0
    fi
    log "Smoke test FAILED: $resp"
    return 1
}

kill_all_servers() {
    kill_llamacpp
    kill_tabby
}

server_pid_for_rss() {
    local backend="$1"
    case "$backend" in
        llamacpp)
            [ -f "$SERVER_PIDFILE" ] && cat "$SERVER_PIDFILE"
            ;;
        exllamav3)
            [ -f "$TABBY_PIDFILE" ] && cat "$TABBY_PIDFILE"
            ;;
        ollama)
            pgrep -f "ollama (runner|serve)" 2>/dev/null | head -1 || true
            ;;
    esac
}

resolve_backends() {
    case "$BACKEND_FILTER" in
        all) echo "llamacpp ollama exllamav3" ;;
        *)   echo "$BACKEND_FILTER" ;;
    esac
}

# Block until GPU junction temp is at or below max_c (default 38°C).
wait_gpu_temp_max() {
    local max_c="${1:-38}"
    local t
    while true; do
        t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
        t=${t%.*}
        if [ -n "$t" ] && [ "$t" -le "$max_c" ] 2>/dev/null; then
            log "GPU temp ${t}°C (<= ${max_c}°C)"
            return 0
        fi
        log "GPU temp ${t:-?}°C — waiting for <= ${max_c}°C..."
        sleep 30
    done
}

backend_needs_gguf() {
    case "$1" in llamacpp|ollama) return 0 ;; *) return 1 ;; esac
}
backend_needs_exl3() {
    case "$1" in exllamav3) return 0 ;; *) return 1 ;; esac
}
backend_port() {
    case "$1" in
        llamacpp)  echo "$LLAMACPP_PORT" ;;
        ollama)    echo "$OLLAMA_PORT" ;;
        exllamav3) echo "$TABBY_PORT" ;;
        *)         echo "0" ;;
    esac
}
backend_label() {
    case "$1" in
        llamacpp)  echo "llama.cpp" ;;
        ollama)    echo "ollama" ;;
        exllamav3) echo "exllamav3" ;;
        *)         echo "$1" ;;
    esac
}
