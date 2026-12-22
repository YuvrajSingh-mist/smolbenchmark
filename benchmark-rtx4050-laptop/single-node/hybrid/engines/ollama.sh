#!/usr/bin/env bash
# Ollama engine helpers (sourced by benchmark.sh).

ensure_ollama_installed() {
    local ver="$REQUIRED_OLLAMA_VERSION"
    local prefix="$HOME/.local/ollama"
    local bin="$prefix/bin/ollama"
    _path_prepend "$prefix/bin"
    export PATH

    if command -v ollama &>/dev/null; then
        local cur
        cur=$(ollama --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1 || true)
        if [ "$cur" = "$ver" ]; then
            log "  ollama: v$cur (already pinned)"
            return 0
        fi
        log "  ollama v${cur:-unknown} != required v${ver} — reinstalling user-local pin..."
    else
        log "  ollama not found — installing v${ver} to $prefix (no sudo)..."
    fi

    local url="https://github.com/ollama/ollama/releases/download/v${ver}/ollama-linux-amd64.tar.zst"
    local tmp
    tmp=$(mktemp -d)
    if ! command -v zstd &>/dev/null && ! command -v pzstd &>/dev/null; then
        # try user-local zstd from micromamba tools or apt-get download
        if [ -x "$HOME/micromamba/envs/tools/bin/zstd" ]; then
            _path_prepend "$HOME/micromamba/envs/tools/bin"
            export PATH
        else
            log "  fetching zstd (user-local) for extract..."
            ( cd "$tmp" && apt-get download zstd libzstd1 >/dev/null 2>&1 || true
              mkdir -p "$HOME/.local/zstd-root"
              shopt -s nullglob
              for deb in "$tmp"/*.deb; do dpkg-deb -x "$deb" "$HOME/.local/zstd-root"; done
            )
            if [ -x "$HOME/.local/zstd-root/usr/bin/zstd" ]; then
                printf '%s\n' '#!/bin/bash' \
                    'export LD_LIBRARY_PATH="$HOME/.local/zstd-root/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"' \
                    'exec "$HOME/.local/zstd-root/usr/bin/zstd" "$@"' \
                    > "$HOME/.local/bin/zstd"
                chmod +x "$HOME/.local/bin/zstd"
            fi
        fi
    fi
    if ! command -v zstd &>/dev/null; then
        echo "ERROR: zstd required to unpack Ollama. Install: sudo apt install zstd"
        rm -rf "$tmp"
        return 1
    fi

    log "  Downloading $url ..."
    if ! curl -fsSL --retry 3 -o "$tmp/ollama.tar.zst" "$url"; then
        echo "ERROR: failed to download Ollama v${ver}"
        rm -rf "$tmp"
        return 1
    fi
    rm -rf "$prefix"
    mkdir -p "$prefix"
    zstd -d -c "$tmp/ollama.tar.zst" | tar -x -C "$prefix"
    rm -rf "$tmp"
    # tarball layout is usually bin/ollama or ./ollama
    if [ -x "$prefix/bin/ollama" ]; then
        :
    elif [ -x "$prefix/ollama" ]; then
        mkdir -p "$prefix/bin"
        mv "$prefix/ollama" "$prefix/bin/ollama"
    else
        local found
        found=$(find "$prefix" -type f -name ollama | head -1 || true)
        [ -n "$found" ] || { echo "ERROR: ollama binary missing after extract"; return 1; }
        mkdir -p "$prefix/bin"
        mv "$found" "$prefix/bin/ollama"
    fi
    chmod +x "$prefix/bin/ollama"
    ln -sfn "$prefix/bin/ollama" "$HOME/.local/bin/ollama"
    _path_prepend "$prefix/bin"
    export PATH

    local got
    got=$(ollama --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1 || true)
    if [ "$got" != "$ver" ]; then
        echo "ERROR: installed ollama reports '${got:-none}', expected v${ver}"
        return 1
    fi
    log "  ollama: v${got} installed at $prefix/bin/ollama"
    ensure_ollama_ignore_eos_wrapper || true
    return 0
}

ollama_template_type() {
    local name="$1"
    case "$name" in
        lfm*)                 echo "lfm" ;;
        gemma*|ministral*)    echo "gemma" ;;
        granite*)             echo "chatml" ;;
        gpt-oss*|gpt*)
                              echo "chatml" ;;
        qwen*|ternary-bonsai*|trinity*|ling*|smallthinker*|mellum*|olmoe*|nemotron*)
                              echo "chatml" ;;
        *)                    echo "chatml" ;;
    esac
}

# Ollama vendors llama-server under ~/.local/ollama/lib/ollama/. Stock Ollama
# has no ignore-eos API and otherwise stops on EOG → OSL << GEN (unfair vs
# llama.cpp --ignore-eos). Wrap that binary to inject --ignore-eos.
ensure_ollama_ignore_eos_wrapper() {
    local dir="$HOME/.local/ollama/lib/ollama"
    local bin="$dir/llama-server"
    local orig="$dir/llama-server.ollama-orig"
    [ -e "$bin" ] || [ -e "$orig" ] || {
        log "  WARN: ollama llama-server not found yet — wrapper deferred"
        return 0
    }
    # Preserve the real binary once
    if [ -f "$bin" ] && [ ! -f "$orig" ]; then
        if head -c 2 "$bin" | grep -q '#!'; then
            log "  WARN: $bin is already a script and no .ollama-orig — leave as-is"
            return 0
        fi
        cp -a "$bin" "$orig"
    fi
    [ -x "$orig" ] || { log "  ERROR: missing $orig"; return 1; }
    cat > "$bin" <<'WRAP'
#!/bin/bash
# smolbenchmark: fair OSL vs llama.cpp — always pass --ignore-eos.
ORIG="$(dirname "$0")/llama-server.ollama-orig"
for a in "$@"; do
  if [ "$a" = "--ignore-eos" ]; then
    exec "$ORIG" "$@"
  fi
done
exec "$ORIG" --ignore-eos "$@"
WRAP
    chmod +x "$bin"
    log "  ollama llama-server: --ignore-eos wrapper installed"
}

ensure_ollama_running() {
    ensure_ollama_ignore_eos_wrapper || true
    local code
    code=$(curl -s "http://localhost:$OLLAMA_PORT/api/tags" --max-time 3 \
           -o /dev/null -w "%{http_code}" 2>/dev/null || true)
    if [ "$code" = "200" ]; then
        return 0
    fi
    log "Starting ollama serve..."
    # OLLAMA_FLASH_ATTENTION=1 mirrors llama.cpp -fa 1 for fair decode throughput.
    OLLAMA_FLASH_ATTENTION=1 OLLAMA_HOST=0.0.0.0 ollama serve >/tmp/blog_bench_rtx4050_ollama.log 2>&1 &
    local deadline=$(($(date +%s) + 60))
    while [ "$(date +%s)" -lt "$deadline" ]; do
        code=$(curl -s "http://localhost:$OLLAMA_PORT/api/tags" --max-time 2 \
               -o /dev/null -w "%{http_code}" 2>/dev/null || true)
        [ "$code" = "200" ] && { log "ollama ready"; return 0; }
        sleep 2
    done
    log "ollama failed to start — see /tmp/blog_bench_rtx4050_ollama.log"
    return 1
}

make_ollama_modelfile() {
    local gguf_path="$1" tmpl_type="$2" ctx_size="$3" model_name="$4" ngl="${5:-99}"

    # Shared with llama.cpp / Tabby: same ctx window, greedy decoding (temp 0).
    # num_keep -1 keeps the full prompt (no aggressive truncation).
    # Output length: aiperf --output-tokens-mean MUST be sent as OpenAI
    # `max_tokens` (--use-legacy-max-tokens in benchmark.sh); Ollama 0.40.x
    # ignores `max_completion_tokens`. Ignore-EOS: wrapper on vendored
    # llama-server (ensure_ollama_ignore_eos_wrapper). Do NOT set PARAMETER
    # stop — string stops still truncate before max_tokens even with ignore-eos.
    printf 'FROM %s\nPARAMETER num_ctx %s\nPARAMETER num_keep -1\nPARAMETER temperature 0\nPARAMETER top_p 1\nPARAMETER top_k 0\n' \
        "$gguf_path" "$ctx_size"
    # Mirror llama.cpp -ngl (layer offload). Always emit num_gpu (including 99) so
    # Ollama does not silently auto-offload --suite gpu models onto CPU.
    if [ -n "$ngl" ]; then
        printf 'PARAMETER num_gpu %s\n' "$ngl"
    fi

    # NOTE: Ollama v0.40.22 (our pin) rejects `PARAMETER think` ("unknown parameter").
    # Thinking-off for qwen/gemma/etc. is handled on the llama.cpp side via
    # --chat-template-kwargs; do not emit think here or `ollama create` fails.

    case "$tmpl_type" in
        chatml)
            cat <<'TMPL'
TEMPLATE """{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ if .Prompt }}<|im_start|>user
{{ .Prompt }}<|im_end|>
{{ end }}<|im_start|>assistant
{{ .Response }}<|im_end|>"""
TMPL
            ;;
        lfm)
            cat <<'TMPL'
TEMPLATE """<|startoftext|>{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ if .Prompt }}<|im_start|>user
{{ .Prompt }}<|im_end|>
{{ end }}<|im_start|>assistant
{{ .Response }}<|im_end|>"""
TMPL
            ;;
        gemma)
            cat <<'TMPL'
TEMPLATE """{{ if .Prompt }}<start_of_turn>user
{{ if .System }}{{ .System }}

{{ end }}{{ .Prompt }}<end_of_turn>
<start_of_turn>model
{{ end }}{{ .Response }}<end_of_turn>"""
TMPL
            ;;
        *)
            log "  [ERROR] Unknown Ollama template type: $tmpl_type" >&2
            return 1
            ;;
    esac
}

import_ollama_model() {
    local model_name="$1" gguf_path="$2" ctx_size="$3" ngl="${4:-99}"
    local import_tag="local-${model_name}"
    local tmpl_type
    tmpl_type=$(ollama_template_type "$model_name")

    if [ ! -f "$gguf_path" ]; then
        log "  [FAIL] GGUF not found: $gguf_path" >&2
        return 1
    fi

    log "  Importing GGUF as $import_tag (template=$tmpl_type, num_gpu=$ngl)…" >&2
    # Drop stale tag so ollama create always picks up the current Modelfile (e.g. hybrid num_gpu).
    ollama rm "$import_tag" >/dev/null 2>&1 || true
    local tmp_modelfile="/tmp/ollama_modelfile_${model_name}"
    make_ollama_modelfile "$gguf_path" "$tmpl_type" "$ctx_size" "$model_name" "$ngl" > "$tmp_modelfile"
    local err
    if err=$(ollama create "$import_tag" -f "$tmp_modelfile" 2>&1); then
        log "  [OK] Imported as $import_tag" >&2
        echo "$import_tag"
        return 0
    else
        log "  [FAIL] ollama create: $(echo "$err" | head -2 | tr '\n' ' ')" >&2
        return 1
    fi
}

unload_ollama_model() {
    local tag="$1"
    [ -z "$tag" ] && return 0
    curl -s "http://localhost:$OLLAMA_PORT/api/generate" \
        -d "{\"model\":\"$tag\",\"keep_alive\":0}" --max-time 30 -o /dev/null 2>/dev/null || true
    sleep 2
}
