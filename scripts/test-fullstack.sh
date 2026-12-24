#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Full-stack integration test: builds or reuses CPU tona-server, tona-app, and tona-parse (with pinned PDFium),
# generates a synthetic mini-ornith GGUF, boots both servers on free localhost ports, runs tools/fullstack_e2e.py,
# and tears down all processes and temporary files on exit.
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
build_dir=${TONA_BUILD_DIR:-"$repo/work/build/fullstack-cpu"}
build_jobs=${TONA_BUILD_JOBS:-2}
go_jobs=${TONA_GO_JOBS:-2}
# The mini model has a byte-level tokenizer: the system prompt and tools of the app are about 15,300 tokens in it
ctx_size=${TONA_FULLSTACK_CTX:-20480}
omp_threads=${OMP_NUM_THREADS:-2}

mkdir -p "$repo/work/tmp"
work=$(mktemp -d "$repo/work/tmp/fullstack.XXXXXX")
srv_pid=""
app_pid=""

cleanup() {
    local rc=$?
    for pid in "$app_pid" "$srv_pid"; do
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
            kill "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        fi
    done
    if [ "$rc" -ne 0 ]; then
        if [ -f "$work/server.log" ]; then
            printf '\n--- tona-server log (tail) ---\n' >&2
            tail -n 60 "$work/server.log" >&2 || true
        fi
        if [ -f "$work/app.log" ]; then
            printf '\n--- tona-app log (tail) ---\n' >&2
            tail -n 60 "$work/app.log" >&2 || true
        fi
    fi
    rm -rf "$work"
    exit "$rc"
}
trap cleanup EXIT INT TERM

free_port() {
    local skip=${1:-0}
    python3 -I -c '
import socket, sys
skip = int(sys.argv[1])
while True:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    if p != 8662 and p != skip:
        print(p)
        break
' "$skip"
}

stage_server() {
    if [ -n "${TONA_SERVER_BIN:-}" ] && [ -x "$TONA_SERVER_BIN" ]; then
        printf '%s\n' "$TONA_SERVER_BIN"
        return
    fi
    local cmake_args=(
        -S "$repo/engine" -B "$build_dir" -G Ninja
        -DCMAKE_BUILD_TYPE=Release
        -DTONA_BACKEND_HIP=OFF
        -DTONA_BACKEND_CUDA=OFF
        -DTONA_BACKEND_METAL=OFF
        -DTONA_MODEL=/nonexistent/model.gguf
        -DTONA_LLAMACPP_BUILD=/nonexistent
    )
    if [ "$(uname -s)" = Linux ]; then
        cmake_args+=(-DTONA_MARCH=x86-64-v3)
    fi
    cmake "${cmake_args[@]}" >/dev/null
    cmake --build "$build_dir" --target tona-server -j "$build_jobs" >&2
    printf '%s\n' "$build_dir/tona-server"
}

stage_app_and_parse() {
    local bin_dir=$1
    mkdir -p "$bin_dir"
    if [ -n "${TONA_APP_BIN:-}" ] && [ -x "$TONA_APP_BIN" ]; then
        cp "$TONA_APP_BIN" "$bin_dir/tona-app"
    else
        CGO_ENABLED=0 GOMAXPROCS="$go_jobs" "$repo/scripts/go.sh" -C "$repo/app" \
            build -p "$go_jobs" -trimpath -o "$bin_dir/tona-app" ./cmd/tona-app
    fi
    chmod 0755 "$bin_dir/tona-app"

    local pdfium_dir lib_name lib_src
    pdfium_dir=$("$repo/scripts/pdfium.sh")
    if [ "$(uname -s)" = Darwin ]; then
        lib_name=libpdfium.dylib
    else
        lib_name=libpdfium.so
    fi
    lib_src="$pdfium_dir/lib/$lib_name"

    if [ -n "${TONA_PARSE_BIN:-}" ] && [ -x "$TONA_PARSE_BIN" ]; then
        cp "$TONA_PARSE_BIN" "$bin_dir/tona-parse"
        local parse_dir
        parse_dir=$(dirname "$TONA_PARSE_BIN")
        if [ -f "$parse_dir/$lib_name" ]; then
            cp "$parse_dir/$lib_name" "$bin_dir/$lib_name"
        else
            cp "$lib_src" "$bin_dir/$lib_name"
        fi
    else
        (
            eval "$("$repo/scripts/pdfium.sh" env)"
            GOMAXPROCS="$go_jobs" "$repo/scripts/go.sh" -C "$repo/app/parse" \
                build -p "$go_jobs" -trimpath -o "$bin_dir/tona-parse" ./cmd/tona-parse
        )
        cp "$lib_src" "$bin_dir/$lib_name"
    fi
    chmod 0755 "$bin_dir/tona-parse"
}

t_start=$(date +%s)
printf '== build/stage binaries\n'
server_bin=$(stage_server)
stage_app_and_parse "$work/bin"

printf '== generate synthetic mini-ornith and mini-parakeet GGUFs\n'
model_path=$(python3 -I "$repo/tools/fullstack_e2e.py" --build-model "$work/models/mini-ornith-e2e.gguf")
python3 -I "$repo/tools/fullstack_e2e.py" --build-audio-model "$work/audio-models/parakeet-ultra/parakeet-mini.gguf" >/dev/null

srv_port=$(free_port 0)
app_port=$(free_port "$srv_port")
mkdir -p "$work/home" "$work/data"

(
    umask 077
    python3 -I -c 'import secrets; print(secrets.token_hex(32))' > "$work/api-key"
    python3 -I -c 'import secrets; print(secrets.token_hex(32))' > "$work/app-token"
)

# No history drafts: the cpu backend computes the whole conversation again for every rejected draft
printf '== start tona-server (127.0.0.1:%s) and tona-app (127.0.0.1:%s)\n' "$srv_port" "$app_port"
env -u TONA_AUDIO_MODEL -u TONA_AUDIO_DIARIZE_MODEL -u TONA_MODELS_DIR \
    HOME="$work/home" \
    XDG_CONFIG_HOME="$work/home/.config" \
    XDG_DATA_HOME="$work/home/.local/share" \
    XDG_STATE_HOME="$work/home/.local/state" \
    TONA_DETERMINISTIC=1 \
    TONA_SUFFIX_MIN=0 \
    OMP_NUM_THREADS="$omp_threads" \
    TONA_AUDIO_MODELS_DIR="$work/audio-models" \
    TONA_ERROR_LINGER_S=0 \
    "$server_bin" "$model_path" \
        --backend cpu \
        --host 127.0.0.1 \
        --port "$srv_port" \
        --ctx "$ctx_size" \
        --thinking off \
        --api-key-file "$work/api-key" \
    >"$work/server.log" 2>&1 &
srv_pid=$!

env \
    HOME="$work/home" \
    XDG_CONFIG_HOME="$work/home/.config" \
    XDG_DATA_HOME="$work/home/.local/share" \
    XDG_STATE_HOME="$work/home/.local/state" \
    "$work/bin/tona-app" \
        --port "$app_port" \
        --engine "http://127.0.0.1:$srv_port" \
        --engine-key-file "$work/api-key" \
        --data-dir "$work/data" \
        --token-file "$work/app-token" \
        --engine-control off \
    >"$work/app.log" 2>&1 &
app_pid=$!

python3 -I "$repo/tools/fullstack_e2e.py" \
    --server-url "http://127.0.0.1:$srv_port" \
    --app-url "http://127.0.0.1:$app_port" \
    --app-token-file "$work/app-token" \
    --api-key-file "$work/api-key"

t_end=$(date +%s)
printf 'test-fullstack.sh: all checks passed in %ds\n' "$((t_end - t_start))"
