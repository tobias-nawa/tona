#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Test the developer install (scripts/install-local.sh, `just install`) like a new user, in a throw-away rootless
# podman container with an empty home and a clean Ubuntu LTS. The binaries are built outside the container (a CPU
# build in work/container/build/engine) and mounted read-only; nothing is built inside.
#
#   scripts/test-install-container.sh [--cpu | --gpu --yes-gpu [--vendor amd|nvidia]] [--keep] [--help]
#
# Steps, each reported as PASS or FAIL with its time:
#   1 start       container from a pinned image, runtime libraries (RUNTIME_PACKAGES below)
#   2 install     scripts/install-local.sh --no-build --yes as a user with an empty home
#   3 libraries   ldd shows no missing library for the installed binaries
#   4 detect      `tona setup --dry-run --json` in the container equals the run on the host (sandbox HOME)
#   5 setup       `tona setup --yes` with the mini model from a local signed release (no internet)
#   6 chat        the server starts and answers one chat request
# shellcheck disable=SC2329  # the step functions run through `step`
set -euo pipefail

# ubuntu:26.04 LTS, pinned by digest; update with: podman pull ubuntu:26.04 && podman image inspect ubuntu:26.04
# (24.04 cannot run a binary built with GCC 16 and glibc 2.43)
IMAGE="docker.io/library/ubuntu@sha256:59ece4bf6b7ecc5850550e13c2703fd252715fa4b0108bddb402651f68274c4c"
# Packages a clean Ubuntu needs for the binaries. Every entry names the reason; a new missing library is a finding.
# The base image already holds libssl3t64, zlib1g, libgcc-s1 and libc6; ldd on a bare image shows nothing else missing.
RUNTIME_PACKAGES=()
CPU_MARCH=x86-64-v3 # CI machines are not Zen 5 (tools/e2e_cpu.py does the same)
# Ubuntu 26.04 ships a libstdc++ older than the compiler of the build machine (GLIBCXX_3.4.36 is missing), so the
# container gets the libstdc++ of the compiler that built the binaries (LD_LIBRARY_PATH in the container only).
# TONA_CONTAINER_HOST_STDCXX=0 leaves it out and shows the failure (a finding, see docs/contribute/testing.md).
HOST_STDCXX=${TONA_CONTAINER_HOST_STDCXX:-1}

repo=$(cd "$(dirname "$0")/.." && pwd)
work="$repo/work/container"
mode=cpu
yes_gpu=0
keep=0
vendor=amd

usage() {
    sed -n '5,17p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    cat <<'EOF'

--cpu       (default) backend cpu; no GPU device is given to the container
--gpu       backend of the GPU; the container gets the GPU, and the test uses it. Needs --yes-gpu.
--vendor    amd (devices /dev/kfd and /dev/dri) or nvidia (CDI: nvidia.com/gpu=all, untested)
--keep      keep the container after the run (for a look inside: podman exec -it tona-install-test bash)
EOF
}

while [ $# -gt 0 ]; do
    case $1 in
    --cpu) mode=cpu ;;
    --gpu) mode=gpu ;;
    --yes-gpu) yes_gpu=1 ;;
    --vendor)
        vendor=${2:-}
        shift
        ;;
    --keep) keep=1 ;;
    -h | --help)
        usage
        exit 0
        ;;
    *)
        echo "unknown option: $1 (try --help)" >&2
        exit 2
        ;;
    esac
    shift
done
case $vendor in amd | nvidia) ;; *)
    echo "--vendor must be amd or nvidia" >&2
    exit 2
    ;;
esac

if [ "$mode" = gpu ]; then
    {
        echo "WARNING: --gpu uses the GPU of this machine: the container gets the device and the server runs"
        echo "the model on it. Close programs that need the GPU first."
    } >&2
    [ "$yes_gpu" -eq 1 ] || {
        echo "refusing to run: pass --yes-gpu to confirm" >&2
        exit 2
    }
fi
command -v podman >/dev/null || {
    echo "podman is required" >&2
    exit 2
}

name="tona-install-test-$$"
box_ld=""
bdir="$work/build/engine"
[ "$mode" != gpu ] || bdir="$work/build/gpu"
container_port=0
web_pid=""
host_start=$SECONDS
declare -a results=()

# One step: print PASS or FAIL with the time, remember the result, stop at the first failure.
step() {
    local title=$1 began=$SECONDS rc=0
    shift
    printf '== %s\n' "$title"
    "$@" || rc=$?
    local took=$((SECONDS - began))
    if [ "$rc" -eq 0 ]; then
        results+=("PASS  ${took}s  $title")
    else
        results+=("FAIL  ${took}s  $title")
        finish 1
    fi
}

cleanup() {
    [ -z "$web_pid" ] || kill "$web_pid" 2>/dev/null || true
    if [ "$keep" -eq 0 ]; then
        podman rm -f "$name" >/dev/null 2>&1 || true
    fi
}
trap cleanup EXIT

finish() {
    printf '\n'
    printf '%s\n' "${results[@]}"
    printf 'total %ss, mode %s: %s\n' "$((SECONDS - host_start))" "$mode" "$([ "$1" -eq 0 ] && echo PASS || echo FAIL)"
    exit "$1"
}

free_port() {
    python3 -I -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'
}

# Run a command in the container as the unprivileged user (-r: as root).
in_box() { podman exec -w /home/tona -e HOME=/home/tona -e NO_COLOR=1 -e LD_LIBRARY_PATH="$box_ld" "$name" "$@"; }
in_box_root() { podman exec -u 0 "$name" "$@"; }

host_build() {
    local key
    key=$(python3 -I "$repo/scripts/install_container_host.py" prep --dir "$work")
    local -a e2e=("-DTONA_E2E_PUBLIC_KEY=$key" "-DTONA_E2E_MODELS=$work/models.toml")
    if [ "$mode" = cpu ]; then
        nice -n 15 cmake -S "$repo/engine" -B "$bdir" -G Ninja -DCMAKE_BUILD_TYPE=Release "${e2e[@]}" \
            -DTONA_MODEL=/nonexistent/model.gguf -DTONA_LLAMACPP_BUILD=/nonexistent \
            -DTONA_MARCH="$CPU_MARCH" -DCMAKE_EXE_LINKER_FLAGS= >/dev/null
    else
        # The GPU build of `just build` (ROCm toolchain of this checkout, scripts/setup.sh), plus the test key
        local -a flags
        read -ra flags <<<"$(cd "$repo" && just --evaluate engine_flags)"
        (
            cd "$repo"
            # shellcheck disable=SC1091
            [ ! -f work/rocm-10.1/bin/hipconfig ] || source toolchain/env.sh
            nice -n 15 cmake -S engine -B "$bdir" -G Ninja "${flags[@]}" "${e2e[@]}" >/dev/null
        )
    fi
    nice -n 15 cmake --build "$bdir" -j 2 --target tona tona-server
}

start_container() {
    local -a devices=()
    if [ "$mode" = gpu ]; then
        if [ "$vendor" = amd ]; then
            # keep-groups: the container user keeps the host groups (video, render) that own the devices
            devices=(--device /dev/kfd --device /dev/dri --group-add keep-groups)
        else
            devices=(--device nvidia.com/gpu=all)
        fi
    fi
    if [ "$HOST_STDCXX" = 1 ]; then
        mkdir -p "$work/lib"
        cp -L "$(g++ -print-file-name=libstdc++.so.6)" "$work/lib/"
        box_ld=/src/work/container/lib
    fi
    if [ "$mode" = gpu ] && [ "$vendor" = amd ] && [ -x "$repo/work/rocm-10.1/bin/hipconfig" ]; then
        # The ROCm runtime of this checkout, seen in the container under /src (same relative path)
        local rocm
        rocm=$("$repo/work/rocm-10.1/bin/hipconfig" --rocmpath)
        box_ld="${box_ld:+$box_ld:}/src${rocm#"$repo"}/lib"
    fi
    rm -rf "${work:?}/home"
    mkdir -p "$work/home"
    podman rm -f "$name" >/dev/null 2>&1 || true
    # --network host: the test web server and the tona server on the host loopback; --security-opt label=disable
    # keeps SELinux (Fedora) from blocking the mounts and the devices; keep-id maps the host user into the container.
    podman run -d --name "$name" --userns=keep-id --network host --security-opt label=disable \
        "${devices[@]}" -v "$repo:/src:ro" -v "$work/home:/home/tona" "$IMAGE" sleep infinity >/dev/null
    [ "${#RUNTIME_PACKAGES[@]}" -gt 0 ] || return 0
    in_box_root apt-get update -qq >/dev/null
    in_box_root env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
        "${RUNTIME_PACKAGES[@]}" >/dev/null
}

install_dev() {
    in_box env TONA_WORK_DIR=/src/work/container /src/scripts/install-local.sh --no-build --yes
    in_box /home/tona/.local/bin/tona --version
}

check_libraries() {
    local missing=0 f out
    for f in tona tona-server; do
        out=$(in_box ldd "/home/tona/.local/share/tona/current/bin/$f")
        if printf '%s\n' "$out" | grep -q 'not found'; then
            printf '%s: missing\n%s\n' "$f" "$(printf '%s\n' "$out" | grep 'not found')"
            missing=1
        fi
    done
    return "$missing"
}

# Keys of the JSON that name hardware and the recommendation; compared as printed by `tona setup --dry-run --json`.
detect_compare() {
    local sandbox="$work/hostbox"
    rm -rf "$sandbox"
    mkdir -p "$sandbox/home"
    env HOME="$sandbox/home" XDG_CONFIG_HOME="$sandbox/home/.config" XDG_DATA_HOME="$sandbox/home/.local/share" \
        XDG_STATE_HOME="$sandbox/home/.local/state" TONA_INSTALL_DIR="$sandbox/install" NO_COLOR=1 \
        "$bdir/tona" setup --release --dry-run --json >"$work/host.json"
    in_box env TONA_INSTALL_DIR=/home/tona/.local/share/tona /home/tona/.local/bin/tona setup --release --dry-run --json \
        >"$work/box.json"
    env HOME="$sandbox/home" XDG_CONFIG_HOME="$sandbox/home/.config" XDG_DATA_HOME="$sandbox/home/.local/share" \
        XDG_STATE_HOME="$sandbox/home/.local/state" TONA_INSTALL_DIR="$sandbox/install" NO_COLOR=1 \
        "$bdir/tona" setup --release --print >"$work/host.txt"
    in_box env TONA_INSTALL_DIR=/home/tona/.local/share/tona /home/tona/.local/bin/tona setup --release --print \
        >"$work/box.txt"
    python3 -I "$repo/scripts/install_container_host.py" diff "$work/host.json" "$work/box.json" \
        "$work/host.txt" "$work/box.txt"
}

setup_mini() {
    rm -f "$work/web.log"
    python3 -I "$repo/scripts/install_container_host.py" serve --dir "$work" --build "$bdir" \
        >"$work/web.log" 2>&1 &
    web_pid=$!
    local _
    for _ in $(seq 1 120); do
        [ -s "$work/web.log" ] && grep -q '^serving' "$work/web.log" && break
        kill -0 "$web_pid" 2>/dev/null || {
            cat "$work/web.log"
            return 1
        }
        sleep 1
    done
    local web_port
    local -a backend=(--backend cpu)
    [ "$mode" != gpu ] || backend=()
    web_port=$(grep -o '[0-9]*$' "$work/web.log" | head -1 || true)
    if [ -z "$web_port" ]; then
        echo "error: test web server did not report a port" >&2
        cat "$work/web.log" >&2 || true
        return 1
    fi
    container_port=$(free_port)
    in_box env TONA_UPDATE_BASE="http://127.0.0.1:$web_port/rel" TONA_E2E_MODEL_BASE="http://127.0.0.1:$web_port/hub" \
        TONA_INSTALL_DIR=/home/tona/.local/share/tona \
        /home/tona/.local/bin/tona setup "${backend[@]}" --yes --release --no-service --no-modify-path \
        --port "$container_port"
}

chat_once() {
    in_box env TONA_INSTALL_DIR=/home/tona/.local/share/tona OMP_NUM_THREADS=4 \
        /home/tona/.local/share/tona/current/bin/tona start --foreground >"$work/server.log" 2>&1 &
    local server=$!
    local rc=0
    python3 -I "$repo/scripts/install_container_host.py" chat --port "$container_port" || rc=$?
    if [ "$rc" -ne 0 ]; then tail -20 "$work/server.log" >&2; fi
    in_box pkill -TERM -f 'tona-server' 2>/dev/null || true
    in_box pkill -TERM -f 'tona start' 2>/dev/null || true
    wait "$server" 2>/dev/null || true
    return "$rc"
}

step "build tona for the test (host, cached)" host_build
step "start container and install runtime libraries" start_container
step "install like just install" install_dev
step "runtime libraries complete (ldd)" check_libraries
step "hardware detection equals the host" detect_compare
step "tona setup --yes (mini model, local release)" setup_mini
step "server starts and answers a chat request" chat_once
finish 0
