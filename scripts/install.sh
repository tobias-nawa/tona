#!/bin/sh
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Downloads Tona for Linux (x86-64, including experimental WSL2) or macOS (Apple silicon) into a temporary directory,
# verifies the SHA-256 checksum (and macOS code signature), runs the guided setup (`tona setup`), and removes the
# temporary directory on exit. All setup logic lives in the signed `tona` binary.
set -eu

nl='
'
valid_match() {
    case "$1" in
        *"$nl"*) return 1 ;;
    esac
    printf '%s\n' "$1" | grep -Eq "$2"
}

is_wsl_env() {
    if [ -e "$dxg_dev" ]; then
        return 0
    fi
    if [ -r "$proc_version" ] && grep -qiE 'microsoft|wsl' "$proc_version"; then
        return 0
    fi
    return 1
}

has_wsl_cuda() {
    if command -v nvidia-smi >/dev/null 2>&1 || [ -x "$wsl_lib_dir/nvidia-smi" ]; then
        return 0
    fi
    if [ -e "$wsl_lib_dir/libcuda.so.1" ]; then
        return 0
    fi
    if command -v ldconfig >/dev/null 2>&1 && ldconfig -p 2>/dev/null | grep -q 'libcuda\.so\.1'; then
        return 0
    fi
    return 1
}

has_wsl_rocm() {
    if command -v rocminfo >/dev/null 2>&1 || [ -d "$rocm_dir" ]; then
        return 0
    fi
    for p in "$rocm_dir/lib/libhsa-runtime64.so" "$wsl_lib_dir/libhsa-runtime64.so"; do
        if [ -e "$p" ]; then
            return 0
        fi
    done
    if command -v ldconfig >/dev/null 2>&1 && ldconfig -p 2>/dev/null | grep -q 'libhsa-runtime64\.so'; then
        return 0
    fi
    return 1
}

wsl_flag=0
arg_count=$#
arg_idx=0
while [ "$arg_idx" -lt "$arg_count" ]; do
    arg=$1
    shift
    if [ "$arg" = "--wsl" ]; then
        wsl_flag=1
    else
        set -- "$@" "$arg"
    fi
    arg_idx=$((arg_idx + 1))
done

proc_version="${TONA_PROC_VERSION:-/proc/version}"
dxg_dev="${TONA_DXG_DEV:-/dev/dxg}"
wsl_lib_dir="${TONA_WSL_LIB_DIR:-/usr/lib/wsl/lib}"
rocm_dir="${TONA_ROCM_DIR:-/opt/rocm}"

repo="${TONA_RELEASE_REPO:-tobias-nawa/tona}"
if ! valid_match "$repo" '^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$'; then
    printf 'tona: invalid TONA_RELEASE_REPO: %s\n' "$repo" >&2
    exit 1
fi
case "$repo" in
    ./* | ../* | */. | */..)
        printf 'tona: invalid TONA_RELEASE_REPO: %s\n' "$repo" >&2
        exit 1
        ;;
esac

version="${TONA_VERSION:-latest}"
if ! valid_match "$version" '^(latest|v[0-9]+\.[0-9]+\.[0-9]+([.-][A-Za-z0-9]+)*)$'; then
    printf 'tona: invalid TONA_VERSION: %s\n' "$version" >&2
    exit 1
fi

os=$(uname -s)
arch=$(uname -m)

case "$os:$arch" in
    Linux:x86_64) asset="linux-x86_64-tona" ;;
    Darwin:arm64) asset="macos-arm64-tona" ;;
    *)
        printf 'tona: unsupported platform (%s %s). See https://github.com/%s/blob/main/docs/install.md\n' \
            "$os" "$arch" "$repo" >&2
        exit 1
        ;;
esac

if [ "$wsl_flag" = 1 ] && [ "$os" != "Linux" ]; then
    printf 'tona: --wsl is only supported on Linux under WSL2\n' >&2
    exit 1
fi

is_wsl=0
if [ "$os" = "Linux" ] && { [ "$wsl_flag" = 1 ] || is_wsl_env; }; then
    is_wsl=1
fi

if [ "$is_wsl" = 1 ]; then
    printf 'tona: WSL2 support is experimental (see https://github.com/%s/blob/main/docs/use/wsl.md)\n' "$repo" >&2
    if [ ! -e "$dxg_dev" ]; then
        printf 'tona: /dev/dxg not found; update WSL2 via "wsl --update" on Windows and install the latest Windows GPU driver\n' >&2
        exit 1
    fi
    if has_wsl_cuda; then
        printf 'tona: detected NVIDIA CUDA runtime in WSL2 (setup will select linux-x86_64-cuda)\n' >&2
        if [ -x "$wsl_lib_dir/nvidia-smi" ] && ! command -v nvidia-smi >/dev/null 2>&1; then
            PATH="$wsl_lib_dir:$PATH"
            export PATH
        fi
    elif has_wsl_rocm; then
        printf 'tona: detected AMD ROCm runtime in WSL2 (setup will select linux-x86_64-hip)\n' >&2
    else
        printf 'tona: no NVIDIA CUDA (nvidia-smi / libcuda.so.1) or AMD ROCm (/opt/rocm / rocminfo) runtime found in WSL2; install the latest Windows GPU driver\n' >&2
    fi
fi

if [ "$version" = "latest" ]; then
    base_url="https://github.com/$repo/releases/latest/download"
else
    base_url="https://github.com/$repo/releases/download/$version"
fi
url="$base_url/$asset"
sums_url="$base_url/SHA256SUMS"

tmp=$(mktemp -d "${TMPDIR:-/tmp}/tona-install.XXXXXX")
trap 'rm -rf "$tmp"' EXIT INT TERM
bin="$tmp/tona"
sums="$tmp/SHA256SUMS"

curl -fsSL --proto '=https' --tlsv1.2 -o "$sums" "$sums_url"
curl -fL --proto '=https' --tlsv1.2 -o "$bin" "$url"

expected=$(awk -v f="$asset" 'NF == 2 && $2 == f && length($1) == 64 && $1 ~ /^[0-9a-fA-F]+$/ { print tolower($1); exit }' "$sums")
if [ -z "$expected" ]; then
    printf 'tona: %s not found in SHA256SUMS\n' "$asset" >&2
    exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
    actual=$(sha256sum "$bin" | awk '{ print tolower($1) }')
elif command -v shasum >/dev/null 2>&1; then
    actual=$(shasum -a 256 "$bin" | awk '{ print tolower($1) }')
else
    printf 'tona: sha256sum or shasum is required to verify the download\n' >&2
    exit 1
fi

if [ "$actual" != "$expected" ]; then
    printf 'tona: SHA-256 mismatch for %s (expected %s, got %s)\n' "$asset" "$expected" "$actual" >&2
    exit 1
fi

if [ "$os" = "Darwin" ]; then
    if [ "$repo" = "tobias-nawa/tona" ]; then
        # Require Tona's official Apple Developer ID Application certificate anchored to Apple's root CA (rejects ad-hoc/self-signed and third-party signers).
        req='anchor apple generic and certificate 1[field.1.2.840.113635.100.6.2.6] and certificate leaf[field.1.2.840.113635.100.6.1.13] and certificate leaf[subject.O] = "Tobias Nawa"'
        # codesign reads -R as a requirement file path unless the argument starts with "=" (codesign(1), "Specifying
        # requirements").
        if ! codesign --verify --strict -R "=$req" "$bin"; then
            printf 'tona: macOS code signature verification failed for %s\n' "$asset" >&2
            exit 1
        fi
    elif ! codesign --verify --strict "$bin"; then
        printf 'tona: macOS code signature verification failed for %s\n' "$asset" >&2
        exit 1
    fi
fi

chmod 0755 "$bin"

if [ "${1:-}" = "setup" ]; then
    shift
fi

if [ ! -t 0 ] && (exec </dev/tty) 2>/dev/null; then
    "$bin" setup "$@" </dev/tty
else
    "$bin" setup "$@"
fi
