#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Prints the path of the pinned native transcribe.cpp shared library for local speech-to-text, fetching it on first use.
# The archive comes from toolchain/transcribe.toml, is verified against its SHA-256 and unpacked into work/transcribe/
# (or TONA_TRANSCRIBE_DIR when set).
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
pin="$repo/toolchain/transcribe.toml"
die() { printf 'transcribe.sh: %s\n' "$*" >&2; exit 1; }

sha256_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

release=$(awk -F'"' '/^release = /{print $2; exit}' "$pin")
repository=$(awk -F'"' '/^repository = /{print $2; exit}' "$pin")
[ -n "$release" ] && [ -n "$repository" ] || die "no release in $pin"
ver="${release#v}"
lane="${TONA_TRANSCRIBE_LANE:-cpu-vulkan}"
os=unix

case "$(uname -s)-$(uname -m)" in
Linux-x86_64 | Linux-amd64)
    if [ "$lane" = "cuda" ]; then
        asset="transcribe-native-${ver}-linux-x86_64-cuda.tar.gz"
    else
        asset="transcribe-native-${ver}-linux-x86_64-cpu-vulkan.tar.gz"
    fi
    libname="libtranscribe.so"
    ;;
Linux-aarch64 | Linux-arm64)
    asset="transcribe-native-${ver}-linux-aarch64-cpu-vulkan.tar.gz"
    libname="libtranscribe.so"
    ;;
Darwin-arm64)
    asset="transcribe-native-${ver}-macos-arm64-metal.tar.gz"
    libname="libtranscribe.dylib"
    ;;
Darwin-x86_64)
    asset="transcribe-native-${ver}-macos-x86_64-cpu.tar.gz"
    libname="libtranscribe.dylib"
    ;;
MINGW*-x86_64 | MSYS*-x86_64 | CYGWIN*-x86_64)
    os=windows
    if [ "$lane" = "cuda" ]; then
        asset="transcribe-native-${ver}-windows-x86_64-cuda.tar.gz"
    else
        asset="transcribe-native-${ver}-windows-x86_64-cpu-vulkan.tar.gz"
    fi
    libname="transcribe.dll"
    ;;
*) die "no pinned transcribe.cpp bundle for $(uname -s) $(uname -m)" ;;
esac

want=$(awk -F'"' -v f="$asset" '$2 == f {print $4; exit}' "$pin")
[ -n "$want" ] || die "no sha256 for $asset in $pin"

cache_dir="${TONA_TRANSCRIBE_DIR:-$repo/work/transcribe}"
root="$cache_dir/${release}/${asset%.tar.gz}"
find_lib() {
    find "$1" -maxdepth 3 -type f -name "$libname" 2>/dev/null | head -n 1
}

lib=$(find_lib "$root" || true)
if [ -z "$lib" ]; then
    mkdir -p "$cache_dir"
    tmp=$(mktemp -d "$cache_dir/.fetch.XXXXXX")
    trap 'rm -rf "$tmp"' EXIT
    printf 'transcribe.sh: downloading %s %s\n' "$release" "$asset" >&2
    curl -fsSL --retry 5 --retry-all-errors --retry-delay 5 --connect-timeout 30 --proto '=https' --tlsv1.2 \
        -o "$tmp/$asset" "$repository/releases/download/$release/$asset"
    got=$(sha256_file "$tmp/$asset")
    [ "$got" = "$want" ] || die "SHA-256 of $asset is $got, expected $want"
    mkdir "$tmp/root"
    tar -xzf "$tmp/$asset" -C "$tmp/root"
    mkdir -p "$(dirname "$root")"
    [ -e "$root" ] || mv "$tmp/root" "$root"
    lib=$(find_lib "$root" || true)
    [ -n "$lib" ] || die "$root is incomplete: $libname not found; remove it and run again"
fi

if [ "${1:-}" = "env" ]; then
    if [ "$os" = windows ] && command -v cygpath >/dev/null 2>&1; then
        printf 'export TONA_TRANSCRIBE_LIB=%q\n' "$(cygpath -m "$lib")"
    else
        printf 'export TONA_TRANSCRIBE_LIB=%q\n' "$lib"
    fi
else
    printf '%s\n' "$lib"
fi
