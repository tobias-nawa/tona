#!/bin/sh
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Downloads Tona for Linux (x86-64) or macOS (Apple silicon) into a temporary directory, runs the guided setup
# (`tona`), and removes the temporary directory on exit. All setup logic lives in the signed `tona` binary.
set -eu

repo="${TONA_RELEASE_REPO:-tobias-nawa/tona}"
os=$(uname -s)
arch=$(uname -m)

case "$os:$arch" in
    Linux:x86_64) asset="linux-x86_64-cuda-tona" ;;
    Darwin:arm64) asset="macos-arm64-tona" ;;
    *)
        printf 'tona: unsupported platform (%s %s). See https://github.com/%s/blob/main/docs/install.md\n' \
            "$os" "$arch" "$repo" >&2
        exit 1
        ;;
esac

if [ -n "${TONA_VERSION:-}" ]; then
    url="https://github.com/$repo/releases/download/$TONA_VERSION/$asset"
else
    url="https://github.com/$repo/releases/latest/download/$asset"
fi

tmp=$(mktemp -d "${TMPDIR:-/tmp}/tona-install.XXXXXX")
trap 'rm -rf "$tmp"' EXIT INT TERM
bin="$tmp/tona"

curl -fL --proto '=https' --tlsv1.2 -o "$bin" "$url"
chmod 0755 "$bin"

if [ ! -t 0 ] && (exec </dev/tty) 2>/dev/null; then
    "$bin" "$@" </dev/tty
else
    "$bin" "$@"
fi
