#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Prints the directory of the pinned native PDFium (include/ and lib/) for tona-parse, fetching it on first use.
# The archive comes from the release in toolchain/pdfium.toml, is checked against its SHA-256 there and unpacked into
# work/pdfium/<release>/<asset>/ once. `scripts/pdfium.sh env` prints the CGO variables for `go build`/`go test`.
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
pin="$repo/toolchain/pdfium.toml"
die() { printf 'pdfium.sh: %s\n' "$*" >&2; exit 1; }

release=$(awk -F'"' '/^release = /{print $2; exit}' "$pin")
repository=$(awk -F'"' '/^repository = /{print $2; exit}' "$pin")
[ -n "$release" ] && [ -n "$repository" ] || die "no release in $pin"
case "$(uname -s)-$(uname -m)" in
Linux-x86_64 | Linux-amd64) asset=pdfium-linux-x64.tgz ;;
Linux-aarch64 | Linux-arm64) asset=pdfium-linux-arm64.tgz ;;
*) die "no pinned PDFium for $(uname -s) $(uname -m) yet" ;;
esac
want=$(awk -F'"' -v f="$asset" '$2 == f {print $4; exit}' "$pin")
[ -n "$want" ] || die "no sha256 for $asset in $pin"

root="$repo/work/pdfium/${release//\//-}/${asset%.tgz}"
if [ ! -f "$root/lib/libpdfium.so" ]; then
    mkdir -p "$repo/work/pdfium"
    # A private directory per call: two builds that start at once must not unpack into each other
    tmp=$(mktemp -d "$repo/work/pdfium/.fetch.XXXXXX")
    trap 'rm -rf "$tmp"' EXIT
    printf 'pdfium.sh: downloading %s %s\n' "$release" "$asset" >&2
    curl -fsSL --retry 5 --retry-all-errors --retry-delay 5 --connect-timeout 30 --proto '=https' --tlsv1.2 -o "$tmp/$asset" "$repository/releases/download/$release/$asset"
    got=$(sha256sum "$tmp/$asset" | cut -d' ' -f1)
    [ "$got" = "$want" ] || die "SHA-256 of $asset is $got, expected $want"
    mkdir "$tmp/root"
    tar -xzf "$tmp/$asset" -C "$tmp/root"
    mkdir -p "$(dirname "$root")"
    # Another call may have finished first; its copy is as good as this one
    [ -e "$root" ] || mv "$tmp/root" "$root"
    [ -f "$root/lib/libpdfium.so" ] || die "$root is incomplete: remove it and run again"
fi

if [ "${1:-}" = env ]; then
    printf 'export CGO_ENABLED=1 CGO_CFLAGS=%q CGO_LDFLAGS=%q\n' "-I$root/include" "-L$root/lib -Wl,-rpath,\$ORIGIN"
else
    printf '%s\n' "$root"
fi
