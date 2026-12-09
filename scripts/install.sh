#!/bin/sh
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Downloads Tona for Linux (x86-64) or macOS (Apple silicon) into a temporary directory, verifies the SHA-256 checksum
# (and macOS code signature), runs the guided setup (`tona`), and removes the temporary directory on exit. All setup
# logic lives in the signed `tona` binary.
set -eu

nl='
'
valid_match() {
    case "$1" in
        *"$nl"*) return 1 ;;
    esac
    printf '%s\n' "$1" | grep -Eq "$2"
}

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
        # Require an Apple Developer ID Application certificate anchored to Apple's root CA (rejects ad-hoc/self-signed).
        req='anchor apple generic and certificate 1[field.1.2.840.113635.100.6.2.6] and certificate leaf[field.1.2.840.113635.100.6.1.13]'
        if ! codesign --verify --strict -R "$req" "$bin"; then
            printf 'tona: macOS code signature verification failed for %s\n' "$asset" >&2
            exit 1
        fi
    elif ! codesign --verify --strict "$bin"; then
        printf 'tona: macOS code signature verification failed for %s\n' "$asset" >&2
        exit 1
    fi
fi

chmod 0755 "$bin"

if [ ! -t 0 ] && (exec </dev/tty) 2>/dev/null; then
    "$bin" "$@" </dev/tty
else
    "$bin" "$@"
fi
