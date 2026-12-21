#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Runs the pinned Go toolchain of tona-app: `scripts/go.sh ARGS` is `go ARGS`, `scripts/go.sh gofmt ARGS` is gofmt.
# The archive comes from go.dev/dl, is checked against its SHA-256 in toolchain/go.toml and unpacked into
# work/go/<version>/ once. On Windows it runs in Git Bash (Git for Windows). A distribution's Go is never used: its version and its settings (Fedora sets
# GOTOOLCHAIN=local) differ per machine.
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
pin="$repo/toolchain/go.toml"
die() { printf 'go.sh: %s\n' "$*" >&2; exit 1; }

# Git for Windows ships no unzip. The tar.exe of Windows 10 and later (bsdtar, in the system folder; the tar of Git Bash is
# GNU tar and cannot read a zip) unpacks it without a console, which a detached session lacks. PowerShell is the last
# resort, through the .NET ZipFile class: Expand-Archive draws a progress bar and needs a console session.
unpack_zip() {
    if command -v unzip >/dev/null; then
        unzip -q "$1" -d "$2"
        return
    fi
    local src dst sq="'" bsdtar
    src=$(cygpath -w "$1")
    dst=$(cygpath -w "$2")
    bsdtar="$(cygpath -S)/tar.exe"
    if [ -x "$bsdtar" ]; then
        "$bsdtar" -xf "$src" -C "$dst"
    else
        powershell.exe -NoProfile -NonInteractive -Command "\$ProgressPreference = 'SilentlyContinue'; Add-Type -AssemblyName System.IO.Compression.FileSystem; [System.IO.Compression.ZipFile]::ExtractToDirectory('${src//"$sq"/"$sq$sq"}', '${dst//"$sq"/"$sq$sq"}')"
    fi
}

version=$(awk -F'"' '/^version = /{print $2; exit}' "$pin")
[ -n "$version" ] || die "no version in $pin"
case "$(uname -s)" in
Linux) os=linux ;;
Darwin) os=darwin ;;
MINGW* | MSYS* | CYGWIN*) os=windows ;;
*) die "unsupported system $(uname -s): use Linux, macOS or Windows (Git Bash), or install Go $version yourself" ;;
esac
case "$(uname -m)" in
x86_64 | amd64) arch=amd64 ;;
aarch64 | arm64) arch=arm64 ;;
*) die "unsupported CPU $(uname -m)" ;;
esac
ext=tar.gz exe=
if [ "$os" = windows ]; then ext=zip exe=.exe; fi
archive="go$version.$os-$arch.$ext"
want=$(awk -F'"' -v f="$archive" '$2 == f {print $4; exit}' "$pin")
[ -n "$want" ] || die "no sha256 for $archive in $pin"

root="$repo/work/go/$version"
if [ ! -x "$root/go/bin/go$exe" ]; then
    mkdir -p "$repo/work/go"
    # A private directory per call: two hooks that start at once must not unpack into each other
    tmp=$(mktemp -d "$repo/work/go/.fetch.XXXXXX")
    trap 'rm -rf "$tmp"' EXIT
    printf 'go.sh: downloading Go %s (%s)\n' "$version" "$archive" >&2
    curl -fsSL --retry 5 --retry-all-errors --retry-delay 5 --connect-timeout 30 --proto '=https' --tlsv1.2 -o "$tmp/$archive" "https://go.dev/dl/$archive"
    if command -v sha256sum >/dev/null; then
        got=$(sha256sum "$tmp/$archive" | cut -d' ' -f1)
    else
        got=$(shasum -a 256 "$tmp/$archive" | cut -d' ' -f1)
    fi
    [ "$got" = "$want" ] || die "SHA-256 of $archive is $got, expected $want"
    mkdir "$tmp/root"
    if [ "$os" = windows ]; then
        unpack_zip "$tmp/$archive" "$tmp/root"
    else
        tar -xzf "$tmp/$archive" -C "$tmp/root"
    fi
    # mkdir is atomic: one call wins and moves its copy in (a rename, also atomic), the others wait for it. A plain
    # "test, then mv" let two hooks both pass the test, and the second mv went into the first one's directory
    if mkdir "$root" 2>/dev/null; then
        mv "$tmp/root/go" "$root/go"
    else
        for _ in $(seq 1 120); do
            [ -x "$root/go/bin/go$exe" ] && break
            sleep 1
        done
    fi
    [ -x "$root/go/bin/go$exe" ] || die "$root is incomplete: remove it and run again"
fi

# GOROOT from a pre-commit Go environment or a distribution would point the pinned binary at foreign sources;
# GOWORK=off prevents a stray go.work in the repo or a parent directory from overriding go.mod/go.sum
unset GOROOT
export GOTOOLCHAIN=local
export GOWORK=off
export PATH="$root/go/bin:$PATH"
if [ "${1:-}" = gofmt ]; then
    shift
    exec "$root/go/bin/gofmt$exe" "$@"
fi
exec "$root/go/bin/go$exe" "$@"
