#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# usage: scripts/build-lock.sh BUILD_DIR COMMAND [ARGS...]
# Runs COMMAND while holding an exclusive lock on BUILD_DIR/.tona-build.lock, so two cmake or ninja runs in one build
# directory never overlap: with two `cpu` jobs side by side in the GPU queue (#154), two builds of one tree rewrote the same
# object files and the second link failed on a half-written one (2026-12-01, "undefined reference to `main`"). A build in
# another directory is not held up. The lock is a plain flock: it is released when COMMAND ends, however it ends.
set -euo pipefail
[[ $# -ge 2 ]] || { echo "usage: $0 BUILD_DIR COMMAND [ARGS...]" >&2; exit 2; }
dir=$1
shift
mkdir -p "$dir"
# macOS has no flock(1): the build then runs unlocked, as before
if command -v flock >/dev/null; then
    exec flock "$dir/.tona-build.lock" "$@"
fi
exec "$@"
