#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright the Tona contributors.
# Runs a test command with HOME and the XDG folders pointing at an empty sentinel folder and fails, naming the paths,
# when the run wrote anything there or left a tona-* folder in the temp folder. A test that touches the real settings
# of whoever runs it shows up here instead of on their machine. The sentinel starts with Go telemetry switched off
# (`go telemetry off` writes this mode file), so the go command itself writes nothing and only a test can.
#   scripts/check-test-home.sh <command> [args...]
set -u
[ "$#" -gt 0 ] || { echo "usage: $0 <command> [args...]" >&2; exit 2; }

base="${TONA_CHECK_HOME_DIR:-${TMPDIR:-/tmp}}"
sentinel="$(mktemp -d "$base/tona-sentinel-home.XXXXXX")" || exit 2
tmp="${TMPDIR:-/tmp}"
before="$(mktemp)"
mkdir -p "$sentinel/.config/go/telemetry" && echo off >"$sentinel/.config/go/telemetry/mode"
start="$(find "$sentinel" -mindepth 1 -printf '%P\n' | sort)"
trap 'rm -f "$before"; rm -rf "$sentinel"' EXIT
find "$tmp" -maxdepth 1 -name 'tona-*' ! -path "$sentinel" -printf '%f\n' 2>/dev/null | sort >"$before"

HOME="$sentinel" XDG_CONFIG_HOME="$sentinel/.config" XDG_DATA_HOME="$sentinel/.local/share" \
    XDG_STATE_HOME="$sentinel/.local/state" XDG_CACHE_HOME="$sentinel/.cache" "$@"
status=$?

wrote="$(find "$sentinel" -mindepth 1 -printf '%P\n' | sort | comm -13 <(printf '%s\n' "$start") -)"
left="$(find "$tmp" -maxdepth 1 -name 'tona-*' ! -path "$sentinel" -printf '%f\n' 2>/dev/null | sort | comm -13 "$before" -)"
[ -z "$wrote" ] || { echo "check-test-home: the run wrote below HOME:" >&2; printf '  %s\n' "$wrote" >&2; status=1; }
[ -z "$left" ] || { echo "check-test-home: the run left folders in $tmp:" >&2; printf '  %s\n' "$left" >&2; status=1; }
exit "$status"
