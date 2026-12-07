#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Cut invariance of the prefill: a prompt prefilled in one call and in random pieces must leave byte-equal states (recurrent
# state, KV; docs/use/prompt-cache.md rests on it). Runs `tona-check --prefill` with TONA_DETERMINISTIC=1 on the first
# CUT_CHARS characters of scripts/bench-long-code.txt and exits 1 if any round reports "state DIFFERS".
# TONA_CUDA_PREFILL_MIN=1 is required: without it pieces shorter than 64 tokens take the decode path, whose numbers differ
# from the prefill's, and every cut run reports a difference that is not a bug of the prefill
# (research/measurements/2026-11-29-cuda-bolt-canon-3090ti.md, section 3).
# Usage: scripts/cut-invariance.sh MODEL.gguf [build dir, default work/build/engine]
# Environment: CUT_CHARS (default 8000, about 2800 tokens), CUT_SEED (default 7).
set -euo pipefail
# shellcheck source=/dev/null
source "$(dirname "$0")/gpu-lock.sh"
cd "$(dirname "$0")/.."
model=${1:?usage: scripts/cut-invariance.sh MODEL.gguf [build dir]}
build=${2:-work/build/engine}
prompt=$(head -c "${CUT_CHARS:-8000}" scripts/bench-long-code.txt)
out=$(env TONA_DETERMINISTIC=1 TONA_CUDA_PREFILL_MIN=1 "$build/tona-check" "$model" "$prompt" -n 8 --ctx 20000 \
    --prefill "${CUT_SEED:-7}" --ref 0 2>&1) || true
grep -E "prompt tokens|Cut invariance" <<<"$out"
if grep -q "Cut invariance" <<<"$out" && ! grep -q "state DIFFERS" <<<"$out"; then
    echo "cut invariance: ok"
else
    echo "cut invariance: FAILED (a state differs, or the check did not run)" >&2
    exit 1
fi
