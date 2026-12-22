#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# KV cache of the CUDA models (int8 rows, VRAM part plus pinned host part): builds the CUDA engine, runs the kernel and
# plan tests, checks that a forced split gives the tokens of the whole cache, runs the int8 quality gate and measures the
# speed. One line per step, a summary at the end, exit 1 if a step fails.
# Usage: scripts/cuda-kv-split-check.sh [quick|full]   (default quick)
#   quick  build, unit and kernel tests (split and int8), forced-split identity, RSS after load  (about 30 min)
#   full   quick plus golden identity on the Coder, the int8 quality gate and the speed A/B on the model files (about 4 h)
# Models for the quality gate and the speed steps: KVQ_MODELS="ornith=PATH bolt=PATH coder=PATH" (GGUF files).
# Needs: an NVIDIA card (sm_89 or sm_120), CUDA toolkit 12.6 or newer, 64 GB host RAM or more for full, one card in the
# machine (the GPU lock is held for the whole run). 16 GB VRAM is the case that matters; a 24 GB card adds the always
# split against auto comparison. Do not use the machine otherwise while it runs (speed steps).
# Measurement plan and pass criteria: research/measurements/2026-12-22-cuda-kv-split.md
set -uo pipefail
# shellcheck source=/dev/null
source "$(dirname "$0")/gpu-lock.sh"
cd "$(dirname "$0")/.." || exit 2
mode=${1:-quick}
[[ $mode == quick || $mode == full ]] || { echo "usage: $0 [quick|full]"; exit 2; }
build=${KVSPLIT_BUILD:-work/build/cuda}
archs=${KVSPLIT_ARCHS:-89;120}
fail=0
declare -a summary

step() { # step <name> <command...>
    local name=$1
    shift
    echo "== $name"
    # shellcheck disable=SC2034  # read at the end
    if "$@"; then summary+=("ok    $name"); else summary+=("FAIL  $name"); fail=1; fi
}

python3 tools/hw_report.py || true
python3 tools/quiet_check.py || echo "WARNING: the machine is not quiet; speed steps are not valid"

step "configure" cmake -S engine -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DTONA_BACKEND_CUDA=ON \
    "-DTONA_CUDA_ARCHS=$archs"
step "build" cmake --build "$build" --target test_cuda_kv_plan test_cuda_plan test_cuda_kv_split test_cuda_kv_split_q4 \
    test_cuda_kv_int8 test_cuda_kv_int8_state tona-server tona-check tona-width-nll
step "plan tests (no GPU)" "$build/test_cuda_kv_plan"
step "kernel identity, Ornith and Bolt (split equals whole)" "$build/test_cuda_kv_split"
step "kernel identity, Coder" "$build/test_cuda_kv_split_q4"
step "int8 kernels against the oracle rounding, all paths, split equals whole" "$build/test_cuda_kv_int8"
step "int8 snapshot, restore, copy between sequences, other format refused" "$build/test_cuda_kv_int8_state"

# shellcheck disable=SC2329  # called through step
rss_after_load() { # the pinned part is committed at start: RSS must grow by about the cold bytes, no more
    local log=work/tmp/kvsplit-rss.log
    mkdir -p work/tmp
    TONA_KV_SPLIT=1 TONA_KV_VRAM_GB=0.5 "$build/tona-server" --model "${KVSPLIT_MODEL:?set KVSPLIT_MODEL}" \
        --port "${KVSPLIT_PORT:-8671}" >"$log" 2>&1 &
    local pid=$!
    for _ in $(seq 1 600); do grep -q "listening" "$log" && break; sleep 1; done
    grep "KV cache" "$log"
    grep VmRSS "/proc/$pid/status"
    kill "$pid"
    wait "$pid" 2>/dev/null
    grep -q "in pinned RAM" "$log"
}
if [[ -n ${KVSPLIT_MODEL:-} ]]; then step "split reported and RSS after load" rss_after_load; fi

# The int8 quality gate. Texts: code (the Python standard library corpus and the engine sources), English (docs) and
# German (the handbook pages of bench/agent/fixtures). A runs the F16 cache, B the int8 cache (the tool sets the
# variable before it creates B); every token teacher-forced, one line per token, evaluated by scripts/nll-compare.py
# with the rule of docs/backends/README.md#checks item 2 on the mean of -log p of B minus A.
# shellcheck disable=SC2329  # called through step
build_texts() {
    local d=work/quality/kv8
    mkdir -p "$d"
    cat bench/corpus/python-stdlib-3.14.txt >"$d/code.txt"
    cat engine/server/*.cpp >>"$d/code.txt"
    cat docs/*.md docs/*/*.md >"$d/english.txt"
    cat bench/agent/fixtures/handbook_pages_part*.py >"$d/german.txt"
}
# shellcheck disable=SC2329  # called through step
quality_gate() { # quality_gate <name> <model file>
    local name=$1 model=$2 d=work/quality/kv8 ok=0
    for t in code english german; do
        TONA_KV_FORMAT=f16 TONA_DETERMINISTIC=1 "$build/tona-width-nll" "$model" --env TONA_KV_FORMAT=int8 --same-width \
            -w 4 -n 10000 --ctx 10240 --seq "$d/$name-$t.seq" "$d/$t.txt" >"$d/$name-$t.dump" || ok=1
        rm -f "$d/$name-$t.seq"
        python3 scripts/nll-compare.py "$d/$name-$t.dump" | tee "$d/$name-$t.report" || ok=1
    done
    return "$ok"
}
# shellcheck disable=SC2329  # called through step
check_cpu_reference() { # tona-check against the CPU reference with the int8 cache
    TONA_KV_FORMAT=int8 "$build/tona-check" "$2" "The quick brown fox" --backend cuda -n 32
}

if [[ $mode == full ]]; then
    step "build the quality texts" build_texts
    for entry in ${KVQ_MODELS:-}; do
        step "tona-check against the CPU reference, int8, ${entry%%=*}" check_cpu_reference "${entry%%=*}" "${entry#*=}"
        step "int8 quality gate (NLL), ${entry%%=*}" quality_gate "${entry%%=*}" "${entry#*=}"
    done
    # Tokens of the split cache against the whole cache: record whole (TONA_KV_SPLIT=0), compare with the split
    # forced to 2,048 and to 16,384 cells in VRAM (the split point inside the prompts of the cases)
    export GOLDEN_CASES=base,reuse
    step "golden record, whole cache" env TONA_KV_SPLIT=0 scripts/golden-server.sh record "$build"
    step "golden compare, split at 2K cells" env TONA_KV_SPLIT=1 TONA_KV_VRAM_GB=0.1 scripts/golden-server.sh compare "$build"
    step "golden compare, split at 16K cells" env TONA_KV_SPLIT=1 TONA_KV_VRAM_GB=0.5 scripts/golden-server.sh compare "$build"
    # Speed: fitting context (must not change), beyond the fast range (cost of the cold cells), always against auto
    ab_build=$(basename "$build")
    common=(--workload "short,long" --ctx "32768,262144" --max-rounds 12)
    step "speed, auto against off at a context that fits (no slowdown)" \
        scripts/ab.py --a "$ab_build" --b "$ab_build" --a-env TONA_KV_SPLIT=0 --b-env TONA_KV_SPLIT=auto "${common[@]}"
    step "speed, split at 16K cells against whole cache at 64K (cost of the cold cells)" \
        scripts/ab.py --a "$ab_build" --b "$ab_build" --a-env TONA_KV_SPLIT=0 --b-env TONA_KV_SPLIT=1 \
        --b-env TONA_KV_VRAM_GB=0.5 --workload ctx --ctx 65536 --max-rounds 12
    step "speed, always against auto at 262144" \
        scripts/ab.py --a "$ab_build" --b "$ab_build" --a-env TONA_KV_SPLIT=auto --b-env TONA_KV_SPLIT=1 "${common[@]}"
    # int8 against F16, decode, at 2K and 16K (whole cache in VRAM) and 64K (split at 16K cells), then always against auto
    for ctx in 2048 16384 65536; do
        step "speed, F16 against int8 at $ctx" \
            scripts/ab.py --a "$ab_build" --b "$ab_build" --a-env TONA_KV_FORMAT=f16 --b-env TONA_KV_FORMAT=int8 \
            --workload ctx --ctx "$ctx" --max-rounds 12
    done
    step "speed, int8 always against auto at 65536" \
        scripts/ab.py --a "$ab_build" --b "$ab_build" --a-env TONA_KV_SPLIT=auto --b-env TONA_KV_SPLIT=1 \
        --workload ctx --ctx 65536 --max-rounds 12
fi

echo
printf '%s\n' "${summary[@]}"
exit "$fail"
