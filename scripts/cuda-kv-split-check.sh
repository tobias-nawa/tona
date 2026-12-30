#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# One session on a rented NVIDIA card for the KV cache of the CUDA models: int8 rows and the VRAM plus pinned RAM split
# of Ornith, Bolt and the Coder, int8 rows of Inkling 2 Mini and Ministral 3. Builds the CUDA engine, runs the plan and
# kernel tests, the mini-model check, `tona setup --dry-run --json`, then per model the download, the plan the engine
# makes for the real context, the check against the CPU reference and the int8 quality gate; `full` adds the golden
# identity of the split and the speed A/B.
# Usage: scripts/cuda-kv-split-check.sh [quick|full]   (default quick)
#   quick  environment, build, plan and kernel tests, mini models, setup dry run         (about 1 h, 15 GB of disk)
#   full   quick plus every model: download, plan, CPU reference, quality gate, golden, speed (about 7 h, 150 GB)
# Nothing asks a question. Every step writes logs/<id>.log and, when it passes, done/<id>; a second start skips the done
# steps and runs the failed ones again, so a lost connection or a reboot costs the running step only. A step whose
# earlier step failed is blocked, not run. No step ends the session: a crash, a hang (a step stops at three times its plan),
# a full disk or a missing download marks that step FAILED (table.md shows the last 30 log lines) and the next model starts.
# Files of finished models are deleted when a download needs the room. Order: what could stop the release first (kernel
# tests, minis, the CPU reference per model), then the planned context, then quality, golden and speed last; the models run
# one after the other from the smallest, so the table says after `quick` and two models whether the CUDA part works.
# Results: one folder, KVRENT_OUT (default work/rental-kv): steps.tsv, table.md, logs/, probe/ (what the engine planned),
# quality/ (reports and dumps), setup.json. Copy the folder back with `tar -C work -czf rental-kv.tgz rental-kv`.
# Settings (all optional): KVRENT_OUT, KVRENT_BUILD (default work/build/cuda), KVRENT_ARCHS (default 89;120),
# KVRENT_MODELS (default "ministral inkling ornith bolt coder"; name=PATH uses a file instead of a download),
# KVRENT_SOURCE (default engine), KVRENT_CMAKE_ARGS (extra CMake arguments), KVRENT_PORT (default 8671), KVRENT_ABORT_MODELS (default "inkling ornith coder": the models of the disconnect step).
# Needs: an NVIDIA card with sm_89 or sm_120 (16 GB is the case that matters), CUDA 13.5 toolkit (the version of
# scripts/ci-linux-cuda-toolchain.sh), 64 GB host RAM, 150 GB disk and the internet for full. The GPU lock is held for the
# whole run. Do not use the machine otherwise while it runs (speed steps).
# Plan, pass rules and the minutes per step: research/measurements/2026-12-22-cuda-kv-split.md
set -uo pipefail
# shellcheck source=/dev/null
source "$(dirname "$0")/gpu-lock.sh"
cd "$(dirname "$0")/.." || exit 2
mode=${1:-quick}
[[ $mode == quick || $mode == full ]] || { echo "usage: $0 [quick|full]"; exit 2; }
build=${KVRENT_BUILD:-work/build/cuda}
source_dir=${KVRENT_SOURCE:-engine}
read -ra extra_cmake <<<"${KVRENT_CMAKE_ARGS:-}"
archs=${KVRENT_ARCHS:-89;120}
out=${KVRENT_OUT:-work/rental-kv}
port=${KVRENT_PORT:-8671}
models_dir=work/models # scripts/ab.py and golden-server.sh read their model files from here
probe=tools/kv_session_probe.py
mkdir -p "$out"/{logs,done,probe,quality}
touch "$out/steps.tsv"
fail=0

# A rented container has no user systemd: golden-server.sh and ab.py start the server through `systemd-run --user
# --scope -p MemoryMax=...`; the shim runs the command without the memory limit then.
if ! systemd-run --user --scope -q true 2>/dev/null; then
    mkdir -p "$out/shim"
    cat >"$out/shim/systemd-run" <<'SHIM'
#!/usr/bin/env bash
while [[ $# -gt 0 ]]; do
    case $1 in
        --user | --scope | -q) shift ;;
        -p) shift 2 ;;
        *) break ;;
    esac
done
exec "$@"
SHIM
    chmod +x "$out/shim/systemd-run"
    export PATH="$PWD/$out/shim:$PATH"
fi

free_gb() { df -BG --output=avail "$out" | tail -1 | tr -dc 0-9; }
used_gb() { df -BG --output=used "$out" | tail -1 | tr -dc 0-9; }

# kill_tree <pid>: the process and everything it started (only processes of this session)
kill_tree() {
    local c
    for c in $(pgrep -P "$1" 2>/dev/null); do kill_tree "$c"; done
    kill -TERM "$1" 2>/dev/null || true
}

# step <id> <planned minutes> <planned GB> <title> <command...>; NEEDS="id id" names earlier steps that must have passed.
step() {
    local id=$1 est=$2 gb=$3 title=$4
    shift 4
    if [[ -e $out/done/$id ]]; then echo "== $id: done before"; return 0; fi
    for n in ${NEEDS:-}; do
        if [[ ! -e $out/done/$n ]]; then
            echo "== $id: blocked ($n has not passed)"
            record "$id" "$title" "FAILED (blocked)" "$est" 0 "$gb" 0
            fail=1
            return 1
        fi
    done
    echo "== $id: $title"
    local t0 u0 rc limit
    limit=$(((est > 0 ? est : 1) * 3 * 60)) # three times the plan; a hung step ends as FAILED and the session goes on
    t0=$(date +%s)
    u0=$(used_gb)
    ( "$@" ) >"$out/logs/$id.log" 2>&1 &
    local pid=$! res=FAILED
    while kill -0 "$pid" 2>/dev/null; do
        if (($(date +%s) - t0 > limit)); then
            echo "time limit of $((limit / 60)) minutes reached, step stopped" >>"$out/logs/$id.log"
            kill_tree "$pid"
            res="FAILED (time limit)"
            break
        fi
        sleep 5
    done
    wait "$pid" 2>/dev/null
    rc=$?
    [[ $res == FAILED ]] || rc=124
    local mins disk
    mins=$(( ($(date +%s) - t0 + 30) / 60 ))
    disk=$(( $(used_gb) - u0 ))
    if ((rc == 0)); then
        touch "$out/done/$id"
        record "$id" "$title" ok "$est" "$mins" "$gb" "$disk"
    else
        tail -n 5 "$out/logs/$id.log"
        record "$id" "$title" "$res" "$est" "$mins" "$gb" "$disk"
        fail=1
    fi
    return "$rc"
}

# record <id> <title> <result> <planned min> <min> <planned GB> <disk GB>: one row per id, the last run wins
record() {
    local tmp="$out/steps.tsv.new"
    grep -v "^$1"$'\t' "$out/steps.tsv" >"$tmp" || true
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$(free_gb)" >>"$tmp"
    mv "$tmp" "$out/steps.tsv"
}

skip_row() { record "$1" "$2" "SKIPPED $3" "$4" 0 "$5" 0; }

# Environment, build and the tests that need no model
# shellcheck disable=SC2329  # called through step
env_report() {
    python3 tools/hw_report.py
    python3 tools/quiet_check.py || echo "WARNING: the machine is not quiet; speed steps are not valid"
    nvidia-smi
    nvcc --version
    df -h "$out" "$models_dir" 2>/dev/null || df -h "$out"
}
# shellcheck disable=SC2329
env_final() { python3 tools/hw_report.py; python3 tools/quiet_check.py || echo "WARNING: the machine was not quiet"; }
step env 1 0 "hardware, quiet check, toolkit" env_report

NEEDS="" step configure 1 1 "configure CUDA ($archs)" cmake -S "$source_dir" -B "$build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DTONA_BACKEND_CUDA=ON "-DTONA_CUDA_ARCHS=$archs" "${extra_cmake[@]}"
tests=(test_cuda_kv_plan test_cuda_plan test_cuda_kv_split test_cuda_kv_split_q4 test_cuda_kv_int8 test_cuda_kv_int8_state
    test_cuda_ik_attn test_cuda_ik_tile test_cuda_ministral3_kv8 test_inkling_cuda_plan test_inkling_cuda_kv_plan
    test_inkling_plan_matrix test_setup_plan_matrix test_kv_int8 test_kv_place_core)
NEEDS="configure" step build_tests 30 10 "build the plan and kernel tests" cmake --build "$build" --target "${tests[@]}"
NEEDS="configure" step build_tools 15 5 "build tona-server, tona-check, tona-tokenize, tona-prefill-ab, tona-width-nll, tona" \
    cmake --build "$build" --target tona-server tona-check tona-tokenize tona-prefill-ab tona-width-nll tona

# The model files and their downloads come first because the first thing after the build is a quality check that needs a
# model: tona-width-nll, never run on a card before this session, on 1,024 tokens of one short text. A fault in it shows in
# the first ten minutes, not after the kernel tests.
# Models
# Per model: catalog id, GB of the files, the variable that selects the KV format (F16 with =f16), minutes planned for
# download, plan probes, CPU reference and quality gate (not measured; the table shows the measured ones afterwards).
declare -A cat=([ministral]=ministral-3-14b [inkling]=inkling-2-mini-iq3_s [ornith]=ornith-1.5-35b-a3b
    [bolt]=nemotron-bolt-74b-a9b-24gb [coder]=coder-iq1_m)
declare -A gbs=([ministral]=9 [inkling]=12 [ornith]=22 [bolt]=23 [coder]=59)
declare -A kvvar=([ministral]=TONA_KV_FORMAT [inkling]=TONA_KV_FORMAT [ornith]=TONA_KV_FORMAT [bolt]=TONA_KV_FORMAT
    [coder]=TONA_KV_FORMAT)
declare -A path finished dl_need

model_file() { find "$models_dir/${cat[$1]}" -name '*.gguf' 2>/dev/null | sort | head -1; }

# shellcheck disable=SC2329
download() { python3 tools/get_model.py "${cat[$1]}" --dest "$models_dir"; }

# make_room <GB>: deletes the files of finished models, largest first, until the disk holds the download and a margin
# shellcheck disable=SC2329
make_room() {
    local m
    for m in coder bolt ornith inkling ministral; do
        (($(free_gb) >= $1 + 25)) && return 0
        [[ -n ${finished[$m]:-} && -n $(model_file "$m") ]] && rm -rf "${models_dir:?}/${cat[$m]}"
    done
    (($(free_gb) >= $1 + 25))
}
# shellcheck disable=SC2329
width_smoke() { # the same call as the quality gate, small: F16 cache from the environment (A), int8 from --env (B)
    local m=$1 d=$out/quality
    head -c 8000 bench/corpus/python-stdlib-3.14.txt >"$d/smoke.txt"
    env TONA_DETERMINISTIC=1 "${kvvar[$m]}=f16" "$build/tona-width-nll" "${path[$m]}" --prefill --env "${kvvar[$m]}=int8" \
        -n 1024 --ctx 1536 --seq "$d/$m-smoke.seq" --tail-out "$d/$m-smoke.dump" "$d/smoke.txt" >"$d/$m-smoke.prefill"
    local rc=$?
    rm -f "$d/$m-smoke.seq"
    ((rc == 0)) && python3 scripts/nll-compare.py "$d/$m-smoke.dump"
}
smoke_model=
for entry in ${KVRENT_MODELS:-ministral inkling ornith bolt coder}; do
    [[ ${entry%%=*} == ministral || ${entry%%=*} == inkling ]] && { smoke_model=$entry; break; }
done
if [[ -n $smoke_model ]]; then
    m=${smoke_model%%=*}
    if [[ $smoke_model == *=* ]]; then
        path[$m]=${smoke_model#*=}
        dl_need[$m]="build_tools"
    elif make_room "${gbs[$m]}" && NEEDS="build_tools" step "dl_$m" 20 "${gbs[$m]}" "download and verify $m (${gbs[$m]} GB)" \
        download "$m"; then
        path[$m]=$(model_file "$m")
        dl_need[$m]="build_tools dl_$m"
    fi
    if [[ -n ${path[$m]:-} ]]; then
        NEEDS="${dl_need[$m]}" step width_smoke 5 0 "$m: tona-width-nll on 1,024 tokens, F16 against int8 (first check of the tool)" \
            width_smoke "$m"
    fi
fi

# The tests sit in the tree where their module builds them (host tests at the top, kernel tests in backends/cuda); a name
# that is not built stops the step with a message instead of a shell error.
# shellcheck disable=SC2329
run_test() {
    local bin
    bin=$(find "$build" -maxdepth 3 -name "$1" -type f -perm -u+x | head -1)
    [[ -n $bin ]] || { echo "$1 is not built in $build"; return 1; }
    shift
    "$bin" "$@"
}
root=$(dirname "$source_dir") # the offer data and the installer sources the plan tests read
for t in test_cuda_kv_plan test_cuda_plan test_inkling_cuda_plan test_inkling_cuda_kv_plan test_setup_plan_matrix \
    test_kv_int8 test_kv_place_core; do
    NEEDS="build_tests" step "$t" 1 0 "plan and host test $t (no GPU work)" run_test "$t"
done
NEEDS="build_tests" step test_inkling_plan_matrix 1 0 "plan and host test test_inkling_plan_matrix (no GPU work)" \
    run_test test_inkling_plan_matrix "$root/data/modeldb/offer.json" "$root/installer/core/context_plan.cpp"
NEEDS="build_tests" step kernels_split 3 0 "split equals whole, Ornith and Bolt kernels" run_test test_cuda_kv_split
NEEDS="build_tests" step kernels_split_q4 2 0 "split equals whole, Coder kernels" run_test test_cuda_kv_split_q4
NEEDS="build_tests" step kernels_int8 3 0 "int8 kernels against the host rounding, Ornith, Bolt, Coder" \
    run_test test_cuda_kv_int8
NEEDS="build_tests" step kernels_int8_state 2 0 "int8 snapshot, restore, copy, other format refused" \
    run_test test_cuda_kv_int8_state
NEEDS="build_tests" step kernels_inkling 3 0 "Inkling int8 attention and tile kernels" bash -c \
    "$(declare -f run_test); build='$build'; run_test test_cuda_ik_attn && run_test test_cuda_ik_tile"
NEEDS="build_tests" step kernels_ministral 2 0 "Ministral int8 write, attention and F16 view kernels" \
    run_test test_cuda_ministral3_kv8

# The mini models need no download. `just mini-gpu cuda` runs this script after a build of its own; the build tree here
# is the one of this session. Models that the backend does not support are reported as "not supported" in the log.
# shellcheck disable=SC2329
mini_gpu() {
    local rc=0
    # Main check: every model with F16 KV against the F16 CPU reference (faults of the kernels). Models that the
    # backend does not support are reported as "not supported". The exit code is the one of the check, not of tee.
    env TONA_KV_FORMAT=f16 \
        python3 -u tools/backend_mini_check.py --backend cuda --build "$build" >"$out/quality/mini-gpu.txt" 2>&1 || rc=1
    cat "$out/quality/mini-gpu.txt"
    grep -i "not supported" "$out/quality/mini-gpu.txt" || true
    # a machine without a usable card prints "identical" for a run in which no model ran
    ! grep -qiE "driver version is insufficient|no CUDA|no device|forward compatibility" \
        "$out/quality/mini-gpu.txt" || rc=1
    # Second line, reported and not counted: int8 KV against the reference that rounds the rows the same way
    env TONA_REF_KV8=1 python3 -u tools/backend_mini_check.py --backend cuda --build "$build" \
        >"$out/quality/mini-gpu-int8.txt" 2>&1 \
        || echo "mini check with int8 KV not clean (reported, see quality/mini-gpu-int8.txt)"
    return "$rc"
}
NEEDS="build_tools" step mini_gpu 10 1 "mini models on CUDA: all models, the two tie models and Bienenelfe" mini_gpu

# shellcheck disable=SC2329
setup_dry_run() { # the sandbox home keeps the real one untouched
    local home
    home=$(mktemp -d "$out/home.XXXXXX")
    HOME=$home "$build/tona" setup --dry-run --json >"$out/setup.json"
    local rc=$?
    rm -rf "$home"
    python3 - "$out/setup.json" <<'EOF'
import json, sys
j = json.load(open(sys.argv[1]))
print("backend", j["hardware"]["backend"], "class", j["hardware"]["class"], "budget GB", j["room"]["vram_limit_gb"])
EOF
    return "$rc"
}
NEEDS="build_tools" step setup_dry_run 1 0 "tona setup --dry-run --json on this card" setup_dry_run

if [[ $mode == quick ]]; then
    echo
    python3 "$probe" summary "$out/steps.tsv" | tee "$out/table.md"
    exit "$fail"
fi

# shellcheck disable=SC2329
build_texts() { # code: Python standard library and the engine server; English: docs; German: the handbook pages
    local d=$out/quality
    cat bench/corpus/python-stdlib-3.14.txt engine/server/*.cpp >"$d/code.txt"
    cat docs/*.md docs/*/*.md >"$d/english.txt"
    cat bench/agent/fixtures/handbook_pages_part*.py >"$d/german.txt"
}

# shellcheck disable=SC2329
plan_probe() { # plan_probe <model> <format>: what the engine plans for 262,144 positions with this format
    local m=$1 f=$2
    python3 "$probe" probe --server "$build/tona-server" --model "${path[$m]}" --name "$m" --tag "$m-$f" --port "$port" \
        --env "${kvvar[$m]}=$f" --out "$out/probe/$m-$f.json"
}

# shellcheck disable=SC2329
quality_gate() { # quality_gate <model>: F16 cache (A) against int8 (B) on three texts, prefill then teacher-forced tail
    local m=$1 d=$out/quality ok=0 t p n
    for t in code english german; do
        # the German set (the handbook pages, about 9,000 tokens) is shorter than the others
        if [[ $t == german ]]; then p=3000 n=5000; else p=16384 n=10000; fi
        "$build/tona-tokenize" "${path[$m]}" "$d/$t.txt" >"$d/$m-$t.ids" || { ok=1; continue; }
        env TONA_DETERMINISTIC=1 "$build/tona-prefill-ab" "${path[$m]}" --env-a "${kvvar[$m]}=f16" \
            --env-b "${kvvar[$m]}=int8" -p "$p" -n "$n" --ctx $((p + n + 2048)) "$d/$m-$t.ids" >"$d/$m-$t.dump" || ok=1
        rm -f "$d/$m-$t.ids"
        python3 scripts/nll-compare.py "$d/$m-$t.dump" | tee "$d/$m-$t.report" || ok=1
    done
    return "$ok"
}

# tona-prefill-ab handles the qwen4exp family; Inkling and Ministral go through tona-width-nll, which keeps one backend
# resident at a time (A with the F16 cache from the environment, B with int8 from --env) and writes the teacher-forced
# tail in the format scripts/nll-compare.py reads. The prefill part prints text, position and both NLLs; the mean of
# their difference is the prefill score.
# shellcheck disable=SC2329
quality_gate_seq() { # quality_gate_seq <model>
    local m=$1 d=$out/quality ok=0 t n
    for t in code english german; do
        if [[ $t == german ]]; then n=3000; else n=10000; fi
        env TONA_DETERMINISTIC=1 "${kvvar[$m]}=f16" "$build/tona-width-nll" "${path[$m]}" --prefill --env "${kvvar[$m]}=int8" \
            -n "$n" --ctx $((n + 512)) --seq "$d/$m-$t.seq" --tail-out "$d/$m-$t.dump" "$d/$t.txt" >"$d/$m-$t.prefill" || ok=1
        rm -f "$d/$m-$t.seq"
        awk '{ d += $4 - $3; n++ } END { if (n) printf "prefill %s: mean nll(int8) - nll(F16) %.5f over %d tokens\n", FILENAME, d / n, n }' \
            "$d/$m-$t.prefill" | tee "$d/$m-$t.prefill.report"
        python3 scripts/nll-compare.py "$d/$m-$t.dump" | tee "$d/$m-$t.report" || ok=1
    done
    return "$ok"
}

# shellcheck disable=SC2329
abort_probe() { # a client leaves 5 s into a prompt of 60,000 tokens: seconds until the server answers the next request
    python3 "$probe" abort --server "$build/tona-server" --model "${path[$1]}" --name "$1" --tag "$1-abort" \
        --port "$port" --corpus bench/corpus/python-stdlib-3.14.txt --out "$out/probe/$1-abort.json"
}

# shellcheck disable=SC2329
cpu_reference() { env "${kvvar[$1]}=int8" "$build/tona-check" "${path[$1]}" "The quick brown fox" --backend cuda -n 32; }

# shellcheck disable=SC2329
setup_compare() { python3 "$probe" compare --setup "$out/setup.json" "$out/probe/$1"-int8.json "$out/probe/$1"-f16.json; }

# Order by what could stop the release: correctness (the CPU reference), then the planned context, then quality; one
# model after the other, so the table answers for Ministral and Inkling first. A model that fails goes on to the next.
NEEDS="" step texts 1 1 "build the quality texts" build_texts
for entry in ${KVRENT_MODELS:-ministral inkling ornith bolt coder}; do
    m=${entry%%=*}
    [[ -n ${cat[$m]:-} ]] || { echo "unknown model $m"; fail=1; continue; }
    if [[ $entry == *=* ]]; then
        path[$m]=${entry#*=}
        dl_need[$m]="build_tools"
    else
        # a model whose steps all ran and whose files were deleted for room is not downloaded again
        if [[ -e $out/done/dl_$m && -z $(model_file "$m") ]]; then
            if [[ -e $out/done/nll_$m && -e $out/done/plan_$m-f16 && -e $out/done/check_$m ]]; then continue; fi
            rm -f "$out/done/dl_$m"
        fi
        if ! [[ -e $out/done/dl_$m ]] && ! make_room "${gbs[$m]}"; then
            skip_row "dl_$m" "download $m" "(disk: $(free_gb) GB free)" 20 "${gbs[$m]}"
            fail=1
            continue
        fi
        NEEDS="" step "dl_$m" 20 "${gbs[$m]}" "download and verify $m (${gbs[$m]} GB)" download "$m" || continue
        path[$m]=$(model_file "$m")
        dl_need[$m]="build_tools dl_$m"
    fi
    NEEDS="${dl_need[$m]}" step "check_$m" 10 0 "$m: tona-check against the CPU reference, int8" cpu_reference "$m"
    NEEDS="build_tools" step "plan_$m-int8" 5 0 "$m: planned context, int8 rows" plan_probe "$m" int8
    NEEDS="build_tools" step "plan_$m-f16" 5 0 "$m: planned context, F16 rows" plan_probe "$m" f16
    NEEDS="setup_dry_run plan_$m-int8 plan_$m-f16" step "setup_compare_$m" 1 0 "$m: setup plan against the engine log" \
        setup_compare "$m"
    if [[ " ${KVRENT_ABORT_MODELS:-inkling ornith coder} " == *" $m "* ]]; then
        NEEDS="${dl_need[$m]}" step "abort_$m" 8 0 "$m: client leaves 5 s into a 60K prompt, seconds to the next answer" \
            abort_probe "$m"
    fi
    NEEDS="build_tools texts" step "nll_$m" 25 1 "$m: int8 quality gate (code, English, German)" \
        "$(if [[ $m == ministral || $m == inkling ]]; then echo quality_gate_seq; else echo quality_gate; fi)" "$m"
    finished[$m]=1
done

# Tokens of the split cache against the whole cache (Coder, scripts/golden-server.sh): record whole, compare
# with the split forced to 2,048 and 16,384 cells in VRAM. Speed: scripts/ab.py on the Coder, planned in the plan file.
# shellcheck disable=SC2329
golden_files() { # the Coder and its drafter where golden-server.sh and ab.py look for them
    python3 tools/get_model.py mtp-q8_0 --dest "$models_dir"
    mkdir -p "$models_dir/draft"
    ln -sf "$PWD/$models_dir/mtp-q8_0/mtp-Qwen3.8-Flash-Next-Q8_0.gguf" "$models_dir/draft/"
}
if [[ -n ${path[coder]:-} ]]; then
    export GOLDEN_CASES=base,reuse
    NEEDS="${dl_need[coder]:-build_tools}" step golden_files 3 1 "the Coder drafter for the golden and speed steps" golden_files
    NEEDS="golden_files" step golden_whole 15 1 "golden record, whole cache" env TONA_KV_SPLIT=0 \
        scripts/golden-server.sh record "$build"
    NEEDS="golden_whole" step golden_2k 15 0 "golden compare, split at 2K cells" env TONA_KV_SPLIT=1 TONA_KV_VRAM_GB=0.1 \
        scripts/golden-server.sh compare "$build"
    NEEDS="golden_whole" step golden_16k 15 0 "golden compare, split at 16K cells" env TONA_KV_SPLIT=1 TONA_KV_VRAM_GB=0.5 \
        scripts/golden-server.sh compare "$build"
    ab_build=$(basename "$build")
    ab() { # ab <id> <minutes> <title> <ab.py arguments...>
        local id=$1 est=$2 title=$3
        shift 3
        NEEDS="golden_files" step "$id" "$est" 0 "$title" scripts/ab.py --a "$ab_build" --b "$ab_build" "$@"
    }
    common=(--workload "short,long" --ctx "32768,262144" --max-rounds 12)
    ab speed_auto_off 20 "speed, auto against off at a context that fits (no slowdown)" --a-env TONA_KV_SPLIT=0 \
        --b-env TONA_KV_SPLIT=auto "${common[@]}"
    ab speed_split_16k 15 "speed, split at 16K cells against the whole cache at 64K" --a-env TONA_KV_SPLIT=0 \
        --b-env TONA_KV_SPLIT=1 --b-env TONA_KV_VRAM_GB=0.5 --workload ctx --ctx 65536 --max-rounds 12
    ab speed_always_auto 20 "speed, always against auto at 262144" --a-env TONA_KV_SPLIT=auto --b-env TONA_KV_SPLIT=1 \
        "${common[@]}"
    for ctx in 2048 16384 65536; do
        ab "speed_f16_int8_$ctx" 12 "speed, F16 against int8 at $ctx" --a-env TONA_KV_FORMAT=f16 \
            --b-env TONA_KV_FORMAT=int8 --workload ctx --ctx "$ctx" --max-rounds 12
    done
    ab speed_int8_split 12 "speed, int8 always against auto at 65536" --a-env TONA_KV_SPLIT=auto \
        --b-env TONA_KV_SPLIT=1 --workload ctx --ctx 65536 --max-rounds 12
fi

NEEDS="" step env_final 1 0 "hardware and quiet check after the run" env_final
echo
python3 "$probe" summary "$out/steps.tsv" | tee "$out/table.md"
exit "$fail"
