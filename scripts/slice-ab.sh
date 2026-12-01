#!/usr/bin/env bash
# Stall of a decoding conversation while another prefills a long prompt, two arms (issue #175): `fixed` = 4096 tokens per
# slice (TONA_PREFILL_SLICE=4096), `time` = slices by time, the others decode as long as the slice took (the default), `timew` = slices by time, the
# others decode TONA_PREFILL_YIELD_MS each time (experiment). One server start per arm and order entry, the
# model Ornith 35B Q4_K_M without a drafter (a drafter forces TONA_SEQS=1, and the run needs three conversations).
# Usage: scripts/slice-ab.sh OUT.jsonl [build dir, default work/build/engine]
# Environment: ORDER="fixed time" (arms in this order, one server start each), ROUNDS=3, CHARS="48000 192000" (long
# prompt sizes in characters, about 16K and 64K tokens), DET=0 (1: TONA_DETERMINISTIC=1, the identity run), PORT=8093.
# Each output line is one round of scripts/slice_stall.py plus the arm, the depth and the order index.
set -euo pipefail
# shellcheck source=/dev/null
source "$(dirname "$0")/gpu-lock.sh"
cd "$(dirname "$0")/.."
out=${1:?usage: scripts/slice-ab.sh OUT.jsonl [build dir]}
build=${2:-work/build/engine}
scripts/build-fresh.sh "$build" tona-server || exit 2
port=${PORT:-8093}
model=work/models/ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf
limit=$(( $(awk '/^MemTotal:/ {print $2}' /proc/meminfo) / 1048576 - 6 ))G
mkdir -p work/tmp
log=$(mktemp -d work/tmp/slice-ab.XXXXXX)
pid=""
stop_server() {
    if [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null; then
        kill "$pid" 2>/dev/null || true
        for _ in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
        kill -0 "$pid" 2>/dev/null && kill -9 "$pid" 2>/dev/null || true
    fi
    pid=""
    return 0
}
trap stop_server EXIT
# shellcheck source=/dev/null
source toolchain/env.sh
python3 -I tools/hw_report.py >"$log/hw-before.txt" 2>&1 || true
python3 -I tools/quiet_check.py >"$log/quiet-before.txt" 2>&1 || true
i=0
for arm in ${ORDER:-fixed time}; do
    extra=()
    [[ $arm == fixed ]] && extra=(TONA_PREFILL_SLICE=4096)
    [[ $arm == timew ]] && extra=(TONA_PREFILL_WINDOW_FIXED=1)
    systemd-run --user --scope -q -p MemoryMax="$limit" -p MemorySwapMax=0 \
        env TONA_DETERMINISTIC="${DET:-0}" ${DIAG:+TONA_PF_DEBUG=1} TONA_SEQS=3 ROCR_VISIBLE_DEVICES=0 "${extra[@]}" \
        "$build/tona-server" "$model" --port "$port" --ctx 81920 >>"$log/server-$i-$arm.log" 2>&1 &
    pid=$!
    for _ in $(seq 1 900); do
        kill -0 "$pid" 2>/dev/null || { echo "server exited early, see $log/server-$i-$arm.log"; exit 1; }
        if curl -fs "http://127.0.0.1:$port/status" 2>/dev/null | python3 -I -c 'import json,sys; sys.exit(0 if json.load(sys.stdin).get("ready") else 1)' 2>/dev/null; then break; fi
        sleep 1
    done
    for chars in ${CHARS:-48000 192000}; do
        python3 -I scripts/slice_stall.py "$port" --rounds "${ROUNDS:-3}" --long-chars "$chars" --salt "s$chars" |
            python3 -I -c 'import json,sys
for line in sys.stdin:
    row = json.loads(line); row.update(arm=sys.argv[1], chars=int(sys.argv[2]), order=int(sys.argv[3])); print(json.dumps(row))' "$arm" "$chars" "$i" |
            tee -a "$out"
    done
    stop_server
    i=$((i + 1))
done
python3 -I tools/quiet_check.py >"$log/quiet-after.txt" 2>&1 || true
echo "logs: $log"
