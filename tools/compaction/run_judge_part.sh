#!/usr/bin/env bash
# One model load for local_judge.py over review files: run_judge_part.sh SERVER_BIN OUT_SUFFIX REVIEW.json...
# writes REVIEW.json -> REVIEW.<OUT_SUFFIX>.json next to it. Environment as for run_curve_part.sh.
set -euo pipefail
server=$1 suffix=$2
shift 2
port=$(python3 -I -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
[ "$port" != 8662 ] || { echo "run_judge_part: port 8662 is taboo"; exit 1; }
log=$(mktemp "${TMPDIR:-/var/tmp}/judge-server.XXXXXX")
trap 'kill "${pid:-}" 2>/dev/null || true; wait "${pid:-}" 2>/dev/null || true; rm -f "$log"' EXIT
t0=$(date +%s)
# shellcheck disable=SC2086
TONA_EXPERT_PROFILE=${TONA_PROFILE:-} "$server" "${TONA_MODEL}" ${TONA_DRAFTER:-} --port "$port" --ctx "${SERVER_CTX:-32768}" >"$log" 2>&1 &
pid=$!
until curl -sf -m 1 "http://127.0.0.1:$port/status" | grep -q '"ready":true'; do
    kill -0 "$pid" 2>/dev/null || { tail -20 "$log"; echo "run_judge_part: server ended before it was ready"; exit 1; }
    [ $(($(date +%s) - t0)) -lt 600 ] || { echo "run_judge_part: not ready after 10 min"; exit 1; }
    sleep 1
done
for review in "$@"; do
    python3 "$(dirname "$0")/local_judge.py" "$review" "${review%.review.json}.$suffix.json" --server "127.0.0.1:$port"
    echo "judged $review"
done
