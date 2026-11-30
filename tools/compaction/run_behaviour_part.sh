#!/usr/bin/env bash
# One model load for points of the behavioural benchmark (run_behaviour.py): the server starts once, every point
# PREFIX:START:CYCLES runs against it.
#
#   run_behaviour_part.sh SERVER_BIN REPLAY_BIN OUT_DIR CACHE_DIR BUDGET DYNAMIC PREFIX:START:CYCLES...
#
# Environment as for run_curve_part.sh (TONA_MODEL, TONA_DRAFTER, TONA_PROFILE); SERVER_CTX (default 140000).
set -euo pipefail
server=$1 replay=$2 out=$3 cache=$4 budget=$5 dynamic=$6
shift 6
port=$(python3 -I -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
[ "$port" != 8662 ] || { echo "run_behaviour_part: port 8662 is taboo"; exit 1; }
mkdir -p "$out" "$cache"
trap 'kill "${pid:-}" 2>/dev/null || true; wait "${pid:-}" 2>/dev/null || true' EXIT
t0=$(date +%s)
# shellcheck disable=SC2086
TONA_EXPERT_PROFILE=${TONA_PROFILE:-} "$server" "${TONA_MODEL}" ${TONA_DRAFTER:-} --port "$port" --ctx "${SERVER_CTX:-140000}" >"$out/server-$port.log" 2>&1 &
pid=$!
until curl -sf -m 1 "http://127.0.0.1:$port/status" | grep -q '"ready":true'; do
    kill -0 "$pid" 2>/dev/null || { tail -20 "$out/server-$port.log"; echo "run_behaviour_part: server ended before it was ready"; exit 1; }
    [ $(($(date +%s) - t0)) -lt 600 ] || { echo "run_behaviour_part: not ready after 10 min"; exit 1; }
    sleep 1
done
echo "load_s $(($(date +%s) - t0))"
for spec in "$@"; do
    IFS=: read -r prefix start cycles <<<"$spec"
    t1=$(date +%s)
    python3 "$(dirname "$0")/run_behaviour.py" "$prefix" --start "$start" --cycles "$cycles" --server "127.0.0.1:$port" \
        --replay "$replay" --cache "$cache" --out "$out" --budget "$budget" --dynamic "$dynamic" ${BEHAVIOUR_ARMS:+--arms "$BEHAVIOUR_ARMS"}
    echo "point $prefix $start $cycles wall_s $(($(date +%s) - t1))"
done
