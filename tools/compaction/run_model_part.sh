#!/usr/bin/env bash
# One part of the model round: starts a server of its own on a free port (never 8662), waits until it is ready
# (the load time goes to the log), runs the replay rig against it and stops the server. Summaries are cached by request
# hash, so a part that is cut off continues where it stopped.
#
#   run_model_part.sh SERVER_BIN REPLAY_BIN OUT_DIR CACHE_DIR VARIANT CTX CHARS_PER_TOKEN OVERHEAD STRIDE MESSAGES [MESSAGES...]
#
# Environment: TONA_MODEL, TONA_DRAFTER (flags), TONA_PROFILE as for `just`; SERVER_CTX (default 32768);
# REPLAY_EXTRA (more flags of the replay rig, e.g. --keep-tail 8000).
set -euo pipefail
server=$1 replay=$2 out=$3 cache=$4 variant=$5 ctx=$6 cpt=$7 overhead=$8 stride=$9
shift 9
port=$(python3 -I -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
[ "$port" != 8662 ] || { echo "run_model_part: port 8662 is taboo"; exit 1; }
log=$out/server-$port.log
mkdir -p "$out" "$cache"
trap 'kill "${pid:-}" 2>/dev/null || true; wait "${pid:-}" 2>/dev/null || true' EXIT
t0=$(date +%s)
# shellcheck disable=SC2086
TONA_EXPERT_PROFILE=${TONA_PROFILE:-} "$server" "${TONA_MODEL}" ${TONA_DRAFTER:-} --port "$port" --ctx "${SERVER_CTX:-32768}" >"$log" 2>&1 &
pid=$!
until curl -sf -m 1 "http://127.0.0.1:$port/status" | grep -q '"ready":true'; do
    kill -0 "$pid" 2>/dev/null || { tail -20 "$log"; echo "run_model_part: server ended before it was ready"; exit 1; }
    [ $(($(date +%s) - t0)) -lt 600 ] || { echo "run_model_part: not ready after 10 min"; exit 1; }
    sleep 1
done
echo "load_s $(($(date +%s) - t0))"
read -r -a extra <<<"${REPLAY_EXTRA:-}"
for m in "$@"; do
    name=$(basename "$m" .json)
    t1=$(date +%s)
    "$replay" --messages "$m" --out "$out/$name" --variant "$variant" --n-ctx "$ctx" --chars-per-token "$cpt" \
        --overhead "$overhead" --stride "$stride" --server "127.0.0.1:$port" --summary-cache "$cache" "${extra[@]}"
    echo "part $name wall_s $(($(date +%s) - t1))"
done
