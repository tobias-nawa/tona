#!/usr/bin/env bash
# One model load for the budget curve: for every session the engine and the harness simulation each compact the history
# once, at one cut point, at every budget (tokens of the rewritten history without the overhead). The engine fills the
# summary cache first (its misses are the only model calls it makes), the harness needs one summary call per budget.
#
#   run_curve_part.sh SERVER_BIN REPLAY_BIN OUT_DIR CACHE_DIR CTX CHARS_PER_TOKEN OVERHEAD "BUDGETS" NAME:MESSAGES:CUT...
#
# Environment as for run_model_part.sh (TONA_MODEL, TONA_DRAFTER, TONA_PROFILE); SERVER_CTX (default 140000);
# ENGINE_EXTRA: more arguments of the engine runs (a variant under test); CURVE_ARMS=engine skips the harness runs.
set -euo pipefail
server=$1 replay=$2 out=$3 cache=$4 ctx=$5 cpt=$6 overhead=$7 budgets=$8
shift 8
port=$(python3 -I -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
[ "$port" != 8662 ] || { echo "run_curve_part: port 8662 is taboo"; exit 1; }
mkdir -p "$out" "$cache"
trap 'kill "${pid:-}" 2>/dev/null || true; wait "${pid:-}" 2>/dev/null || true' EXIT
t0=$(date +%s)
# shellcheck disable=SC2086
TONA_EXPERT_PROFILE=${TONA_PROFILE:-} "$server" "${TONA_MODEL}" ${TONA_DRAFTER:-} --port "$port" --ctx "${SERVER_CTX:-140000}" >"$out/server-$port.log" 2>&1 &
pid=$!
until curl -sf -m 1 "http://127.0.0.1:$port/status" | grep -q '"ready":true'; do
    kill -0 "$pid" 2>/dev/null || { tail -20 "$out/server-$port.log"; echo "run_curve_part: server ended before it was ready"; exit 1; }
    [ $(($(date +%s) - t0)) -lt 600 ] || { echo "run_curve_part: not ready after 10 min"; exit 1; }
    sleep 1
done
echo "load_s $(($(date +%s) - t0))"
common=(--server "127.0.0.1:$port" --summary-cache "$cache" --n-ctx "$ctx" --chars-per-token "$cpt" --overhead "$overhead"
    --stride 1 --trigger 0.01)
for spec in "$@"; do
    IFS=: read -r name messages cut <<<"$spec"
    for n in $budgets; do
        t1=$(date +%s)
        # shellcheck disable=SC2086
        "$replay" --messages "$messages" --from "$cut" --to "$cut" "${common[@]}" --variant engine --budget "$n" \
            ${ENGINE_EXTRA:-} --out "$out/$name/engine-$n" >/dev/null
        [ "${CURVE_ARMS:-both}" = both ] || { echo "point $name $n wall_s $(($(date +%s) - t1))"; continue; }
        summary=$((n * 4 / 10 > 3000 ? 3000 : n * 4 / 10))
        "$replay" --messages "$messages" --from "$cut" --to "$cut" "${common[@]}" --variant harness \
            --keep-tail "$((n - summary))" --summary-tokens "$summary" --out "$out/$name/harness-$n" >/dev/null
        echo "point $name $n wall_s $(($(date +%s) - t1))"
    done
done
