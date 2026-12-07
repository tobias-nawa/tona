#!/bin/sh
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# The recorded CPU-only run of the retrieval yardstick (plan: research/measurements/2026-11-30-retrieval-yardstick.md).
# Queue it as a cpu job:  scripts/gpu_queue.py --kind cpu --label retrieval-lexical -- bench/retrieval/run_lexical.sh
# Needs no GPU, no venv and no network (standard library only). Output: work/retrieval/<date>-lexical/.
set -eu
cd "$(dirname "$0")/../.."
rev=${REV:-origin/main}
out=work/retrieval/$(date +%Y-%m-%d)-lexical
mkdir -p "$out"
python3 tools/quiet_check.py --json > "$out/quiet-before.json" || true
python3 tools/hw_report.py > "$out/hw.md"
python3 bench/retrieval/make_queries.py --rev "$rev" --out "$out/queries.jsonl" 2> "$out/queries.log"
arms=grep,grep-rare,bm25,fts5-trigram,fts5-trigram-and,fts5-unicode61
for round in 1 2 3 4 5; do
    python3 bench/retrieval/evaluate.py --rev "$rev" --queries "$out/queries.jsonl" --arms "$arms" --split dev \
        --chunk-tokens 256 --overlap 32 --out "$out/dev-256-r$round" > /dev/null 2> "$out/dev-256-r$round.log"
done
python3 bench/retrieval/evaluate.py --rev "$rev" --queries "$out/queries.jsonl" --arms bm25,fts5-trigram,fts5-trigram-and,fts5-unicode61 \
    --split dev --chunk-tokens 512 --overlap 64 --out "$out/dev-512-r1" > /dev/null 2> "$out/dev-512-r1.log"
python3 bench/retrieval/purge_probe.py --dir "$out/purge" --rev "$rev" > "$out/purge.txt"
python3 tools/quiet_check.py --compare "$out/quiet-before.json" > "$out/quiet-after.md" || true
echo "done: $out"
