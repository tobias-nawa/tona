#!/bin/sh
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# One call from a fresh checkout: every arm of the retrieval yardstick on the dev split, both query sets.
#
#   bench/retrieval/run_all.sh                 # all arms, quoting and paraphrase queries
#   ARMS=bm25,dense:qwen3-0.6b bench/retrieval/run_all.sh   # a subset
#   SPLIT=holdout ARMS=... bench/retrieval/run_all.sh   # the held-out split: once, after the settings are fixed on dev
#   STAGE=1 bench/retrieval/run_all.sh         # staged: 1 lexical + qwen3 dense/hybrid, 2 other models, 3 rerank + late
#                                              # read each stage's summary and log before starting the next
#
# Needs: git with the commit named in bench/retrieval/data/commit.txt, python3.11+ with venv, network for pip and
# Hugging Face (about 12 GB of model files), an NVIDIA GPU for speed (CPU works, hours). Everything it writes is
# under work/: the venv, the model files (HF_HOME=work/hf-cache), the vector cache and the results.
# Plan and size: research/measurements/2026-11-30-retrieval-yardstick.md. It runs no engine and takes no GPU lock: on a
# shared machine queue it with scripts/gpu_queue.py --kind gpu.
set -eu
cd "$(dirname "$0")/../.."
root=$(pwd)
rev=${REV:-$(cat bench/retrieval/data/commit.txt)}
git cat-file -e "$rev^{commit}" 2>/dev/null || { echo "commit $rev is not in this clone: git fetch origin" >&2; exit 1; }
export HF_HOME="$root/work/hf-cache"
bench/retrieval/venv.sh
py="$root/work/venv-retrieval/bin/python"
lex=fts5-trigram,fts5-unicode61,bm25,grep-rare
q3=dense:qwen3-0.6b,dense:qwen3-0.6b+dim=512+int8,hybrid:qwen3-0.6b,hybrid:qwen3-0.6b+dim=512+int8
case "${STAGE:-all}" in
    1) default="$lex,$q3" ;;
    2) default="fts5-trigram,dense:qwen3-0.6b,dense:embeddinggemma2,hybrid:embeddinggemma2,dense:jina-code-1.5b,hybrid:jina-code-1.5b" ;;
    3) default="fts5-trigram,bm25,hybrid:qwen3-0.6b+lex=both+route=6,rerank:qwen3-0.6b:qwen3-0.6b+lex=both+route=6,late:lateon-edge,late:lateon" ;;
    tune) h=hybrid:qwen3-0.6b
        default="fts5-trigram,bm25,dense:qwen3-0.6b,$h,$h+rrf=10,$h+w=2,$h+w=3,$h+level=file,$h+lex=bm25,$h+lex=both,$h+lex=both+level=file,$h+lex=both+w=2,$h+lex=bm25+level=file,$h+lex=bm25+level=file+w=2" ;;
    route) h=hybrid:qwen3-0.6b+lex=both
        default="fts5-trigram,bm25,dense:qwen3-0.6b,$h+route=6,$h+route=6+qw=0.5,$h+route=6+qw=0.25,$h+route=6+qw=0.1" ;;
    final) h=hybrid:qwen3-0.6b+lex=both+route=6
        l=lhybrid:lateon+lex=both+route=6
        default="fts5-trigram,bm25,dense:qwen3-0.6b,$h,$h+qw=0.5,$h+qw=0.25,rerank:qwen3-0.6b:qwen3-0.6b+lex=both+route=6+rq,late:lateon,$l,$l+qw=0.5,lhybrid:lateon-edge+lex=both+route=6" ;;
    final2) l=lhybrid:lateon+lex=both+route=6
        default="fts5-trigram,bm25,late:lateon,$l+qw=0.5,$l+qw=0.25,$l+qw=0.1,$l+qw=0" ;;
    all) default="$lex,$q3,rerank:qwen3-0.6b:qwen3-0.6b,dense:embeddinggemma2,hybrid:embeddinggemma2,dense:jina-code-1.5b,hybrid:jina-code-1.5b,late:lateon-edge,late:lateon" ;;
    *) echo "STAGE must be 1, 2, 3, tune, route, final, final2 or all" >&2; exit 1 ;;
esac
arms=${ARMS:-$default}
out="$root/work/retrieval/$(date +%Y-%m-%d)-stage${STAGE:-all}${SPLIT:+-$SPLIT}"
mkdir -p "$out"
python3 tools/quiet_check.py --json > "$out/quiet-before.json" || true
python3 tools/hw_report.py > "$out/hw.md"
"$py" -m pip freeze > "$out/freeze.txt"
python3 bench/retrieval/make_queries.py --rev "$rev" --out "$out/queries-quoting.jsonl" 2> "$out/queries.log"
cat "$out/queries-quoting.jsonl" bench/retrieval/data/paraphrase-queries.jsonl > "$out/queries-all.jsonl"
"$py" bench/retrieval/evaluate.py --rev "$rev" --queries "$out/queries-all.jsonl" --arms "$arms" --split "${SPLIT:-dev}" \
    --baseline fts5-trigram --chunk-tokens 256 --overlap 32 --out "$out/dev-all" > "$out/dev-all.stdout" 2> "$out/dev-all.log"
python3 tools/quiet_check.py --compare "$out/quiet-before.json" > "$out/quiet-after.md" || true
echo "done: $out/dev-all.summary.json (log: $out/dev-all.log)"
