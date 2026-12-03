date: 2026-11-30
question: Which lexical arm is the base of the local search index, and does an FTS5 delete purge (#48, #66)? (CPU only, 1,930 dev queries over this repository at `3bbd2a90`, 5 rounds; machine disturbed after the run)
setup: `bench/retrieval/run_lexical.sh`: grep, own BM25, SQLite FTS5 trigram and unicode61 over 26,341 chunks of 256 pieces
result: hit@10 per class (heading 647, symbol-doc 652, symbol-name 617, commit 14): BM25 0.971 / 1.000 / 0.935 / 0.929, FTS5 trigram 0.946 / 0.997 / 0.925 / 0.929, grep 0.825 / 0.963 / 0.925 / 0.643; query time p95 at most 30 ms for every FTS5 arm (BM25 up to 38 ms); trigram index 3.2 times the text; FTS5 purge: no trace with `secure_delete=ON` plus `optimize`
file: research/measurements/2026-11-30-retrieval-yardstick.md
