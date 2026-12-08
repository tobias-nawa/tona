date: 2026-12-08
question: Chunked prefill and decode interleaving (#3, PR #584): 1/2/4-agent TTFT, active decode gap, and deterministic identity on RX 9060 XT (`TONA_PREFILL_INTERLEAVE=0` vs `1`)
setup: RX 9060 XT 16 GB (`hip-gfx1200`), Ornith 1.5 35B Q4_K_M, `--ctx 32768`, `TONA_SEQS=4`, 3 paired rounds (`base`/`new`), distinct 4.2K to 6.1K cold prompts -> 64 tokens
result: Solo 4.2K neutral (TTFT 1.018 vs 1.009 s, -0.9%; decode 98.1 vs 98.3 tok/s, +0.2%); 2 concurrent agents: 1st TTFT 2.008 -> 1.229 s (-38.8%), median TTFT 2.281 -> 2.055 s (-9.9%), active decode gap 0.343 s; 4 concurrent agents: 1st TTFT 3.808 -> 1.028 s (-73.0%, 3.7x faster), finding: 2nd-4th TTFT +21.7% to +30.8% and wall +19.8% from 2K non-layered chunking + round-robin; 6/6 SHA-256 bit-identical under `TONA_DETERMINISTIC=1`
file: research/measurements/2026-12-08-chunked-prefill-interleave-rx9060xt.md
