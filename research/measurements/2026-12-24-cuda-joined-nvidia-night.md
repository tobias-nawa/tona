# CUDA, joined state: Ornith crash past 16,384 tokens, deterministic trio, Qwen 4 at 100K (2026-12-24)

Runs of the joined state on one NVIDIA card. Correctness rows (A, B) hold on a loaded machine; the speed rows carry
"loaded machine" and go into no public table. The quiet repeat is a line of the common test (Qwen 4 100K once each on
the 12 GB card).

## Conditions

- Card: RTX 5060 Ti 16 GB (sm_120), PCIe 4.0 x8; EPYC 7B13, 396 GB RAM; driver 580.196.07, CUDA 13.5.
- One agent, `TONA_SEQS=1`, `TONA_LOOKBACK=off`. Binaries: 3b556ee7 (joined, before the fix) and d11edf31 (joined, with
  the Ornith fix).
- Prompts: Python standard library source cut to the token count by the server's own tokenizer, plus the line
  `Add type hints and docstrings to the last function above and show the complete result.` Every row is the first
  request after a fresh start.
- `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` were not run. Compiles ran beside the measurements:
  load average 20 to 33 at the Qwen 4 starts, 9 to 17 at the Ornith starts. All speed numbers below are from a loaded
  machine.

## A. Ornith crash past 16,384 prompt tokens

Ornith-1.5-35B Q4_K_M, `TONA_CTX_AUTO=1`, context 262,144, 129 slots, a 20,033-token prompt as the first request.

| Binary and setting | Result | Prefill | Decode (tokens per pass) |
|---|---|---|---|
| 3b556ee7, as is | server dies: `CUDA pf sync route: an illegal memory access` (Xid 31); same in a second fresh start | - | - |
| 3b556ee7, `TONA_KV_STEP_INIT=32768` | runs | 8.6 s | 86.0 tok/s decode (2.38) |
| 3b556ee7, `TONA_NO_MTP=1` | runs | 8.2 s | 72.8 tok/s decode (1.00) |
| d11edf31 (fix), as is | runs | 8.6 s | 79.9 to 87.2 tok/s decode |

The answer hash of the two controls is 76617754ee13323b. Cause: the head's KV starts at 16,384 cells and the prefill
did not grow it. The fix is in d11edf31.

## B. Deterministic trio (d11edf31)

`TONA_DETERMINISTIC=1`, the same 20,033-token prompt, first request.

| Setting | Answer hash | Prefill | Decode |
|---|---|---|---|
| head on | 44ba170bd2a38127 | 8.7 s | 87.2 tok/s |
| `TONA_NO_MTP=1` | 44ba170bd2a38127 | 8.1 s | 79.3 tok/s |
| `TONA_KV_STEP_INIT=32768`, head on | 44ba170bd2a38127 | not read | not read |

All three answers are identical. Without `TONA_DETERMINISTIC` the head-on answers differ from run to run
(76617754ee13323b, 04aec033c13f5104, 4fdcef19fa76f731) because the pass width varies; that is not a copy fault.

## C. Qwen4-35B-A3B Q4_K_M at 100K (loaded machine)

100,037-token prompt, head on, context 262,144, d11edf31, `TONA_DETERMINISTIC=1`, prefill then 200 decode tokens,
first request.

| Cache | Slots | KV in VRAM | Prefill | Decode (tokens per pass) | Answer hash |
|---|---|---|---|---|---|
| whole (`TONA_KV_SPLIT=0`) | 108 | 3.55 GB int8 | 136.9 s | 70.7 tok/s (2.29) | 98ec5305c7f4172e |
| the rule's pick (`TONA_CTX_AUTO=1`): 32,000 hot cells | 145 | 0.90 GB | 127.6 s (-6.8%) | 67.1 tok/s (2.29), -5.1% | 98ec5305c7f4172e |

Same answer in both. Before the staging of the cold cells (4a0aaf5d), the fixed split with 0.55 GB hot KV took 187.0 s
prefill at 71.0 tok/s decode; the whole cache 137.9 s at 67.4 tok/s.

## D. Qwen 4 automatic start (d11edf31, decode, loaded machine)

| Prompt | Automatic start | Old fixed split | Tokens per pass (automatic) |
|---|---|---|---|
| 2K code | 97.8 tok/s | 99.6 | 2.25 |
| 2K prose | 96.3 tok/s | 102.4 | 2.01 |
| 20K code | 92.5 tok/s | 99.2 | 2.02 |

## E. Ornith at 100K, and the lowest free VRAM (loaded machine)

Ornith Q4_K_M, 100,026-token prompt then 200 tokens, `TONA_DETERMINISTIC=1`, head on, load average 20 to 30, d11edf31.

| Cache | Context | Slots | Prefill | Decode (tokens per pass) | Answer hash |
|---|---|---|---|---|---|
| whole | 110,000 | 156 | 56.4 s | 66.6 tok/s (3.06) | cf118eb717bff765 |
| the rule's pick, all cells in VRAM | 262,144 | 129 | 57.6 s | 62.0 tok/s | cf118eb717bff765 |

Same answer in both. Lowest free VRAM during the runs, sampled every 500 ms (MiB, after load, then lowest):

| Model and cache | After load | Lowest |
|---|---|---|
| Qwen 4, whole | 4,002 | 2,456 |
| Qwen 4, the rule's pick | 1,498 | 1,032 |
| Ornith, whole | 1,984 | 700 |
| Ornith, the rule's pick | 3,946 | 2,402 |

## F. Qwen 4, the rule's start against the fixed split (loaded machine)

Qwen4-35B-A3B Q4_K_M, 20K code prompt, first request, `TONA_DETERMINISTIC=1`, head on, context 262,144, order A B B A,
load average 17, d11edf31.

| Arm | Start | Decode, run 1 | Decode, run 2 |
|---|---|---|---|
| A | fixed split: 142 slots, 1.08 GB cache in VRAM | 100.7 tok/s | 98.4 tok/s |
| B | the rule's own start: 32,000 hot cells, 145 slots, 0.90 GB | 100.6 tok/s | 98.5 tok/s |

Difference 0.00%, interval [-1.28, +1.28]%; the same answer in all four runs (hash 3a9c4179c7cc1bc5). The gap in section D at 20K code
(92.5 tok/s for the automatic start against 99.2 for the fixed split) came from single runs of two builds at loads of
21 to 33, not from the start. The -6.8% of section C is the prefill at 100K, a pair on one build, and is unrelated.

## G. Pending

The scan speed pairs will be added here as they land.

## Limits

One run per row. The load was high, so the speed differences between rows are not separated from it; only A and B (a
crash, and identical hashes) are correctness statements. No row is a public speed figure.
