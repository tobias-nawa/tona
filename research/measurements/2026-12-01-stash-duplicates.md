# Duplicate KV and state residual in stashed checkpoints (CPU, 2026-12-01)

Issue #163, follow-up of research note 78 (checkpoint compression, PR 164) section 6. A byte comparison and a small SVD on checkpoint
files that already exist, no GPU, no speed claim.

## Plan

| Item | Plan |
|---|---|
| Question | How many bytes of the stash are a copy of another checkpoint of the same conversation, and is the DeltaNet state residual between two checkpoints low rank? |
| Decision it serves | Build KV prefix sharing if the duplicate is at least 20 % of the stash bytes of conversations with two or more checkpoints. Build a state codec only if the state is above 20 % of the bytes that remain after that (78, section 6) |
| Data | 17 SSD checkpoint files of Coder written on 2026-11-03 by one Claude Code session (format v3, 15.4 GB, two prompt families, 2,348 to 106,391 tokens). Nothing new is produced |
| Step 1 | Per file: longest common token prefix with every shorter file, then byte comparison of KV (13 attention layers x prefix x 1,152 B) and indexer pool (complete blocks of 4 rows) against the file with the longest prefix. Count equal bytes |
| Step 2 | Per chosen pair (A shorter, B longer): the 36 DeltaNet layers x 48 heads = 1,728 matrices of 128 x 128 F32 from each state; R = B - A; SVD of R; rank for 95 % of the energy; relative error of A + rank-r(R) against B for r = 2, 4, 8, 16, 32; relative error of a per-column INT8 and INT4 round trip of B |
| Expectation 1 | From the token prefixes alone (17,000 bytes per token of KV plus pool, assuming equal bytes): the duplicate is 8.2 of 15.4 GB = 53 % (tolerance: 0 to 53 %; below 53 % means the bytes of one prefix differ between two prefills) |
| Expectation 2 | State = 17 x 149.3 MB = 16.4 % of the directory, 35 % after the duplicate is removed (tolerance +-3 points) |
| Expectation 3 | Median rank for 95 % of the residual energy at most 8 for spans of 4K to 40K tokens (WEAVE reports 2 on Qwen3.5 up to 8K tokens, 5 at 122K); for Coder unknown |
| Size | The answer is two ratios against two thresholds of 20 %, and a rank against a limit of 8: one pass over every file is the whole population, so no repeat is needed (the comparison is deterministic). 1,728 SVDs per pair take about 5 s; ten pairs; the reading of about 25 GB from the SSD sets the time: under 15 minutes |
| Tooling active | none: no `TONA_*` variable, no profiler, no server; numpy only, `scripts/gpu_queue.py --kind cpu` |
| Not claimed | no timing; the checkpoint chain is the worst case (every checkpoint kept), a RAM stash keeps up to three per conversation, so the share a real RAM stash saves is read from the pairs, not from the 53 % |

## Test conditions (before)

### Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 14.21 GiB held by others before the run, 100 % busy before the run
- RAM: 60.5 GiB, 25.9 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.1.52802-9999
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 9.69, 10.08, 12.3
- CPU use by other programs over 0.5 s: 8.9 % of all threads, swap in use 8.0 GiB
- sandbox: no
- Commit: `bc10a136` (dirty tree)
- Quiet check before (2026-12-01 04:52): do not measure (VRAM held by others, load 8.4). The run reads files and runs numpy on the CPU and claims no speed, so the warning does not change the result.

## Result 1: duplicate KV and pool

Every KV and pool byte inside a shared token prefix is equal to the byte of the earlier file (equal bytes = prefix tokens x 1,152 B x 13 layers, to the byte; the pool misses only the unfinished block of 4 rows). Prefill slices of different size give the same bytes.

| Whole directory (17 files, every checkpoint kept) | Bytes |
|---|---|
| Files | 15,448 MB |
| Duplicate KV and pool (against the earlier file with the longest token prefix) | 8,198 MB = **53.1 %** (expected 53 %) |
| State (17 x 149.3 MB) | 16.4 % before, **35.0 %** after the duplicate is removed (expected 35 %) |

Pairs of two checkpoints of one conversation (what a RAM stash holds), duplicate bytes of the second file against the first:

| First | Second | Both files | Duplicate | Share of the pair |
|---|---|---|---|---|
| 8,211 | 12,046 | 636 MB | 137 MB | 21.5 % |
| 12,046 | 18,201 | 802 MB | 200 MB | 25.0 % |
| 18,201 | 31,482 (fork at 12,062) | 1,126 MB | 201 MB | 17.8 % |
| 31,482 | 48,621 | 1,632 MB | 524 MB | 32.1 % |
| 48,621 | 91,312 | 2,628 MB | 809 MB | 30.8 % |
| 91,312 | 105,990 | 3,582 MB | 1,519 MB | 42.4 % |
| 30,531 | 35,728 | 1,401 MB | 508 MB | 36.3 % |
| 35,728 | 41,907 | 1,591 MB | 595 MB | 37.4 % |
| 46,799 | 52,009 | 1,943 MB | 779 MB | 40.1 % |

Eight of nine pairs are at 21 % or more; the share grows with the context because the state and the new tokens are the only parts that are not shared.

## Result 2: state residual between two checkpoints

36 DeltaNet layers x 48 heads = 1,728 matrices of 128 x 128 per state, 12 pairs (spans 3,835 to 97,779 tokens). Medians over the matrices; relative Frobenius error against the state B.

| Quantity | Range over the 12 pairs |
|---|---|
| ||B - A|| / ||B|| (size of the residual) | 0.61 to 1.16 (the residual is as large as the state) |
| Rank for 95 % of the residual energy, median | 8 to 17 (only 1 pair at 8); 90th percentile 36 to 43 |
| Share of matrices with rank at most 8 | 29 to 52 % |
| Error of A + rank-8 residual | median 0.16 to 0.24, P95 0.49 to 0.69 |
| Error of A + rank-16 residual | median 0.10 to 0.14, P95 0.33 to 0.54 |
| Error of A + rank-32 residual | median 0.04 to 0.06, P95 0.20 to 0.34 |
| Per-column INT8 round trip of B (4x on F32) | median 0.011, P95 0.017 to 0.018 |
| Per-column INT4 round trip of B (8x on F32) | median 0.19, P95 0.27 to 0.28 |

No dependence on the span: 3.8K and 98K tokens give the same rank. Expectation 3 (rank at most 8) is **not met**: 8 to 17, against 2 to 5 that WEAVE reports for Qwen3.5.

Size of the three codecs on the 113 MB of DeltaNet matrices per state (INT8 factors, F32 anchor not counted):

| Codec | Per matrix | Ratio | Median error |
|---|---|---|---|
| INT8 per column | 16 KB | 4x | 0.011 |
| INT4 per column | 8 KB | 8x | 0.19 |
| Rank-32 residual (INT8 factors) | 8 KB | 8x | 0.05 (P95 0.2 to 0.34) |
| Rank-16 residual | 4 KB | 16x | 0.12 (P95 0.33 to 0.54) |

At the same 8x, the residual has a quarter of the INT4 error but five times the INT8 error. Against INT8 it gains 2x in size for the shared-anchor case only and needs the anchor stored besides.

## Decision

| Rule (78, section 6) | Result | Decision |
|---|---|---|
| Duplicate at least 20 % of the stash bytes of conversations with two checkpoints | 17.8 to 42.4 % per pair, 8 of 9 pairs at 21 % or more, 53.1 % for the whole chain | **Build KV prefix sharing** (refcounted KV and pool segments by token prefix; no loss, bit-exact) |
| State above 20 % of the bytes left after that | 35.0 % | A state codec is worth testing, but **INT8, not WEAVE**: INT8 takes the state matrices from 113 to 28 MB, 85 MB per stash, 1.45 GB of the 7.25 GB left (20 %); the rank-32 residual would add 0.24 GB (3 %) and costs five times the error |
| Quality check of rule 3 | not run: needs the GPU | Top-1 and KL after a restore from an INT8 state, one GPU run, before any merge |

Observation, not tested: 35 MB of the 149 MB state (conv ring 16 MB, pending buffers 19 MB per stash) are not matrices. Whether the pending buffers must be stored at all is a question for the code owner.

## Limits

- One session, one model (Coder), one conversation family, files from 2026-11-03 (format v3, no drafter ring). The state layout (matrix positions) follows the allocation order in `engine/gpu/arch/qwen4exp/layer.cpp`; the sizes add up to the file size to the byte and the block norms are stable (median 0.51, maximum 17) at that offset and not at a shifted one.
- The chain keeps every checkpoint, so the 53 % is the upper bound; the pair table is what a stash of two checkpoints saves.
- The SVD residual is the best rank-r approximation of the true residual, so the errors are a lower bound of what a sketch-based encoder (WEAVE) reaches.
- No quality or speed claim on any model output: the state error is the matrix error, not the top-1 or KL after a restore.

## Test conditions (after)

- Quiet check (2026-12-01 05:36:11): warning
  - warning: other programs use 13.5 % of all CPU threads
  - warning: load average 20.26 is high (it lags a minute)
  - warning: 1.4 GiB of 15.9 GiB VRAM are held by others

Run: `scripts/gpu_queue.py --kind cpu`, numpy 2.4.6, 17 files read from the SSD; the script is not kept in the repository (one-time).
