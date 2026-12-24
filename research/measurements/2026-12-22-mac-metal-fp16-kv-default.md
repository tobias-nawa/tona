# Mac: FP16 K and V by default (Ornith, Bolt, Qwen4) and Qwen4's raw indexer key ring

Branch `fix/rc9-metal-kv` (#1638, point 4). Two changes:

1. `TONA_METAL_KV_FP16` defaults to 1. For Ornith (`qwen35moe`) and Bolt (`nemotron_h`) this switches on what
   [2026-12-02-mac-metal-fp16-kv.md](2026-12-02-mac-metal-fp16-kv.md) measured as opt-in; `=0` brings f32 back.
2. Qwen4 (`qwen4exp`) gets FP16 K and V (new `attend_part_f16`, `attend_t_f16`; the existing
   `attend_prefill_256_g_f16`) and keeps only the last `idx_block + BMAX` = 12 raw indexer keys per QSA layer in a
   ring inside the recurrent state, as HIP does (`kMegaRawRing`). The MTP head's layer keeps all raw keys.

## What the 2026-12-02 measurement covers, and what changed since

- Covered: Ornith 35B and Bolt 74B (real models), FP16 against f32 on build `139becca` (dirty tree), quality at
  10K prefill plus 256 and 2,048 decode tokens (code and shell text), `tona-bench -b 1` at 16K and 64K, and the
  server with MTP (Ornith) and LiLiCorr (Bolt) at 15K and 62K. Not covered: 2K, Qwen4, a build of current main.
- Changed since in the code those runs used: the FP16 kernels themselves are unchanged; main moved by many commits
  (attention slicing, arena, server). This round repeats the quality check and the speed at 2K, 16K and 64K on the
  current code.

## Size per position (from the code: `seq_layout`, `layout_of`)

| Model | Attention layers | f32 per position | FP16 per position | 64K, one conversation |
|---|---:|---:|---:|---|
| Qwen4 | 10 QSA | 47.4 KB (K+V 4096 B, raw key 512 B, pool 128 B per layer) | 21.8 KB (K+V 2048 B, pool 128 B; ring in the state) | 3.10 GB -> 1.43 GB |
| Ornith | 10 | 40.96 KB (2 KV heads x 256 x 4 B x 2 x 10) | 20.48 KB | 2.68 GB -> 1.34 GB |
| Bolt | 6 | 24.58 KB | 12.29 KB | 1.61 GB -> 0.81 GB |

## Plan (written before the runs)

Stages of at most about 30 minutes; each is read before the next starts. One model resident at a time. Builds:
`work/build/engine` of this branch; for bit-identity also origin/main `42479e27`.

### Stage 1: correctness (deterministic, no timing)

- Mini models (done before this file: see Results 1).
- Real Ornith, Bolt, Qwen4, each with `TONA_DETERMINISTIC=1`, `=0` and `=1`: `tona-check -n 4 --ctx 4096` (oracle),
  `--widths 7` with 1 and 2 slots, `TONA_PREFILL_CHUNK=64 --prefill 7`.
- Qwen4 `=0` against origin/main: the same logs, byte for byte (the ring must not change a bit).
- Expectation: 0 width and prefill-cut mismatches in all arms; Qwen4 `=0` identical to main; oracle deviation with
  FP16 at most 10x that of f32 (12-02: Ornith 8.17e-4, Bolt 5.86e-5).

### Stage 2: quality (Rule 3), `TONA_METAL_KV_FP16=0` (A) against `=1` (B)

- `tona-width-nll --prefill --seq --tail-out -n 10000 --ctx 10496` on `work/quality/code.txt` and `shell.txt`, and the
  2,048-token decode tail `-p 8192 -n 2048 --same-width -w 8 --ctx 10496 --seq`; scored with `scripts/nll-compare.py`
  (block bootstrap, 64 blocks, 4,000 draws, seed 1). Qwen4 first (new), then Ornith and Bolt (repeat on current code).
- Threshold: upper end of the 95% CI below 0.005 nats passes; mean at or above 0.005 fails; else undecided.
- Expectation: Ornith and Bolt as on 12-02 (10K prefill within +-0.0011, 2,048-token tail within +-0.005). Qwen4: K
  and V rounding only (raw keys and pool stay f32), so as Ornith or closer: 10K prefill within +-0.002.

### Stage 3: QSA block selection at 64K (Qwen4)

- Debug build (not committed) that writes the selected blocks of every decode token and QSA layer; `tona-width-nll -p
  65536 -n 64 -w 1 --seq` on `work/quality/mma-dm.txt`, A `=0`, B `=1`. Count (token, layer) pairs whose block set
  differs and the blocks that differ.
- Expectation: `=0` equals main (stage 1). FP16 changes K and V only; the indexer reads raw keys and pool in f32, so a
  set changes only through the hidden state of later layers: at least 99% of the selected blocks the same.

### Stage 4: speed, `tona-bench -b 1` (main comparison)

- Same build, `=0` and `=1`, arm order alternating per point, 1 warmup round each (printed, not counted). P = 2K
  (`-d 128 -r 3`), 16K (`-d 32 -r 3`), 64K (`-d 32 -r 2`); `--ctx` P + 1024. Ornith, Bolt, Qwen4.
- `hw_report.py` and `quiet_check.py` before and after every model.
- Expectation (12-02, GPU microbench): decode at 2K +-1% (attention is a small share), 16K +0.5 to +3%, 64K +1 to +5%
  for Ornith and Qwen4, +0.5 to +3% for Bolt; prefill within +-1.5%. Any decode loss above 1% is a finding.

### Stage 5: server with the default drafters (`scripts/ab.py`)

- Same build, `--a-env TONA_METAL_KV_FP16=0 --b-env TONA_METAL_KV_FP16=1`, targets 16000:256 and 62000:256, `--ctx
  65536`, port 18731; Qwen4 with its MTP head, Ornith with the embedded head, Bolt with LiLiCorr. Decode tok/s and
  tokens per pass.
- Expectation: tok/s as stage 4 within the spread of the acceptance; tokens per pass within +-5% (FP16 rounding can
  change the greedy branch).

Active tooling: `TONA_DETERMINISTIC=1` in stages 1 to 3 only; `TONA_METAL_KV_FP16` per arm; `TONA_QSA_CELLS_DUMP` in
the stage 3 debug build only; no profiler; `HOME` under `work/tmp/`.

## Results

### 1. Mini models (before this file)

- `TONA_METAL_KV_FP16=0` against origin/main `42479e27`, mini Coder (`qwen4exp`, with MTP head), Ornith and Bolt:
  oracle, widths (1 and 2 slots), prefill cuts and the MTP dump byte-identical.
- `=1`: 0 width and prefill-cut mismatches; oracle mini Coder 4.12e-4 (f32 5.54e-5), Ornith 3.86e-3 (3.85e-3), Bolt
  2.08e-5 (6.40e-7); MTP head against the f32 golden 256 of 256 top-1 equal, top-5 deviation median 2.44e-5.
- Prompt cache on the SSD, server end to end (mini models): a file written with the other KV format, or by main, is
  not read (0 matching at start), and the answer equals a fresh computation; with the same format it is read (14,866
  tokens from the cache) and the answer equals a fresh computation.
- Raw key ring, server end to end (mini Coder, `TONA_DETERMINISTIC=1`, both formats): eight requests in a row
  (continuation from 5,241 and 11,164 cached tokens, an old message rewritten, a prompt sharing only its system part,
  two conversations alternating) and two conversations at once (`TONA_SEQS=2`): every answer equals that of a fresh
  server.

### 2. Real models, correctness (stage 1)

`TONA_DETERMINISTIC=1 tona-check` with a 25-token code prompt, 32 decoded tokens, `--ctx 4096`; widths `--widths 7`
with 1 and 2 slots; `TONA_PREFILL_CHUNK=64 --prefill 7`. Qwen4 MTP: `--mtp` head Q8_0, 64 tokens, `--dump` with
`=0`, `--golden` with `=1`.

| Model | KV | Oracle top-1 | Worst relative deviation | Widths, 1 / 2 slots | Prefill cuts, top-1 |
|---|---|---:|---:|---|---:|
| Ornith | f32 | 57/57 | 1.73e-4 | 0 / 0 not bit-identical | 19/19 |
| Ornith | FP16 | 57/57 | 1.22e-1 | 0 / 0 | 19/19 |
| Bolt | f32 | 58/58 | 2.49e-7 | 0 / 0 | 20/20 |
| Bolt | FP16 | 58/58 | 1.21e-4 | 0 / 0 | 20/20 |
| Qwen4 | f32 | 57/57 | 3.05e-2 | 0 / 0 | 18/19 |
| Qwen4 | FP16 | 57/57 | 3.16e-2 | 0 / 0 | 19/19 |

- Qwen4 `=0` against origin/main `42479e27`: all four logs and the MTP dump byte-identical. The ring changes no bit.
- Qwen4 FP16 MTP head against the f32 golden: 247 of 256 calls top-1 equal, golden top-5 deviation median 4.56e-3,
  p90 3.82e-2; 8 of the 9 flips are in the third or fourth chained step.
- Finding (outside the plan): Ornith FP16 oracle 1.22e-1 against the planned bound of 10x f32 (worst at step 44,
  top-1 equal at every step). Checked with a debug build (not committed) that copies the router logits of every layer
  and decode position: the chosen 8 experts and the margin between the 8th and the 9th logit, f32 against FP16, 57
  positions x 40 layers.
  - 39 (position, layer) pairs choose another expert, at positions 29 to 55. Every position with a deviation above
    about 1e-2 has flips; positions without flips fall back to about 1e-3 within a few steps.
  - The first flips (positions 29 and 33) have f32 margins of 1.4e-4 to 3.3e-4, among the smallest 1% of all 2,280
    margins (median 0.048).
  - Position 44: 5 layers flip (after 5 at position 43). The first, layer 20, has a margin of 0.0028; the later ones
    (layers 22 to 39, margins up to 0.057) follow the hidden state the earlier flips changed.
  - So the oracle deviation comes from near-tie router flips that cluster, not from the attention values themselves;
    stage 2 shows no quality loss for Ornith.
- Qwen4's oracle deviation of 3e-2 and the 18 of 19 prefill top-1 are the same on main: not from this change.

### 3. Quality, Rule 3 (stage 2)

A `=0`, B `=1`, `TONA_DETERMINISTIC=1`. 10K prefill scored from position 30, block bootstrap (64-token blocks, 4,000
draws, seed 1); decode tails with `scripts/nll-compare.py`. Mean of -log p B minus A in nats.

| Model | Text | 10K prefill [95% CI] | 2,048 decode at 8K to 10K [95% CI] | KL | Top-1 | 256 tail at 10K [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| Qwen4 | code | -0.0002 [-0.0022, +0.0018] | -0.0008 [-0.0038, +0.0022] | 0.00339 | 98.49% | -0.0013 [-0.0123, +0.0061] |
| Qwen4 | shell | +0.0006 [-0.0017, +0.0030] | -0.0041 [-0.0090, +0.0004] | 0.00468 | 98.24% | -0.0158 [-0.0212, -0.0110] |
| Ornith | code | -0.0003 [-0.0019, +0.0013] | -0.0004 [-0.0039, +0.0033] | 0.00311 | 97.41% | -0.0058 [-0.0086, -0.0030] |
| Ornith | shell | -0.0015 [-0.0035, +0.0006] | -0.0005 [-0.0036, +0.0025] | 0.00306 | 98.29% | +0.0070 [+0.0050, +0.0094] |
| Bolt | code | -0.0000 [-0.0007, +0.0006] | +0.0009 [-0.0006, +0.0026] | 0.00034 | 99.32% | +0.0003 [-0.0012, +0.0023] |
| Bolt | shell | +0.0003 [-0.0008, +0.0013] | -0.0008 [-0.0023, +0.0008] | 0.00052 | 99.02% | -0.0064 [-0.0193, +0.0058] |

Read against the plan: all six 10K prefills and all six 2,048-token decodes pass (upper end below 0.005). The
256-token tail of Ornith shell is +0.0070, as on 2026-12-02 (+0.0072); 256 tokens are too short on these MoE models
(2026-12-02, section 2a), and the 2,048-token decode decides.

### 4. Qwen4 64K prefill: command-buffer cuts, retry, where the time goes

In [2026-12-22-mac-qwen4-64k-prefill-stall.md](2026-12-22-mac-qwen4-64k-prefill-stall.md).

## Plan, second part (written before the runs, 2026-12-22 14:50)

Every long run prints one line per chunk with the GPU seconds of the experts (`TONA_METAL_CB_LOG`) as the control
value: it does not depend on the context, so a slow phase of the machine shows at once (expected 1.43 to 1.47 s per
2048-token chunk, from the stall file, Results 3). `tools/quiet_check.py` before and after every timed run; `tools/hw_report.py` once.

### Stage 6: correctness of the prefill changes (cuts `060d7d2e`, abort, sizer), Qwen4

1. Bit-identity against main at 16K: `tona-server`, `TONA_DETERMINISTIC=1`, `TONA_METAL_KV_FP16=0` in both builds (main
   has no FP16 cache for Qwen4), one 16,000-token code prompt, 128 tokens at temperature 0. Expected: identical text
   and token ids. About 2 × 3 min.
2. Abort: a 43K prompt, the client disconnects at about 40K (chunk 20), then a 1-token request at once. Measured:
   seconds from the disconnect until the second request's first token. Main: a lone request runs its prompt in one
   `prefill()` call and no cancel reaches it, so expected the rest of the prompt (several chunks, tens of seconds or
   more). This branch: at most one layer of the current chunk (expected below 1 s). Then a request on the same slot:
   same tokens as on a fresh server (bit-identical). Plus the second-slot case (`TONA_SEQS=2`: a cancel while the
   other slot decodes; its tokens equal a run without the cancel). About 15 min.
3. Sizer log: one line per attention slice (tokens, position, GPU ms) in a 64K prefill; expected: the longest
   attention buffer below 0.5 s in the fast state, otherwise the cost model is wrong and gets fixed before the proof.
4. 64K proof, chunk 2048, two arms with the same prompt: display idle, and display animated (a small local page with an
   animation in a window of its own, opened without focus, closed at the end; skipped if someone works at the Mac,
   then noted as "display in use"). Per arm: cancels, chunk retries, longest buffer per kind, seconds until the first
   token, the expert control values. Expected: no request fails; cancels, if any, are retried at the chunk. About
   2 × 6 min in the fast state.

### Stage 7: gathered QSA prefill attention (`attend_g`, `TONA_METAL_QSA_GATHER=1`)

1. Kernel test `test_qsa_gather` against `attend_t` on random selections (first positions, the change to top-k at
   2,041, block borders, top_k 64, a partial tile, 64K; f32 and FP16) and two slices against one. Expected: max
   |new - old| below 1e-4 (two summation orders), slices bit-identical.
2. `test_qsa_gather --bench`, 256 tokens at 4K, 16K and 64K. Expected from the stall file: attend_g 3 to 5 times faster at
   64K (2.5 to 3 times less work, the 8 query heads share K and V, no bitmap scan per head); at 4K, where every cell is
   selected, attend_t shares K and V over 8 tokens and may be faster: then the switch goes by the number of selected
   cells.
3. Stage 1 and 2 checks as for the FP16 cache (tona-check oracle, widths, prefill cuts; Rule 3 at 10K), then the
   2,048-token tail at 64K in three arms: attend_t f32, attend_g f32, attend_g FP16. Bound: upper end of the interval
   below 0.01 nats against attend_t f32.
4. Speed: `tona-bench -b 1` at 4K, 16K and 64K, 2 rounds or more, old and new kernel. Expected 64K about 170 s
   (the stall file: about 300 s with attend_t); not slower at 4K.

Next largest part after the attention: the layer starts, 2.58 s per chunk against an estimated 1.0 to 1.2 s ceiling
(the stall file).

## Test conditions

Results 1 to 3 are deterministic (`TONA_DETERMINISTIC=1`): tokens, logit deviations and NLL do not depend on the load
of the machine. `hw_report.py` and `quiet_check.py` were not recorded during those runs; the output below is from the
same Mac when this file was committed. Stages 3 to 5 have no results in this file, so no speed claim rests on it; the
prefill timings of the branch are in the stall file.

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: no toolkit found
- TONA_* variables: none set
- Load average (1, 5, 15 min): 1.8, 5.73, 8.06
- CPU use by other programs over 0.5 s: 6.6% of all threads
- Quiet check: warning, other programs use 8.5% of all CPU threads
