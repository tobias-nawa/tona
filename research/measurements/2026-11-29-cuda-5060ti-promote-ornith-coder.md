# PCIe promotion of expert misses on Ornith and Coder, RTX 5060 Ti 16 GB (#40)

Date 2026-11-29. Same VM as [2026-11-29-cuda-5060ti-bolt-dflash.md](2026-11-29-cuda-5060ti-bolt-dflash.md) (EPYC 7742,
`OMP_NUM_THREADS=24`, GPU 0, shared cloud host; `quiet_check` before and after every round). Follow-up of that file: the
same change (`MissPromoter`, `TONA_CUDA_CPU_KEEP`) for the offload engines of Ornith (`offload.cu`) and Coder (`q4_seq.cu`),
then an adaptive CPU share.

## Plan

**Step 1, Coder `Cut invariance ... state DIFFERS`.** Rerun with `TONA_CUDA_PREFILL_MIN=1` (the earlier runs already had it)
and `TONA_CUDA_LT_CANON=1` (default) against `=2`, two seeds. Expectation: DIFFERS at level 1, byte-equal at level 2: the cause
documented in [2026-11-29-cuda-spark-unified.md](2026-11-29-cuda-spark-unified.md) section 3 (cuBLASLt picks another algorithm per
M for the experts' GEMMs; level 2 pins it and costs Coder about 21 % prefill speed).

**Step 2, port.** Builds A = `4661ca83` (as merged; Bolt promotion only) and B = this tree. For Ornith and Coder:
- bit-identity: `TONA_DETERMINISTIC=1` server SHA of plain and speculative (Ornith: embedded MTP; Coder: external `mtp-q8_0`)
  on code, prose and 16K for A and B; `tona-bolt-bench --repeat 3` generated-ids and first-logits hash with
  `TONA_CUDA_CPU_KEEP=-1` against `0`; `--check-widths 2,3,4,8`; `tona-check --widths 42 --ref 4` on all three models (Bolt
  again, its code moved into the shared header).
- speed: 3 rounds, arms interleaved (A B / B A / A B): `tona-server --ctx 18000` plain (`TONA_SPEC_OFF=1`) and speculative,
  code / prose / 16K, 1 cold + 5 warm, `TONA_DETERMINISTIC=0`; `tona-bolt-bench` decode B=1 (`--repeat 6`) and pass time
  at widths 1, 2, 4, 8 (prompt 2048).
- Expectation. Coder: width-1 pass 34 ms with the CPU computing ~1 to 2 misses per layer (0.3 to 0.7 ms each on this EPYC),
  so promotion should shorten the pass as on Bolt: plain 20 to 30 % faster, MTP code more (wider passes). Source: Bolt result,
  same CPU, 1.4 misses per layer saved 14 ms of 34. Ornith: the pass is 8 ms and its misses are few and cheap on the CPU (an
  expert is 3 x 0.6 MB, a copy ~0.15 ms): a PCIe round trip per layer may be a loss or neutral at width 1 and a gain at widths 4
  and 8. If a model gets slower at any speculative width, the default for that model stays the CPU path (`-1`) and the file
  says why. Tolerance +-10 %.
- Pass-cost tables of Ornith (`cuda_pass_costs_qwen35`) and Coder (`cuda_pass_costs_qwen4exp`) are recalibrated from the
  measured widths when promotion is on.

**Step 3, adaptive share** is planned after step 2 results, in this file.

**Active tooling.** No profiler or trace; `TONA_BACKEND=cuda`, `OMP_NUM_THREADS=24`, `CUDA_VISIBLE_DEVICES=0`; `TONA_DIAG` off.

## Results

Quiet checks before and after each series are in the raw files (`work/results/vast/2026-11-29-w51/`, not in git). Spreads are
min to max of 15 warm requests (3 rounds x 5) per cell. Server runs `TONA_DETERMINISTIC=0`; A = `TONA_CUDA_CPU_KEEP=-1` (CPU
computes all misses), B = `0` (all misses promoted), same binary, arms interleaved, order reversed in round 2.

### Step 1: Coder cut invariance

Documented trade-off confirmed: DIFFERS at `TONA_CUDA_LT_CANON=1` (cuBLASLt picks another algorithm per M), byte-equal at `2`,
which costs Coder about 21 % prefill. Default stays 1.

### Step 2: server decode tok/s, median (min to max)

| Model | Mode | Load | A (CPU) | B (promote all) | Change |
|---|---|---|---|---|---|
| Coder | plain | code | 29.9 (29.7-30.0) | 41.0 (41.0-41.0) | +37 % |
| Coder | plain | prose | 20.1 (19.6-20.2) | 31.9 (31.9-31.9) | +59 % |
| Coder | plain | 16K | 18.9 (18.8-19.0) | 27.3 (27.3-27.3) | +44 % |
| Coder | MTP | code | 49.8 (49.6-49.9) | 69.5 (69.4-69.5) | +40 % |
| Coder | MTP | prose | 25.2 (25.2-25.5) | 39.6 (39.5-39.6) | +57 % |
| Coder | MTP | 16K | 25.1 (24.8-25.4) | 35.5 (35.4-35.5) | +41 % |
| Ornith | plain | code | 119.5 (118.4-120.9) | 125.0 (125.0-125.1) | +4.7 % |
| Ornith | plain | prose | 116.7 (116.0-117.0) | 119.0 (119.0-119.1) | +2.0 % |
| Ornith | plain | 16K | 106.6 (105.9-108.1) | 110.7 (110.6-110.8) | +3.9 % |
| Ornith | MTP | code | 170.7 (169.2-171.6) | 166.5 (165.6-168.2) | -2.4 % |
| Ornith | MTP | prose | 155.7 (152.7-156.2) | 148.3 (146.2-149.5) | -4.7 % |
| Ornith | MTP | 16K | 138.1 (136.1-140.0) | 138.6 (138.0-139.2) | +0.4 % |

Warm bench (prompt 2048, expert cache warm), pass ms at widths 1/2/4/8, `tona-bolt-bench`:

| Model | Setting | w1 | w2 | w4 | w8 |
|---|---|---|---|---|---|
| Ornith | -1 | 9.5 | 11.2 | 17.3 | 25.6 |
| Ornith | 0 | 11.8 | 12.7 | 20.4 | 28.7 |
| Ornith | 1 | 10.2 | 12.0 | 19.2 | 27.5 |
| Ornith | 2 | 10.0 | 11.8 | 19.7 | 28.1 |
| Ornith | auto | 9.5 | 11.3 | 17.3 | 25.6 |
| Coder | -1 | 29.5 | 32.4 | 57.2 | 67.1 |
| Coder | 0 | 28.6 | 34.2 | 60.0 | 73.6 |
| Coder | auto | 28.6 | 34.1 | 60.0 | 73.6 |
| Bolt | 0 | 19.4 | 22.5 | 30.6 | 40.9 |
| Bolt | auto | 19.3 | 22.6 | 30.8 | 41.0 |

Spreads 0.2 ms or less. The server gain of Coder comes from the cold cache of short prompts (promotion warms the LRU
quickly); with a warm cache Coder is flat at width 1 and 3 to 10 % slower at widths 4 to 8. Ornith: the CPU computes an expert
in 0.022 ms (+ 0.047 ms per layer), a copy costs 0.147 ms, so every promoted miss adds latency; keep 1 and 2 are also slower
than -1.

Bit identity: `tona-check --widths 42` shows 0 rows not bit-identical for Ornith, Coder and Bolt; deterministic server SHA
equal A/B for plain and MTP on code, prose and 16K for Coder, and on code and prose for Ornith.

### Step 3: adaptive split (default when the experts are pinned)

Startup measures the cost of one expert on each side (16 copies; CPU for 1 and 4 experts, best of 3) and takes the cheaper
split per layer (`share_model.h`, unit test `test_share_model`). Calibrated here: Ornith cpu 0.047 + 0.022 ms per expert,
copy 0.147: keep all on the CPU; Coder cpu 0.04 + 0.369, copy 0.156: promote all; Bolt cpu 0.04 + 0.455, copy 0.078: promote
all. The pass times of the `auto` rows above equal the best fixed setting for each model.

### C5: can asynchronous fills replace promotion for Ornith (server, code, 10 warm plain / 5 spec per round, 2 rounds)

| Arm | plain | MTP |
|---|---|---|
| CPU, FILL_K 2 (default) | 119.5 (118.7-120.7) | 170.4 / 170.1 |
| CPU, FILL_K 8 | 119.3 (118.3-120.8) | 168.2 / 168.1 |
| promote all | 124.9 (124.1-125.0) | 166.6 / 166.1 |

FILL_K 8 does not recover the cold-cache gain. Promote all gains 4.5 % plain and loses about 2.5 % with MTP, so Ornith keeps
the CPU path by the startup measurement. Drop record for promote-all as Ornith default: cause measured (copy latency 0.147 ms
against 0.022 ms CPU per expert), attacked with keep 1, keep 2, auto and FILL_K 8, none beats the CPU path where the model
wins on the warm cache and with MTP; on a machine where the startup measurement favours the copy, auto promotes.

### #87: tokens under TONA_DETERMINISTIC=1 depend on expert residency (Ornith)

Cause: prefill ran resident experts through the grouped tensor-core kernel and streamed ones through cuBLASLt. Fix
(`067c44df`): in deterministic mode streamed experts use the same kernel (staged batches). Server SHA at 16K, det=1:
`3100953ec28574ca` in all four arms (plain, MTP, keep -1, keep 0); before, four different hashes.

Prefill cost of the change (`tona-bolt-bench`, 3 rounds x 2 interleaved, tok/s median): 2K 2321 -> 2266 (-2.3 %), 16K 2176 ->
2110 (-3.0 %). Normal mode is exempt: it already rounds depending on batch composition (width, chunk), so rounding that
depends on residency is of the same kind, and the 2 to 3 % would be paid by every user. Deterministic mode is the mode that
promises bit-equal tokens.

Open: the first-logits hash of `tona-bolt-bench --repeat 3` still changes after a residency change (keep 0, fills off:
repeat 1 equals keep -1; repeats 2 and 3 differ), and is stable with `TONA_CUDA_MOE_TC=0` and with keep -1. The resident
call always runs the tensor-core kernel (checked per layer). Next probe: force all experts through the staged route.

### W60 switches on this card (Bolt, merged `origin/feat/cuda` at `c45ec2f6`)

`TONA_CUDA_ROUTER_FUSED` (2), `TONA_CUDA_LAT_FORK` (1), `TONA_CUDA_SH_LATE` (1): bench pass ms at widths 1/2/4/8, mean of 3
rounds (alternating order): all on 19.31 / 22.57 / 30.60 / 40.75; ROUTER_FUSED=0 19.38 / 22.54 / 30.65 / 41.14; LAT_FORK=0
19.31 / 22.56 / 30.70 / 40.78; SH_LATE=0 19.31 / 22.58 / 30.61 / 40.90; all off 19.38 / 22.64 / 30.76 / 40.90. Differences
are 0.15 ms or less except one noisy width-8 round (spread 0.8 ms). `tona-check --widths 42`: 0 rows not bit-identical in
all five arms. Server decode with `--dflash` (code, 3 rounds, 15 warm requests): on 128.8 (128.7-129.4), all off 128.9
(128.5-129.2) tok/s. Result: neutral here, defaults stay. A first server pass without `--dflash` gave 59.4 against 59.3 plain.

### #87, narrowing (not fixed)

With `TONA_CUDA_FILL_K=0`, `TONA_CUDA_CPU_KEEP=0`, `TONA_DETERMINISTIC=1`, first-logits hash over 3 repeats: mixed route
changes every repeat, all experts staged (debug switch) is stable, `TONA_CUDA_MOE_TC=0` is stable. Slot bytes equal host
bytes (0 mismatching arrays in 78 layer checks). Running a layer twice, mixed then all staged (debug code, not committed):
the int64 accumulators differ only in row 0 (token 0), in about half of the layers, also where all eight of its experts are
resident; two all-staged runs are equal. The differing values sit near 2^62 to 2^63, so token 0 carries expert outputs above
the fixed-point range of 2^26 (`det_to_fix`, scale 2^36, clamp 2^62): the clamped terms and the f16 activations of this
token are in a regime where the two routes round differently. Open: why the same kernel gives different values for token 0
only (suspects: f16 overflow to inf/NaN in the grouped activation buffer reused across calls, `min/max` clamp of NaN). Next
probe: print the largest |act| and the NaN count of the f16 buffer per call for token 0.
