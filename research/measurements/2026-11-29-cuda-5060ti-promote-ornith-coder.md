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

### W60 switches on this card (Bolt, merged `origin/feat/cuda` at `c45ec2f6`)

`TONA_CUDA_ROUTER_FUSED` (2), `TONA_CUDA_LAT_FORK` (1), `TONA_CUDA_SH_LATE` (1): bench pass ms at widths 1/2/4/8, mean of 3
rounds (alternating order): all on 19.31 / 22.57 / 30.60 / 40.75; ROUTER_FUSED=0 19.38 / 22.54 / 30.65 / 41.14; LAT_FORK=0
19.31 / 22.56 / 30.70 / 40.78; SH_LATE=0 19.31 / 22.58 / 30.61 / 40.90; all off 19.38 / 22.64 / 30.76 / 40.90. Differences
are 0.15 ms or less except one noisy width-8 round (spread 0.8 ms). `tona-check --widths 42`: 0 rows not bit-identical in
all five arms. Server decode with `--dflash` (code, 3 rounds, 15 warm requests): on 128.8 (128.7-129.4), all off 128.9
(128.5-129.2) tok/s. Result: neutral here, defaults stay. A first server pass without `--dflash` gave 59.4 against 59.3 plain.


### #87: tokens depended on expert residency (Ornith), fixed

Symptom: with `TONA_DETERMINISTIC=1` the 16K server SHA and the `tona-bolt-bench --repeat` first-logits hash changed with
which experts the cache held. Resident experts ran the grouped tensor-core kernel, streamed ones cuBLASLt. Making the
streamed ones use the tensor-core kernel too (`067c44df`) made the 16K server SHA equal in four arms and cost 2.3 % prefill
at 2K and 3.0 % at 16K (2321 -> 2266, 2176 -> 2110 tok/s). Those two numbers were measured with a bug in that change and do
not describe the route.

Cause of the rest: the new route took the quant types of the experts from layer 0 for every layer, so layers whose types
differ from layer 0 decoded their experts with the wrong kernel. It showed as a difference in the last output column of
every token (layer-twice test, mixed against all-staged: 2047 of 4,192,256 entries differ, first index 2047), in about half
of the layers. Probes that misled: a debug poison of the staging buffer changed the hashes only through timing and
residency (the tail after the down array is 0 bytes); `compute-sanitizer` is not installed on the VM; slot bytes equal host
bytes (78 layer checks) and staged batches equal host bytes at kernel start (about 900 batches).

Fix `674cec83`: the types come from the layer's own `DevMoe` through `tc_weights_resident` and `tc_weights_staged`
(`moe_tc_weights.h`), test `test_cuda_moe_tc_types` (two layers with Q4_K/Q6_K and Q8_0). The test pins the construction;
it cannot fail on the old code because the old code had no builder.

Evidence with the fix (Ornith):

| Check | Result |
|---|---|
| 16K server SHA, det=1, plain and MTP, keep -1 and 0 | `1c94233c4ade8025` in all four |
| `--repeat 3` at 2K, keep -1 and 0, fills on and off | ids `83e584249555e930` (gen 32) or `421325c6d5df08e3` (gen 256), first logits `5ab8ef49f0470b76`, equal |
| `--repeat 3` at 16K, keep -1 and 0 | ids `c0b322c7f2f93ac1`, first logits `b3daf5c4154e1d29`, equal |
| `--check-widths 2,3,4,8`, keep -1 and 0 | 0 positions differ |
| 2K, gen 32 with `TONA_DETERMINISTIC=0` | same hashes as with `=1` |

The auto split picks its keep from timings at start, so two starts on one machine can run with different residency; the
equal hashes for keep -1 against 0 cover that case.

Prefill (normal mode, tok/s, median of 9 rounds, min to max, 3 interleaved rounds): streamed experts through cuBLASLt (route
only in det mode) 2K 2322 (2320-2323), 16K 2174 (2173-2176); tensor-core route in both modes 2K 2331 (2330-2332), 16K 2187
(2185-2189): +0.4 % and +0.6 %. The deterministic gate is removed: one route for both modes.

Not checked: Coder and Bolt use their own prefill engines (cuBLASLt for resident and streamed experts); their 16K server
SHAs were equal in the earlier deterministic series.

### Coder and Bolt residency check (det=1, `--repeat 3`, keep -1 and 0, 2K and 16K)

Equal ids and first-logits hashes across repeats and both keeps in all eight cells: Coder 2K `342018eabbdc922b` /
`ce45b245fd7d8fe2`, 16K `61d2ae931a9d0869` / `f55932e92ebf3ebf`; Bolt 2K `63d620029e7380d5` / `fee73feb87e36271`, 16K
`784d975aa75ce5fd` / `6213e293e44734e2`. Neither has a residency-dependent route.

### Pass-cost tables of Ornith and Coder: new values not adopted

Measured pass ms at widths 1 to 8 (`--widths 1,...,8`, prompt 2048, mean of 2 runs): Ornith (CPU) 9.50 11.22 14.38 16.30 19.63
21.40 24.70 26.17 against the table 9.04 12.13 14.35 16.57 18.20 19.84 21.48 23.11; Coder (promoted) 28.64 34.55 49.92 45.19
64.78 68.34 90.22 93.31 against 34.0 41.2 47.2 58.0 65.0 70.0 81.0 90.8.

Server decode with speculation (det=0, 1 cold + 5 warm, 2 rounds, order reversed, 10 samples per cell, tok/s median) old
table against new table (same binary otherwise): Ornith code 167.6 -> 176.2 (+5.1 %), prose 155.5 -> 146.1 (-6.0 %); Coder
code 69.5 -> 63.6 (-8.5 %), prose 39.6 -> 38.2 (-3.6 %). Mixed for Ornith and worse for Coder, so the old tables stay.

Cause of the unreliable table: the pass time of `--widths` depends on the text segment and the cache state, not only on the
width. Each width runs on the next segment of the ids file; swapping the order swaps the numbers: Coder widths 3,4 give
54.6 / 50.9 ms, widths 4,3 give 62.8 / 42.3 ms; widths 7,8 give 104.6 / 85.8, widths 8,7 give 103.5 / 72.9 (the first width
measured is slower in each pair). The odd "width 3 slower than width 4" is this effect, not a kernel path at an odd width.
Next step for a better table: one segment for all widths (same tokens, widths 1 to 8 interleaved), cache warmed first.

### Pass-cost tables, second try with a fixed bench

Bench fix (`tona-bolt-bench --widths`): every width runs the same text segment after an untimed run of it from a reset state
(the first width of the process runs it twice); the help text says so. Pass ms at widths 1 to 8, three width orders (1..8,
8..1, 4,7,2,8,1,5,3,6), the first position of each order excluded where it was slower (Ornith first width 8: 28.5 against
22.9 ms, first width 4: 16.6 against 14.8 ms; Coder shows no such effect, spread 0.07 ms or less):

| Model | w1 | w2 | w3 | w4 | w5 | w6 | w7 | w8 |
|---|---|---|---|---|---|---|---|---|
| Ornith (CPU misses) | 8.10 | 10.57 | 12.63 | 14.80 | 16.71 | 18.90 | 21.10 | 22.90 |
| Coder (promoted) | 27.00 | 38.16 | 49.40 | 59.91 | 70.29 | 81.11 | 92.98 | 103.46 |

The curves are monotone; the old "width 3 slower than width 4" was the segment order. Coder grows by about 10.5 ms per token
at a warm cache, so a wide verify pass costs 4 times its width-1 pass; Ornith about 2.1 ms per token.

Server A/B, old table (`p6`) against these values (`p9`), same code otherwise, spec, det=0, 1 cold + 5 warm, 2 rounds with
reversed order, 10 samples per cell, tok/s median (min-max):

| Model | Load | Old | New | Change |
|---|---|---|---|---|
| Ornith | code | 168.1 (166.5-170.0) | 171.9 (170.5-174.9) | +2.3 % |
| Ornith | prose | 153.6 (150.4-155.3) | 150.6 (148.4-151.2) | -2.0 % |
| Coder | code | 69.5 (69.4-69.5) | 68.6 (68.5-68.8) | -1.3 % |
| Coder | prose | 39.6 (39.5-39.6) | 39.8 (39.8-39.8) | +0.5 % |

Code and prose disagree again, by 2.3 % at most. A fixed draft count (`TONA_DRAFT_WIDTH` 1, 2, 3, 5, 7 on Ornith, plain table
`p9`) gives 171.2 to 172.8 tok/s on code and 147.9 to 150.7 on prose with `draft=0/0` in the log: the switch does not reach the
embedded MTP path of Ornith, so the best width per workload cannot be read from it. What the table does: it prices a pass,
and the generator chooses the width from that price and its acceptance estimate; with prices that are now right the choice
still moves by 2 % either way, so the table is not the lever, the acceptance estimate is.

Decision: the tables in `plan.h` and `q4_plan.h` stay as they are (no gain that holds for both workloads); the values above are
the reference for a later change of the width choice. Next: measure the best width per workload for the embedded MTP chain
(a switch on the chain length), then decide whether one table can serve both.

### Forced draft width and the width choice (Ornith, Coder; item: is the acceptance estimate the lever)

Switch: `TONA_DRAFT_WIDTH=k` was read only in the DFlash path. It now also fixes the length of the MTP chain (`chain_push`
stops at k, no early exit, width k), so Ornith and Coder obey it. Check: on Ornith code, k=3 and k=1 give 159.6 and 156.2 tok/s
(auto 171) with the same token SHA (`223a8a6908175409`); the `draft=` counter of the bench stays 0/0 for MTP (it counts
DFlash drafts only).

The estimate of the acceptance is already online per request: `spec::DraftCalib` (per stream) fits `p = sigmoid(w * logit(q_i)
+ b_i)` to the verified acceptances (`observe()` after every verify) and starts from the state the last request left.

Size block (decision: is the best fixed width per workload better than what auto picks): round 1 with all arms (Ornith k 1,
2, 3, 4, 6 and auto; Coder k 1, 2, 3, 5 and auto; code and prose; det=0; 1 cold + 5 warm, 5 samples per cell, tok/s median),
a second round (reversed order) only for arms within 3 % of auto.

| Model | Load | auto | k1 | k2 | k3 | k4 | k5 | k6 |
|---|---|---|---|---|---|---|---|---|
| Ornith | code | 166.9 | 156.4 | 171.0 | 159.7 | 146.5 | | 112.8 |
| Ornith | prose | 155.0 | 141.1 | 141.6 | 129.4 | 116.2 | | 94.5 |
| Coder | code | 69.4 | 53.0 | 59.0 | 63.3 | | 66.3 | |
| Coder | prose | 39.6 | 37.1 | 38.1 | 37.2 | | 33.6 | |

Second round on the only arm within 3 % (Ornith code, 5 samples each, k2 of one reversed round discarded: a 38 tok/s server
right after the earlier sweep was killed): k2 170.5 (169.5-171.5), auto 167.8 (166.7-170.2), auto with the new tables of the
section above 171.6 (170.8-174.2).

Reading: the best fixed width is workload dependent on Ornith (code k=2, prose the wide auto choice, which beats every fixed k
by 9 % or more) and auto is at or above every fixed width except Ornith code, where k=2 is 2.5 % ahead. The new tables
make auto reach that k=2 level on code (171.6) and cost 2 % on prose (150.6 against 153.6), which is why one table moves the
trade-off but cannot give both. The online calibrator already follows the workload (prose goes wide, code narrow); the
remaining 2.5 % on code is the price of the choice at the margin, not a missing online estimate. Coder: auto is best on both
loads (next best fixed arms 4.5 % and 3.8 % lower).

Next, only if it is wanted: a per-request correction of the pass price (observed time per pass against the table) in the
width choice, A/B against today; the measured table values above are the reference for it.

### Per-request pass price in the width choice: dropped, code removed

Idea: price a verify pass of width w as table[w] times the ratio of measured to table pass time of this request, so the width
choice follows the real cost instead of one table (target: Ornith code +2.5 % without the prose loss). Built from `ae0c4e51`
(v1) and `15f1696b` (v2, v3); A/B on the same binary, price on against table, det=0, 1 cold + 5 warm, 2 rounds with reversed
order, 10 samples per cell, tok/s median:

| Variant | Ornith code | Ornith prose | Coder code | Coder prose |
|---|---|---|---|---|
| table (reference) | 167.5 | 153.5 | 69.5 | 39.6 |
| v1: EMA 0.25 per width, first observation taken as is | 170.5 (+1.8 %) | 149.7 (-2.5 %) | 63.5 (-8.6 %) | 39.4 (-0.5 %) |
| v2: ratio clamped 0.6..1.6, own ratio after 3 passes, running mean over 5, EMA 0.2 | 168.6 (+0.4 %) | 154.6 (-0.5 %) | 70.2 (+1.0 %) | 38.6 (-2.5 %) |
| v3: one scale for all widths, first pass of each width discarded | 168.2 (+0.1 %) | 155.8 (+0.3 %) | 69.5 (0 %) | 39.3 (-0.8 %) |

(The reference rows differ a little between series: 167.5 to 168.1, 153.5 to 155.4; the table row shown is that of the v1 series.)

Cause measured for v1 (`TONA_DRAFT_LOG`, Coder code): with the table the chain runs k=5 (114 passes, 73.5 ms, 4.38 accepted) and
k=7 (53 passes, 85.5 ms, 6.25 accepted); with v1 it runs k=3 (183 passes, 50.9 ms, 2.84 accepted) and k=1 (41 passes). The first
pass of a width after a cold cache is slow (127 ms at k=5), v1 took it as the width's ratio, the chain then avoided the width
and never corrected it. v2 and v3 remove that and also remove the effect: a request of 200 tokens has too few passes per width
to learn a price, and one scale changes nothing where the shape of the table decides. The only change that moved Ornith code in
the earlier series was the shape of the table (+2.3 % code, -2.0 % prose), a trade-off between workloads.

Decision: the pass price stays the table; the code of the three variants is removed from `engine/server` (the shared code of the
reference stays unchanged); it is rebuilt from `ae0c4e51` (v1) and `15f1696b` (v2, v3, switch `TONA_PASS_PRICE`). Fresh search for the width choice:
nothing in the repository or the notes of this branch estimates the pass price online; the open lever is the shape of the table
per workload class, which needs a workload signal (acceptance level) as input, not a per-request time.

### TONA_CUDA_SPLIT_HITS (hit experts before the promoted copies, from the 4090 series) on the 16 GB card

Build: merge of `origin/feat/cuda` at `967dfea5` (the switch is read by Ornith, Coder and Bolt engines). Server decode code
workload, det=0, 1 cold + 5 warm requests, 3 interleaved rounds (arms in order on, off / off, on / on, off), 15 samples per
cell, tok/s median (min-max), on against off:

| Model | Mode | off | on | Change |
|---|---|---|---|---|
| Coder | MTP | 69.5 (69.4-69.6) | 78.7 (78.6-78.8) | +13.2 % |
| Coder | plain | 41.0 (41.0-41.0) | 42.8 (42.7-42.8) | +4.4 % |
| Ornith | MTP | 167.3 (166.1-169.8) | 170.8 (169.1-173.1) | +2.1 % |
| Ornith | plain | 123.2 (122.8-123.8) | 123.8 (123.4-124.5) | +0.5 % |

Token SHA with `TONA_DETERMINISTIC=1` (MTP, code): Coder `0b6b8c2f4130b742` and Ornith `223a8a6908175409`, equal with the
switch on and off. The gain is larger here than the +5.3 % Coder MTP of the 4090: the promoted copies are longer on this card,
so more work hides behind them. Default stays on.

### Levers of the 4090 Coder profile on the 5060 Ti (36 SMs, no nsys on the VM)

`nsys` is not installed on the VM (and counters are locked), so no timeline: the test is the pass time of a change.

**More blocks for the small dense f16 matvecs** (`k_matvec_f16_v8_rows`, 80 blocks with 4 rows per block; 160 and 320 blocks with 2 and 1
rows, bit-identical by construction, check-widths 0 positions differ): bench pass ms at widths 2/4/6/8 over 2 rounds, 4 / 2 / 1 rows:
Coder 35.51 54.25 71.55 89.89 / 35.47 54.14 71.29 89.92 / 35.45 54.14 72.57 93.12, Ornith 10.60 14.75 18.86 23.04 / 10.60 14.73 18.86 22.98
/ 10.61 14.74 18.90 23.07. No gain: 80 blocks are 2.2 per SM here (the 4090 has 128 SMs, 0.6 per SM); code not kept.

**DeltaNet state update over several blocks per V head** (`430be8cc`): rows of the state are independent; the update runs on SPLIT blocks
per head (the smallest of 1, 2, 4 that gives two blocks per SM: Ornith 32 heads -> 4, Coder 48 heads -> 2 on this card) and a second small
kernel normalizes and gates with the arithmetic of `dn_norm_gate_128`. `TONA_DN_SPLIT=1` gives the one-block kernel. Bit identity:
check-widths (2,3,4,8) 0 positions differ for splits 1, 4, 8; `--repeat 2` hashes equal splits 1/4/8 (Ornith `83e584249555e930` /
`5ab8ef49f0470b76`, Coder `342018eabbdc922b` / `ce45b245fd7d8fe2`); det=1 server SHA equal with and without the split (Ornith
`223a8a6908175409`, Coder `0b6b8c2f4130b742`). Bench pass ms, 2 rounds reversed, split 1 / 2 / 4 / 8: Ornith w2 10.61 / 10.48 / 10.46 /
10.47, w4 14.75 / 14.50 / 14.48 / 14.48, w8 23.02 / 22.68 / 22.63 / 22.77, w1 8.11 unchanged; Coder w8 91.68 / 91.28 / 91.30 / 91.36, w1 unchanged.
Server decode, code, det=0, 3 rounds interleaved, 15 samples per cell, tok/s median (min-max), split off (`TONA_DN_SPLIT=1`) against auto:

| Model | Mode | off | auto | Change |
|---|---|---|---|---|
| Ornith | MTP | 170.2 (168.8-172.9) | 174.6 (171.4-175.5) | +2.6 % |
| Ornith | plain | 123.8 (123.1-124.7) | 123.8 (123.2-124.5) | 0 % |
| Coder | MTP | 78.6 (78.6-78.8) | 79.1 (79.0-79.2) | +0.6 % |
| Coder | plain | 42.8 (42.8-42.8) | 42.7 (42.7-42.8) | -0.2 % |

The gain is smaller than the 1.5 ms per pass estimated for the 4090 because the old kernel already ran 1 to 1.3 blocks per SM here; width 1
passes do not gain. The default stays on (bit-identical, no cell loses more than its spread).

### Ornith MTP pass on the 5060 Ti: where the kernel time goes (widths 4 and 8)

Method (no nsys, no CUPTI on the VM): an LD_PRELOAD shim puts a CUDA event pair around every `__cudaLaunchKernel` while a mark file
exists; `tona-cuda-bench` creates the mark file during the timed run (`TONA_BENCH_MARK=FILE`), graphs are off (`TONA_CUDA_GRAPH=0`, the
launches must be visible), prompt 2048, `--widths 4` and `--widths 8`, gen 120 (30 and 15 passes). The shim is a one-time tool and not in the
repository. The events add about 1.5 us per launch and the pass is launch bound without graphs (18.7 and 28.3 ms against 14.8 and 22.6 ms
with graphs), so kernel times are the in-stream durations, not the pass wall time. 783 launches per pass at both widths. Kernel ms per
pass 13.27 (width 4) and 19.90 (width 8):

| Kernel (per pass) | w4 ms | w4 us/launch | w8 ms | w8 us/launch | Reading |
|---|---|---|---|---|---|
| `k_matvec_q8_exp_pair<12>` (gate+up of the Q4_K experts, 40 layers) | 2.76 | 69 | 4.63 | 116 | DRAM bound: ~25 / 45 distinct experts x 1.18 MB = 30 / 53 MB at 448 GB/s is 66 / 118 us |
| `k_q6k_exp_smem` (down of the Q6_K experts, 20 layers) | 1.52 | 76 | 2.87 | 144 | 21 / 38 MB would be 48 / 85 us: about 63 % of the bandwidth |
| `k_q6k_dense_smem` (dense projections and head, 41) | 1.73 | 42 | 2.15 | 52 | one launch is the output head |
| `k_q4k_dense_coal` (70) and `_pair` (90) | 1.30 + 1.29 | 19 / 14 | 1.97 + 1.89 | 28 / 21 | dense weights of the attention and DeltaNet layers |
| `k_gqa_split_256_multi` (10 attention layers, context 2048) | 0.94 | 94 | 1.67 | 167 | grows with width: per-token work, 256 and 512 blocks |
| `k_q4k_exp_l8_coal` (20 layers) | 0.70 | 35 | 1.13 | 56 | the other expert kernel type |
| DeltaNet (split 4), f32 matvec, combine, rmsnorm x 2, router, conv | 0.39 .. 0.17 each | 5 to 12 | | | launch bound (grid 4 to 128 blocks): sum 2.4 ms at w4 |

Ranking of levers that fit 36 SMs (gain per pass of 14.8 ms at width 4):
1. The experts are 37 % (w4) to 43 % (w8) of the kernel time and the gate+up kernel is at the DRAM limit: fewer bytes per pass is the only way
   (no kernel work). A routing-aware choice of the drafted tokens (same experts for several tokens) or caching the two most used experts' lines
   does not apply here; the lever is the Q6_K down kernel at 63 % of the bandwidth: up to 0.5 ms (3.5 %).
2. Launch-bound small kernels (rmsnorm_q8 x2, combine, router, f32 matvec, DeltaNet, conv: 2.4 ms in 400 launches of 5 to 12 us): fusing
   rmsnorm into the following matvec and combine into the next rmsnorm saves about 0.6 ms (4 %) with graphs; bit-identical only if the
   reductions keep their order.
3. Attention at 94 us per launch for context 2048 (0.94 ms, 6 %): the work per block at 256 blocks is small, so latency; the cost grows with
   the context in the server, an A/B at 16K would show whether more blocks or a better split matter there.
4. The dense Q4_K matvecs (2.6 ms, 20 %): 14 to 19 us per launch with 256 to 512 blocks, no sign of a block-count problem (checked for the f16
   kernel above); not ranked.
Not built here; this section is the profile the task asked for.

### Q6_K expert down kernel with 2 or 4 rows per warp (dropped)

Question from the profile: `k_q6k_exp_smem` runs at about 63 % of the DRAM bandwidth; does R rows per warp (R row reads in flight, each row
with its own staging buffer, lane map, fmaf chain and butterfly) close the gap? Built on top of `ac69d2ca`, switch `TONA_Q6K_EXP_ROWS`.
Bit identity: check-widths (2,3,4,8) 0 positions differ and `--repeat 2` hashes equal for R = 1, 2, 4 (`83e584249555e930` / `5ab8ef49f0470b76`).
Ornith bench pass ms (2 rounds reversed, spread in brackets), R = 1 / 2 / 4: w1 8.09 / 8.11 / 8.16, w2 10.46 / 10.46 / 10.50, w4 14.45 (0.08)
/ 14.39 (0.01) / 14.45 (0.01), w8 22.59 (0.03) / 22.46 (0.12) / 22.48 (0.05).
Result: R = 2 gains 0.06 ms at width 4 and 0.13 ms at width 8 (0.6 %), inside the spread of that cell; R = 4 gains nothing and loses 0.07 ms at
width 1. Cause: more reads in flight per warp do not raise the bandwidth, so the kernel is not limited by the one-chain latency per warp. The
remaining candidates are the decode ALU work and the shared-memory staging of the Q6_K sub-blocks; a variant that keeps the weights in
registers (no staging) would change the lane map and is a rewrite, not tried here. Dropped, code removed (no switch left in shared code).

### Size of the launch-latency fusion and the Q6_K staging test (Ornith, throwaway builds, timing only)

Upper bound of any fusion: a duplicate of an idempotent kernel inside every layer graph shows what one launch costs in the graph. Ornith bench
pass ms, 2 rounds reversed (spread in brackets), widths 1 / 4 / 8: base 8.105 (0.01) / 14.525 (0.05) / 22.725 (0.15); `k_router_topk` twice 8.250 /
14.740 / 22.830; attention-input RMSNorm+quantize twice 8.235 / 14.695 / 22.765. One removed small kernel is worth 3.3 to 3.6 us per layer at
width 1 (0.13 to 0.15 ms per pass), up to 5.4 us at width 4 and 1 to 3 us at width 8. Four fusions (norm into matvec, topk into the router matvec, combine
into the next norm, add-norm) are therefore worth at most 0.4 to 0.6 ms per pass (3 % at width 1, 2 % at width 8) before the cost of the
added work, and the offload path cannot fuse across its graph segments (combine runs in the hit graph or after the host wait, the next layer's norm in
the next layer's graph). Estimated gain per fusion about 1 %: not built.

Staging test for `k_q6k_exp_smem` (bytes read directly from global memory instead of through the warp's shared buffer, same bytes, token
hash equal `83e584249555e930`): pass ms, widths 1 / 4 / 8, staged 8.100 / 14.525 / 22.610, direct 8.095 / 14.575 / 22.600. No difference, so the
staging is not the limiter either; with k = 512 the loop runs once per row, so the kernel is one load, one decode, one shuffle chain and a
store per warp. A register-based rewrite would not change that chain: not built. Code of both tests removed.

### Spinning OpenMP wait on the 5060 Ti (merge of `feat/cuda-w60`, `ee62aa9f`)

Server decode, code workload, det=0, MTP, tok/s median (min-max), `GOMP_SPINCOUNT=100000` (spin) against the engine's passive default, both with
`TONA_CUDA_CPU_KEEP` auto. Part 1: 3 rounds interleaved (round 2 reversed), 1 cold + 5 warm requests per server = 15 samples per cell, host
otherwise idle, one token SHA per model across all servers (Ornith `223a8a6908175409`, Coder `0b6b8c2f4130b742`).

| Model | passive | spin | Change |
|---|---|---|---|
| Ornith MTP | 173.5 (171.7-175.8) | 180.6 (179.1-181.0) | +4.1 % |
| Coder MTP | 79.1 (79.0-79.2) | 79.1 (76.7-79.2) | 0 % |

Why Coder does not gain (the line `miss share model` of every start, `log_share`, ms per expert; spin / passive): Ornith cpu0 0.040 to 0.049 / 0.147 to
0.174, per expert 0.024 to 0.028 / 0.027 to 0.042, copy 0.147: with spin `cpu0 < copy`, so `cheap_cpu_call` fires and every miss goes to the CPU;
passive does not. Coder cpu0 0.214 to 0.275 / 0.226 to 0.435, per expert 0.30 to 0.49, copy 0.156: `cpu0` stays above the copy with spin too, and one
expert on the CPU costs twice a copy, so the rule does not fire. Probe (spin, 3 rounds interleaved, 15 samples): `TONA_CUDA_CPU_KEEP=-1` (all
misses on the CPU) 76.9 (76.8-77.1) against auto 79.2 (79.1-79.4), SHA equal: all-CPU loses 2.9 %, the rule is right on this card (copy-cheap for
Coder), its inputs are not wrong.

Correctness with spin (GPU 1, after part 1, det=1): check-widths (2,3,4,8) 0 positions differ and `--repeat 2` hashes equal between passive and spin
for Coder (`342018eabbdc922b` / `ce45b245fd7d8fe2`) and Ornith (`83e584249555e930` / `5ab8ef49f0470b76`).

Foreign load (busy shell loops in `timeout` scopes, 128 cores), one round per arm, server decode tok/s median (3 to 5 warm samples; an unloaded
server starts in 26 s, a loaded one in 170 s):

| Model | Busy loops | passive | spin | Change |
|---|---|---|---|---|
| Ornith MTP | 0 | 173.5 | 180.6 | +4.1 % |
| Ornith MTP | 64 | 82.8 (80.8-83.1) | 64.6 (64.5-64.7) | -22 % |
| Ornith MTP | 128 | 22.4 (21.8-23.0) | 13.7 (12.6-15.0) | -39 % |
| Coder MTP | 0 | 79.1 | 79.1 | 0 % |
| Coder MTP | 64 | 38.3 (38.0-38.5) | 22.7 (22.2-23.3) | -41 % |
| Coder MTP | 128 | not run | 10.3 (3 samples) | |

Token SHA equal in every cell. Decision reached: spin is worse than passive under load on this card (all cells, one round each); the 128-loop arm
for passive Coder and rounds 2 and 3 were cut by the coordinator (6 min per set at 128 busy loops, decision reached after round 1). The 128-loop
Coder sample count is low because that server hit the 380 s limit; an earlier script left the servers of the 128 arm behind and the first 64-loop servers
failed to start (VRAM held), they are discarded and the 64-loop arm was rerun with explicit cleanup. Switch point for an adaptive spin: already
64 busy loops (half of the cores) cost passive 52 % and spin 64 % of the unloaded decode.
