# CUDA unified branch on the RTX 5060 Ti 16 GB: correctness, Rule 3, `kAttnSplits` and speed (#40)

Date 2026-11-29. VM: RTX 5060 Ti 16 GB (sm_120, 36 SMs, PCIe 4.0 x8), GPU 0 only (`CUDA_VISIBLE_DEVICES=0`), AMD EPYC 7742
(30.7-core cgroup quota, `OMP_NUM_THREADS=24`), g++-14, nvcc 13.2. The VM is a shared cloud host: other tenants may load
it; `quiet_check` is reported before and after every series.

## Plan

**Scope.**
1. Build `feat/cuda` at `3e647f44` (first series; the final series ran on `18e1f2d3`, see Results) (`-DTONA_CUDA_ARCHS=120 -DTONA_MARCH=x86-64-v3`, the flags of the M4b/M4c builds), run
   `cuda_plan`.
2. Correctness with `tona-check` (`TONA_DETERMINISTIC=1`, `TONA_CUDA_PREFILL_MIN=1`, 46-47 token prompt): widths, prefill
   `mean |d nll|`, Ornith, Bolt and Coder IQ1_M with expert offload. Plain = MTP tokens from the server SHAs of the speed
   series. Rule 3: paired teacher-forced Δ-NLL (`tona-bolt-bench --nll-out`) of `3e647f44` against the M4b/M4c build
   `a53f7963` (plus the 24-line `--nll-out` option of the tool), 64-token prompt, Ornith 16000 steps, Bolt 8000, Coder 6000.
   Tensor-core MoE prefill (`TONA_CUDA_MOE_TC`, default 1): Ornith Δ-NLL TC=1 against TC=0 (2048-token prompt, 8000
   steps), prefill `mean |d nll|` and prefill speed TC=1 against TC=0.
3. `kAttnSplits` 128 against 64 (scratch build, not committed) for Ornith decode at 2K and 16K (B=1, `tona-bolt-bench`,
   6 repeats, 2 rounds in opposite order); Bolt and Coder at 16K as extra cells.
4. Speed: builds `a53f7963` (A, M4b/M4c state) and `3e647f44` (B), 2 rounds in opposite order (B A, A B), so the
   comparison does not depend on the state of the shared host. Per model: prefill 2K/8K/16K (1 cold + 5 warm) and 32K
   (1 cold + 3 warm), plain decode B=1 (1 cold + 5 warm) and B=1 / B=8 (3 runs, `--widths 1,8`), `tona-server`
   (`--ctx 18000`, `TONA_DETERMINISTIC=1`) plain and MTP (Coder: external `mtp-q8_0`; Bolt: history drafts) on code,
   prose and 16K (1 cold + 5 warm). Extra cell: Bolt with `--dflash` (LiLiCorr drafter, from W12).

**Expectation** (sources: M4b/M4c files, the 4090 and Spark measurement files, the 5090 file).
- Correctness: widths 0 not bit-identical on all three models; prefill `mean |d nll|` < 0.01 nats; Δ-NLL upper 95 % bound
  < 0.01 nats. Bit-different tokens against `a53f7963` are expected (new dense Q4_K/Q6_K lane order).
- Ornith decode plain B=1 112.9 (M4a) to about 118-123 (+4-8 %: fused kernels and paired matvec, 5090 saw +4.7 %), MTP code
  133.9 to about 138-145, prefill 2277/2373/2294 (2K/8K/16K) +0-20 % (the tensor-core MoE GEMM only helps the experts that
  sit in VRAM; the PCIe-bound part stays). Tolerance +-3 %.
- Bolt: equal to M4c within +-3 % (prefill 1333/1461/1472/1404, decode B=1 40.7 to 45.0 with `bolt_opt2`, B=7 174.5).
  The 5090 showed -1.6 % for Bolt against the m4b branch.
- Coder: prefill 790/721/653, plain B=1 no MTP 33.6, server plain 20.9 and MTP 25.7/23.7/22.5; +0-10 % from the Spark
  decode kernels, limited by the CPU misses (about 100-140 us each on this EPYC).
- `kAttnSplits`: 64 is at most 2 % faster than 128 at 2K and 16K on 36 SMs (5090 MPS emulation: equal within 1 %).
  If 64 is >= 2 % faster the numbers are reported and the code stays.
- Bolt `--dflash`: 120-190 tok/s on 24 GB cards (W12); here Bolt is offloaded (150 slots/layer), so expect 60-120.

**Active tooling.** `tona-check`, `tona-bolt-bench`, `tona-server` (`TONA_DIAG` off), no profiler or trace. Environment:
`TONA_BACKEND=cuda`, `OMP_NUM_THREADS=24`, `TONA_DETERMINISTIC=1` on decode runs, `TONA_CUDA_PREFILL_MIN=1` only for
`tona-check` (server and bench: default 64). Source of the builds: `git worktree` of the pushed SHA, clean tree.

## Results

**Builds and SHAs.** B1 = `3e647f44` (first series: correctness, Rule 3, `kAttnSplits`, tensor-core MoE prefill, speed rounds 1-2).
`origin/feat/cuda` then moved to `18e1f2d3` (cut-invariance fix with per-engine `TONA_CUDA_LT_CANON`, Bolt cuBLASLt level 2,
tensor-core matvec kernels, drafter kernels). The branch `feat/cuda-w17` is fast-forwarded to `18e1f2d3`; **all numbers
below are `18e1f2d3` unless marked B1**. A = `a53f7963` (M4b/M4c state). `kAttnSplits` and the tensor-core MoE prefill code did
not change between B1 and `18e1f2d3`, so those B1 series stand. Raw data: `work/results/` (not in the repository).

**Test conditions** (`tools/hw_report.py` and `tools/quiet_check.py` on the VM, 2026-11-29): EPYC 7742, NVIDIA RTX 5060 Ti
15.9 GiB (GPU 0), 503 GiB RAM, Ubuntu 24.04, driver 595.104.02, CUDA 13.2. The VM is a shared cloud host. `quiet_check`
before and after: speed rounds 3 and 4 `ok -> ok`; the `18e1f2d3` correctness series `do not measure -> ok`, because the check
counts all GPUs and another tenant held 8.2 GiB on GPU 1 (not used here; GPU 0 free). Correctness results do not depend on
load.

### Correctness (`18e1f2d3`, `TONA_DETERMINISTIC=1`, `TONA_CUDA_PREFILL_MIN=1`)

| Model | `--widths 42` | prefill against decode | check vs CPU reference |
|---|---|---|---|
| Ornith (Q4_K_M) | **0 not bit-identical** (40 passes, 191 rows) | 41 tok (own run, 12 ref steps), top-1 20/21 | 15/16 top-1 equal, worst rel. 9.83e-02 |
| Bolt (74B, offload) | **0 not bit-identical** (41 passes, 196 rows) | 58 tok, 29 steps, top-1 29/29 | 15/16, worst rel. 1.16e-02 |
| Coder IQ1_M (expert offload) | **0 not bit-identical** (40 passes, 191 rows) | 57 tok, 29 steps, top-1 29/29 | 16/16, worst rel. 4.63e-02 |

Plain = MTP: widths 0 not bit-identical covers every verified width including the MTP cut points. The Coder with expert
offload (the case the 5090 could not show) passes. One top-1 difference against the CPU reference on Ornith (step 3) and Bolt: same pattern as in the build-A runs
(`chk_*` of the first series); not analysed further.

**Open:** `tona-check ... --prefill 42 --widths 42` in one run (Ornith, `-n 4`) ends with `CUDA cuBLASLt error in
cublasLtMatmul` (error 13 on `3e647f44`, 14 on `18e1f2d3`) when the widths pass runs before the prefill pass; build A passes.
Both options alone pass, so it is a tool/state interaction (a plan or workspace used after the widths pass), not a result
error. Not fixed here.

### Rule 3: teacher-forced NLL (`tona-bolt-bench --nll-out`, 64-token prompt, paired per step)

| Model | steps | mean NLL A | mean NLL new | delta | SE | upper 95 % |
|---|---|---|---|---|---|---|
| Ornith | 16000 | 0.68554 | 0.68765 | +0.00211 | 0.00145 | +0.00450 |
| Bolt | 8000 | 0.94671 | 0.94707 | +0.00036 | 0.00081 | +0.00169 |
| Coder IQ1_M | 6000 | 0.95561 | 0.95747 | +0.00187 | 0.00249 | +0.00596 |

All upper bounds < 0.01 nats. `18e1f2d3` against `3e647f44`: **all 30000 steps bit-identical** (decode numerics unchanged
by the merge). Tensor-core MoE prefill TC=1 against TC=0 (Ornith, 2048-token prompt, 8000 steps, B1): delta +0.00182, SE
0.00206, upper 95 % +0.00521. Prefill speed TC=1 against TC=0 (B1, tok/s, median, 10 warm): 2K 2360 vs 2099 (+12.4 %), 8K 2316
vs 2072 (+11.8 %), 16K 2211 vs 1990 (+11.1 %).

### `kAttnSplits` 128 against 64 (B1, scratch build, decode B=1, `--repeat 6`, 2 rounds in opposite order)

| Model, ctx | 128 | 64 | 64 against 128 |
|---|---|---|---|
| Ornith 2K | 120.8 (120.1-121.3; 10) | 121.6 (120.5-122.0; 10) | +0.6 % |
| Ornith 16K | 110.0 (109.5-110.2; 10) | 111.0 (110.7-111.1; 10) | +0.9 % |
| Bolt 16K | 37.9 (37.6-37.9; 6) | 37.6 (37.5-37.7; 6) | -0.7 % |
| Coder 16K | 30.5 (30.4-30.5; 6) | 30.6 (30.5-30.6; 6) | +0.3 % |

64 is below the 2 % threshold everywhere: the code stays at 128.

### Speed: A (`a53f7963`, rounds 1-2) against `18e1f2d3` (rounds 3-4), median (min-max; n)

Numbers in tok/s. Prefill: 1 cold round dropped, 5 warm (32K: 3 warm) per round, two rounds. Decode: `tona-bolt-bench`.
The A rounds ran in opposite order around the B1 rounds (A B / B A); the `18e1f2d3` rounds came afterwards, so a
host-state difference is possible (A shows one outlier round: min 99.3 for Ornith B=1).

**Prefill**

| Model | 2K | 8K | 16K | 32K |
|---|---|---|---|---|
| Ornith A | 2056 (2055-2060) | 2034 | 1947 | 1762 |
| Ornith new | 2352 (2349-2353) | 2307 | 2202 | 1968 |
| change | +14.4 % | +13.4 % | +13.1 % | +11.7 % |
| Bolt A | 1313 | 1303 | 1276 | 1228 |
| Bolt new | 1318 (1314-1320) | 1308 | 1282 | 1234 |
| change | +0.4 % | +0.4 % | +0.5 % | +0.5 % |
| Coder A | 700 | 618 | 565 | 488 |
| Coder new | 707 | 622 | 569 | 491 |
| change | +1.1 % | +0.7 % | +0.7 % | +0.6 % |

**Decode (`tona-bolt-bench`, prompt 2048, `TONA_DETERMINISTIC=1`)**

| Model | B=1 `--repeat 6` A | B=1 new | width 1 A | width 1 new | width 8 A | width 8 new |
|---|---|---|---|---|---|---|
| Ornith | 111.0 (99.3-111.3) | 121.6 (120.6-121.8), +9.6 % | 99.7 | 106.2, +6.5 % | 301.1 | 297.9 (277.7-299.1), -1.1 % |
| Bolt | 36.0 (29.2-36.1) | 36.9 (36.5-36.9), +2.6 % | 29.1 | 29.2, +0.4 % | 68.3 | 69.8, +2.2 % |
| Coder | 31.5 (31.4-31.5) | 37.9 (37.8-37.9), +20.3 % | 29.2 | 34.2, +17.0 % | 74.9 | 102.4 (101.6-102.5), +36.7 % |

**`tona-server` decode** (`--ctx 18000`, `TONA_DETERMINISTIC=1`; "MTP" = speculation on; Coder: external `mtp-q8_0`; Bolt:
history drafts), 5 warm requests per round, 2 rounds

| Workload | A plain | new plain | A MTP | new MTP |
|---|---|---|---|---|
| Ornith code | 108.6 | 120.0 (118.9-121.7) | 137.0 | 178.3 (174.7-180.3) |
| Ornith prose | 106.2 | 116.9 | 119.7 | 154.0 |
| Ornith 16K | 98.2 | 106.7 | 115.1 | 145.8 |
| Bolt code | 35.4 | 35.6 | 35.4 | 35.7 |
| Bolt prose | 28.2 | 28.1 | 28.1 | 27.9 |
| Bolt 16K | 29.1 | 31.1 (+7.1 %) | 30.1 | 31.3 (+3.9 %) |
| Coder code | 26.2 | 30.5 | 37.1 | 47.8 |
| Coder prose | 19.6 | 20.5 | 23.6 | 26.0 |
| Coder 16K | 17.5 | 19.3 | 23.4 | 26.6 |

(columns: "plain" = speculation off, "MTP" = speculation on; the Bolt "MTP" column is history drafting.) Bolt `--dflash`
(LiLiCorr drafter, offloaded Bolt): code 37.8 (36.9-38.7), prose 25.0, 16K 25.2 tok/s; no A value (A has no drafter).
Against plain Bolt it is +6 % on code and -11 % on prose and 16K.

### Findings against the plan

- Ornith decode B=1 121.6 (plan 118-123), MTP code 178 (plan 138-145, **far above**; width 8 stays equal, so the gain sits in
  the narrow verify widths; cause not isolated, unchecked). Prefill +12-14 % (plan 0-20 %) from the tensor-core MoE GEMM.
- Bolt equals A within the +-3 % tolerance, except 16K decode (+4-7 %), where the merged Bolt cuBLASLt level 2 helps; prefill
  +0.4 %. The documented 1.7 % from the Spark file does not show on this card.
- Coder decode +17-37 % (plan +0-10 %): above the expectation; cause not isolated (candidates: the Spark decode kernels and the tensor-core matvec); unchecked. Server MTP code 47.8 against 37.1.
- `--dflash` on offloaded Bolt (plan 60-120): 25-38, below the plan; reason not measured.
- Outliers: the A rounds contain Ornith/Bolt B=1 minima 12-20 % below their medians (one round on a loaded host); the
  new rounds have spreads below 2 %.
