# 2026-11-29: unified CUDA branch on DGX Spark GB10 (`sm_121`): build, correctness, cut invariance, speed (#40)

Question: does `feat/cuda` (all CUDA work merged) build and stay correct on the GB10 (aarch64), what does the "cut
invariance: state DIFFERS" line of `tona-check` mean, and what do prefill, decode and MTP reach now (with `moe_tc_gemm`,
the paired Q4_K/Q6_K matvec, and Bolt 74B for the first time)? Earlier results: [phase 2](2026-11-29-cuda-spark-phase2.md).

## Plan (written before the runs)

**Scope.** Arm `new` = the pushed SHA named in the results, arm `meas` = `cc6ec11c` (the measured phase-2 branch of
the Spark). Same VM and session; arms alternate. Models: Ornith 35B Q4_K_M, Coder 58 GB IQ1_M with `mtp-q8_0`, Bolt 74B.

| Run | What | Rounds |
|---|---|---|
| Correctness | `tona-check --widths 42 --prefill 42 --ref 10` (`TONA_DETERMINISTIC=1`, `TONA_CUDA_PREFILL_MIN=1`), three models; cut runs `--cuts 1 / 48 / 100` on a 290-token trace | 1 |
| Plain = MTP | `tona-server` plain vs MTP, SHA-256 of code, prose and 16K outputs (Ornith, Coder) | 1 |
| Rule 3 | teacher-forced paired -log p, `tona-bolt-bench --nll-out`, `new` against `meas`, Ornith 16000 steps, Coder 8000 steps | 1 |
| Prefill | `--prompt 2048/8192/16384/32768 --prefill-rounds 1` (cold + warm), Ornith, Coder, Bolt | 3 (arms alternate) |
| Decode | `--widths 1,8` (256 tokens per width, plain, no drafter) and `--repeat 5 --gen 128` | 3 + 5 |
| MTP server | `tona-server --ctx 32768`, code, prose, 16K prompt, 1 cold + 3 warm, Ornith and Coder | 3 warm |

**Expectation.**

| Metric | Expected | Tolerance | Source |
|---|---:|---|---|
| Ornith prefill 2K / 8K / 16K / 32K | 2,631 / 2,513 / 2,435 / 2,236 tok/s plus the `moe_tc_gemm` gain | at least the old numbers, +0 to +50 % | phase 2 file, `432523b1` |
| Ornith decode B=1 / B=8 | 88.6 / 305.7 tok/s | 86 to 91 / 295 to 312 | phase 2 file |
| Coder decode B=1 / B=8 | 35.6 / 137.8 tok/s | 33 to 37 / 133 to 141 | phase 2 file |
| Ornith MTP code / prose / 16K | 122 / 99 / 95 tok/s | within 10 % | phase 2 file |
| Coder MTP code / prose / 16K | 66 / 52 / 52 tok/s | within 10 % | phase 2 file |
| Bolt decode B=1 | roughly 30 to 45 tok/s | wide: first Spark number | 245.9 GB/s bandwidth over about 6 GB read per token |
| Widths run | 0 not bit-identical | exact | contract |
| Plain vs MTP SHA | equal | exact | contract |
| Rule 3 `new` - `meas` | below +0.01 nats, upper 95 % bound | gate | AGENTS.md rule 3 |
| Cut invariance | state byte-equal after the fix; DIFFERS before | exact | docs/use/prompt-cache.md |

**Active tooling.** `TONA_DETERMINISTIC=1` for the correctness, server-SHA and NLL runs; `TONA_DIAG=1` in the server
runs; none in the decode and prefill runs. No profiler. The VM is a shared cloud host.

## Test conditions

`tools/hw_report.py` and `tools/quiet_check.py` run on the VM before and after (clean checkout of the SHA measured).

- GPU: NVIDIA GB10 (`sm_121`, 48 SMs, 245.9 GB/s LPDDR5X read, [phase 0](2026-11-29-cuda-phase0-dgx-spark-gb10.md)), 20 CPU cores, 121.7 GiB Unified Memory (116.9 GiB available), swap 0
- OS: Ubuntu 24.04.5, kernel `7.0.0-1022-nvidia` (aarch64), `nvcc 13.2`, `g++ 13.3`
- Build: `-DTONA_BACKEND_CUDA=ON -DTONA_CUDA_ARCHS=121 -DCMAKE_BUILD_TYPE=Release`, clean checkouts
- SHAs: `new` = `b4628357` (all final numbers); `meas` = `cc6ec11c`, run in an earlier session of the same day on the same VM (first campaign `ca949560`, see section 5); the speed runs of `meas` and `new` are therefore not interleaved
- `tools/quiet_check.py`: ok before and after both correctness runs (13:25 to 14:28 UTC, 15:31 to 15:56 UTC) and both speed runs (13:48 to 14:28 UTC, 15:56 to 16:37 UTC)
- The VM is a shared cloud host. Load before the final run: 1.1 (1 min).

## 1. Build (aarch64, `sm_121`)

`feat/cuda` builds on the GB10 without a change: `-DTONA_CUDA_ARCHS=121`, 520 targets, `ctest -R cuda_plan` passes. The one
failure is `test_preempt` with `g++ 13.3` and `-Werror` (`-Wstringop-overflow` in `backend.h`, a shared-code warning of the
older compiler, not aarch64 and not CUDA; AGENTS.md asks for GCC 14); it was fixed on `feat/cuda` by W11 (`d92def0d`). The new
GPU tests `test_cuda_gemm_rows` and `test_cuda_lilicorr` pass.

## 2. Correctness (`b4628357`, `TONA_DETERMINISTIC=1`, `TONA_CUDA_PREFILL_MIN=1`)

| Check | Ornith | Coder | Bolt 74B |
|---|---|---|---|
| `tona-check --widths 42` (25 passes, 119 rows) | **0 not bit-identical** | **0** | **0** (first run of the Bolt backend on the GB10) |
| Top-1 against the CPU oracle, first 10 steps | 10/10 | 10/10 | 10/10 |
| Prefill `mean \|d nll\|` against the oracle (10 tokens) | 8.519e-03 | 4.369e-04 | 6.389e-04 |
| Cut invariance, default (`TONA_CUDA_LT_CANON=1`), 3 cuts x 3 rounds | **byte-equal** | DIFFERS | DIFFERS |
| Cut invariance, `TONA_CUDA_LT_CANON=2` | byte-equal | **byte-equal** | **byte-equal** |

Plain = MTP server output (`TONA_DETERMINISTIC=1`, SHA-256 of 200/200/128 tokens, code / prose / 16K): Ornith
`64a2e00a` / `32b2cc34` / `242f4d3a`, Coder `3a39efd6` / `798bb8a6` / `b5023d38`; **6/6 pairs equal**. The Ornith text differs
from `cc6ec11c` (prefill changed, below); the Coder text is identical to `cc6ec11c` in all three.

### Rule 3 (paired Δ-NLL, one-sided 95 % bound = mean + 1.645 SE, gate 0.01 nats)

| Comparison | Steps | -log p A | -log p B | Δ (B - A) | SE | Upper 95 % |
|---|---:|---:|---:|---:|---:|---:|
| Ornith decode steps, `cc6ec11c` -> `b4628357` | 16000 | 0.35228 | 0.35251 | +0.00023 | 0.00108 | **+0.00201** |
| Coder decode steps, `cc6ec11c` -> `b4628357` | 8000 | 0.13785 | 0.13785 | 0 (all 8000 steps identical) | 0 | **0** |
| Ornith prefill, `TONA_CUDA_MOE_TC=0` -> `=1` (`tona-check --nll-out`, 6725 prompt tokens, `sm_121`) | 6725 | 0.41455 | 0.41362 | -0.00093 | 0.00093 | **+0.00060** |

The decode steps start after a 64-token prompt, so the first two rows test the decode path and the (small) change of the
prefill GEMMs; the third row tests the tensor-core MoE prefill itself on a long prompt. All three pass.

## 3. "Cut invariance ... state DIFFERS" of `tona-check`

**What it checks.** `tona-check --prefill` prefills the first two thirds of its trace in one call and in random pieces and
requires byte-equal states (recurrent state, KV): `docs/use/prompt-cache.md` rests on it (a cache hit continues from a state
that was made with another cut than a cold run).

**It is a real, platform-wide finding, not a Spark tolerance.** It appears on every VM (`work/results/rtx5090`,
`rtx3090ti`, the Spark at `432523b1` and `cc6ec11c`), for Ornith, Coder and Bolt; round 1 (no cut) is byte-equal, every cut
breaks it. It needs `TONA_CUDA_PREFILL_MIN=1` for short traces (shorter pieces take the decode path).

**Cause** (found with the new `tona-check --cuts` and `--nll-out` options, a per-layer row hash and a log of the cuBLASLt
algorithm per shape):

1. cuBLASLt's heuristic picks another algorithm (tile, split-K) for every M. A row is then summed in another order, so a
   prompt cut at another token gives other bits. Example from the log, N = 4096, K = 2048: M = 21 and 22 take one algorithm,
   M = 37 another with 512 bytes of workspace.
2. Even with one algorithm, the thin GEMMs (N <= 64: DeltaNet `beta`/`alpha`, N = 32) change their sum order with M. With the
   algorithm of M = chunk for all shapes this was the last difference in Ornith: layer 0 `qkv`, `gate` and the convolution
   were equal, `beta` differed in all rows of the second piece.
3. Not the cause: flash attention (`TONA_CUDA_FLASH_TC=0` unchanged), the tensor-core MoE (`TONA_CUDA_MOE_TC=0` unchanged),
   DeltaNet (token by token), the convolution kernel.

**Fix** (`ca949560`, refined in `b4628357`): dense GEMMs below the prefill chunk use the algorithm of M = chunk
(`cublasLtMatmulAlgoCheck` makes sure it fits); thin shapes run `k_gemm_rows_nt` (one warp per output, fixed order,
`kernels/gemm_rows.h`, test `test_cuda_gemm_rows`: rows equal for 7 cuts and within 1.2e-6 of a double-precision dot).
Ablation on Ornith, cut at 1 / 48 / 100: algorithm of M = chunk without the thin kernel: DIFFERS; thin kernel without the
canonical algorithm: DIFFERS; both: byte-equal. A split-K filter on top changed nothing.

**The experts' GEMMs cost speed.** Coder and Bolt run the experts through cuBLASLt with M = tokens per expert (tens to
hundreds). First version (`ca949560`): every shape, experts included, used the algorithm of M = 2048. Cut invariance held
for all three models, but Coder prefill fell from 1124 / 937 / 850 / 723 to 627 / 567 / 534 / 482 tok/s (-40 %). A canonical
M of 128 or 256 for the experts did not give byte-equal states (the algorithm of a small M changes its order with M), 512 and
above did. Final design (`b4628357`), `TONA_CUDA_LT_CANON`:

| Level | What | Cut invariance | Coder prefill 2K / 16K, warm | Bolt prefill 2K / 16K, warm |
|---|---|---|---:|---:|
| 0 | heuristic everywhere (before) | no | 1114 / 849 | 1158 / 1134 |
| 1 (default) | dense below the chunk + thin kernel | Ornith yes; Coder, Bolt no | 1107 / 842 (-0.6 / -0.8 %) | 1155 / 1130 |
| 2 | also experts at the algorithm of M = 512 | all three | 888 / 708 (-20 / -17 %) | 1179 / 1153 (+1.8 / +1.7 %) |

Ornith is cut-invariant at the default because its experts run the tensor-core MoE kernel (a fixed order per row). Bolt now defaults to level 2 (section 6); Coder stays at level 1 and is not cut-invariant (known limit in
`docs/use/prompt-cache.md`).

## 4. Speed (`b4628357`; `cc6ec11c` for comparison; median (min-max), 3 runs unless noted)

### Prefill, tok/s (`tona-bolt-bench --prompt N --prefill-rounds 1`: round 0 cold, round 1 warm)

| Model | Prompt | `cc6ec11c` cold / warm | `b4628357` cold / warm | Gain (warm) |
|---|---:|---|---|---:|
| Ornith | 2K | 1993 / 2603 | **3028** (2967-3113) / **3590** (3568-3629) | +37.9 % |
| Ornith | 8K | 2365 / 2545 | 3290 / 3427 | +34.7 % |
| Ornith | 16K | 2353 / 2440 | 3176 / 3236 | +32.6 % |
| Ornith | 32K | 2219 / 2254 | 2902 / 2931 | +30.0 % |
| Coder | 2K | 979 / 1124 | 971 / 1110 | -1.2 % |
| Coder | 8K | 904 / 937 | 895 / 929 | -0.9 % |
| Coder | 16K | 832 / 850 | 820 / 842 | -0.9 % |
| Coder | 32K | 713 / 723 | 691 / 719 | -0.6 % |
| Bolt 74B | 2K | - | 1043 / 1165 | |
| Bolt 74B | 8K | - | 1124 / 1154 | |
| Bolt 74B | 16K | - | 1112 / 1126 | |
| Bolt 74B | 32K | - | 1078 / 1084 | |

The Ornith gain is the tensor-core MoE prefill (`moe_tc_gemm`, `TONA_CUDA_MOE_TC=1`, default). On/off in one session on
`b4628357`: warm 3549 / 3398 / 3231 / 2907 with it against 2580 / 2512 / 2414 / 2254 without, +37.6 / +35.3 / +33.8 / +29.0 %
(2K / 8K / 16K / 32K). The earlier `432523b1` numbers (2631 / 2513 / 2435 / 2236) were the same as the tensor-core-off numbers.
Coder is -0.6 to -1.2 % (the dense GEMMs now use the algorithm of M = chunk for every piece; within a 2 % stability budget). The first Spark numbers of Bolt 74B: about 1.1K tok/s prefill, flat from 2K to 32K.

### Decode, plain, no drafter (`--widths 1,8`, 256 tokens per width, 3 runs; `--repeat 5 --gen 128` for B=1 repeat)

| Model | B | `cc6ec11c` tok/s | `b4628357` tok/s | Change | Plan |
|---|---:|---|---|---:|---|
| Ornith | 1 | 88.75 (88.75-89.07) | 87.61 (87.55-87.74) | **-1.3 %** | 86 to 91: inside |
| Ornith | 8 | 304.42 (299.98-306.61) | 291.33 (290.09-291.56) | **-4.3 %** | 295 to 312: **below** |
| Coder | 1 | 35.66 (35.65-35.67) | 35.64 (35.49-35.67) | 0 | 33 to 37: inside |
| Coder | 8 | 136.43 (136.39-136.51) | 136.32 (135.43-136.54) | 0 | 133 to 141: inside |
| Bolt 74B | 1 | - | **37.19** (37.14-37.30) | | 30 to 45: inside |
| Bolt 74B | 8 | - | **180.05** (179.81-180.26) | | |

B=1 with 5 greedy repeats: Ornith 88.11 -> 86.82, Coder 35.61 -> 35.61, Bolt 37.20 (37.08-37.27). With an estimated 6 GB read per token
(unmeasured), 37.2 tok/s would be about 0.9 of the 245.9 GB/s ceiling.

### MTP server decode (`tona-server --ctx 32768`, `TONA_DETERMINISTIC=1`, 3 warm requests, server decode rate)

| Model, workload | `cc6ec11c` tok/s | `b4628357` tok/s | Change | Plan |
|---|---|---|---:|---|
| Ornith code | 123.67 (123.16-125.78) | 117.29 (116.88-118.14) | **-5.2 %** | 122 +-10 %: inside |
| Ornith prose | 98.36 (97.90-99.06) | 107.21 (106.25-107.91) | +9.0 % | 99: inside |
| Ornith 16K prompt | 96.81 (96.58-97.90) | 98.46 (97.62-100.31) | +1.7 % | 95: inside |
| Coder code | 66.55 (65.89-68.28) | 65.69 (65.37-67.69) | -1.3 % | 66: inside |
| Coder prose | 52.62 (52.35-52.74) | 52.07 (52.06-52.24) | -1.0 % | 52: inside |
| Coder 16K prompt | 52.40 (52.25-53.28) | 51.51 (51.33-51.85) | -1.7 % | 52: inside |

Ornith text differs from `cc6ec11c` (another prefill, so another token path: tokens per pass move the MTP rates up in prose and
down in code); Coder text is identical, so its -1.0 to -1.7 % is speed alone.

## 5. Findings and open points

- **Ornith decode on the GB10 was 1.3 % (B=1) to 4.3 % (B=8) and 5.2 % (MTP code) slower than `cc6ec11c`.** Coder is equal.
  Cause and fix: section 6.
- **First campaign** (`ca949560`, every shape canonical at M = 2048, same VM): Coder prefill 595 / 559 / 530 / 479 tok/s cold
  (-40 %), which led to the final design in section 3. Ornith, Bolt and the correctness results were the same. Raw files kept
  locally.
- The `TONA_CUDA_MOE_TC` default 1 passes Rule 3 on `sm_121` with a 6725-token prompt (section 2) and gives +30 to +38 % prefill.
- `test_preempt` still needs GCC 14 on the GB10 (system compiler 13.3).
- Not run: llama.cpp (unchanged from the earlier Spark files), Bolt MTP/LiLiCorr on the Spark (the drafter came with the same
  merge but is outside this ticket).

## 6. Follow-up on `9418ff55` and later: merge, Ornith decode bisect, Bolt default

**Merge.** `feat/cuda` `9418ff55` (tensor-core matvec and drafter kernels of W20b) merged without a code conflict; `gemm_rows`
and `TONA_CUDA_LT_CANON` were untouched by it. After the merge (`b294f6e3`): widths 0 not bit-identical for all three models,
plain = MTP 6/6 with the same SHAs as before the merge (Ornith `64a2e00a` / `32b2cc34` / `242f4d3a`, Coder `3a39efd6` /
`798bb8a6` / `b5023d38`).

**Bisect of the Ornith decode drop** (`tona-bolt-bench --widths 1,8`, 256 tokens, 3 runs, one build per commit, Ornith decode
tok/s B=1 / B=8; `f0fb7cd5` to `711655a3`, the first merges, hang in Ornith decode on the GB10 and were skipped):

| Commit | What | B=1 | B=8 |
|---|---|---:|---:|
| `cc6ec11c` | measured Spark branch | 89.0 | 304.6 |
| `ba4fa755` | `feat/cuda` with the Spark branch merged | 88.9 | 305.8 |
| `eb5bbf92` | **merge of the 4090 branch** | **84.5** | **287.5** |
| `49a38716` | one reduction order per width (W11) | 86.4 | 287.4 |
| `d92def0d` | paired launch for coalesced Q4_K/Q6_K (W11) | 87.7 | 292.2 |
| `9418ff55` | W20b | 87.6 | 292.5 |

**Cause.** The 4090 branch pairs the experts' gate and up matvecs in one grid (`launch_matvec_pair`, `decode_fast.h`). On the
GB10 that reads the experts slower than two launches of the Spark 1-warp expert kernels. Switch experiment on `9418ff55` (not
committed, `PAIR_OFF`): no pairing at all 90.5 / 314 tok/s; no pairing for experts only **91.7 / 320**; no pairing for dense
only 86.4 / 286.6 (the dense pair is neutral to good); default 87.7 / 293.8.

**Fix** (`12ef5580`, complexity split in `5e1d58e6`): `launch_matvec_pair` takes the two single launches for expert matvecs on
compute capability 12.1; every other GPU keeps the paired launch. Tokens are unchanged (SHA-256 equal, 6/6 plain = MTP,
widths 0 not bit-identical). Final `5e1d58e6`, same VM, median (min-max):

| | `cc6ec11c` (first campaign) | `b4628357` | `5e1d58e6` |
|---|---|---|---|
| Ornith decode B=1, tok/s | 88.75 | 87.61 | **91.36** (91.33-91.38) |
| Ornith decode B=8, tok/s | 304.42 | 291.33 | **319.0** (317.1-321.6) |
| Ornith decode B=1, 5 repeats | 88.11 | 86.82 | 90.7 (90.5-90.7) |
| Ornith MTP code / prose / 16K, tok/s | 123.7 / 98.4 / 96.8 | 117.3 / 107.2 / 98.5 | **124.3 / 112.5 / 104.8** |
| Coder decode B=1 / B=8 | 35.66 / 136.4 | 35.64 / 136.3 | 35.61 / 139.7 |
| Bolt decode B=1 / B=8 | - | 37.19 / 180.1 | 36.73 / 192.6 |

Ornith is now +2.9 % (B=1) and +4.8 % (B=8) above `cc6ec11c`. Coder B=8 (+2.5 %) and Bolt B=8 (+7 %) moved with the W20b
kernels, not with this change (the expert pair is Ornith only: the pair kernels cover Q4_K, Q6_K and Q8_0).

**Bolt default.** `TONA_CUDA_LT_CANON` defaults per engine now: Bolt 2 (cut-invariant, no loss), Ornith and Coder 1; the
variable still overrides. With the default, Bolt cut invariance is byte-equal (cuts 1 and 100, 3 rounds) and Bolt prefill is
1168 (1148-1182) warm at 2K and 1137 (1137-1147) at 16K, against 1155 / 1130 at level 1. Coder at level 1 stays not
cut-invariant; documented in `docs/use/prompt-cache.md`.
