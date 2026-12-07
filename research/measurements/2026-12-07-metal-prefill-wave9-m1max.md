# Metal Prefill Wave 9: Bolt 74B Mamba-2 SSD Chunked MMA (`m2_ssd_prefill`, arXiv:2405.21060) & DeltaNet Profile on Apple M1 Max

## Plan

- **Scope:**
  1. Profile `dn_scan` share on `Qwen4-35B-A3B 4096p` (`TONA_METAL_PROFILE=1`) and `m2_scan` share on `Bolt 74B 4096p` (`187d361e`).
  2. Implement FP32 chunked Mamba-2 SSD (`kernels/mamba2_ssd.metal`, `Q = 16`, `N = 128`, `D % 64 == 0`, pure `simdgroup_float8x8` state `S[16]` in registers, 15.94 KB TG memory = 2 TGs/core, `m2_scan` preserved for decode, tail `< 16` tokens, and `TONA_DETERMINISTIC=1`).
  3. Run 3-round interleaved A/B (`work/tmp/wave9-base` at `187d361e` vs Wave 9 `perf/metal-prefill-wave9-ssm-deltanet`) on `Bolt 74B IQ2_XXS` at `512p` and `4096p` (`--ctx 8192`, `d=16`, `b=1` decode regression check).
- **Correctness:**
  - `ctest --test-dir work/build/mtl-sprint -R "metal|gpu_gaps|keepalive"` (9/9).
  - `tona-check --ref 0 --prefill 7` on `Bolt 74B` (`rc=0`).
  - Rule 3 NLL (`tona-width-nll --prefill`, `n=2048`, `MMA=0` FP32 reference vs `MMA=1` Wave 9, threshold `upper 95% CI < 0.01 nats`).
- **Expected duration:** ~3 minutes total.
- **Expectation:**
  - `m2_scan` is 18.0% of `Bolt 74B 4096p` (`190.00 tok/s` normal vs `231.67 tok/s` skipping `m2_scan`), so chunked SSD (`Q = 16`) is expected to yield `+8% to +13%` prefill at `512p` and `4096p` with `0% ± 2%` `b=1` decode regression.
  - `dn_scan` on `Qwen4-35B-A3B 4096p` is only 4.5% (`894.4 ms / 20062.4 ms`), below the `+5%` threshold for Split-WY DeltaNet, so DeltaNet is recorded and skipped.
- **Active tooling:** default env (no `TONA_*` overrides) for all speed runs.

### Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: no toolkit found
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 1.23, 1.27, 1.25
- CPU use by other programs over 0.5 s: 5.8 % of all threads
- sandbox: no
- Baseline commit: `187d361e` (`perf/metal-prefill-wave8-attention`)
- Power state: AC power.
- Quiet check before run: `warning` (other programs 7.6% CPU, load avg 1.23; AC power).

## Results

- **Quiet check after run:** `warning` (other programs 7.7% CPU, AC power; 3-round spread `<= 0.04 tok/s` at `4096p`).
- **Correctness & Rule 3 NLL:**
  - `ctest --test-dir work/build/mtl-sprint -R "metal|gpu_gaps|keepalive"`: **9/9 passed** (9.70 s).
  - `tona-check --ref 0 --prefill 7` on `Bolt 74B`: **PASS (`rc=0`)**.
  - Rule 3 NLL (`tona-width-nll --prefill`, `n=2048`, `MMA=0` FP32 reference vs `MMA=1` Wave 9, block bootstrap `B=64`, 4000 draws; threshold `upper 95% CI < 0.01 nats`):
    - `Bolt 74B`: `dNLL = +0.000930 [-0.001181, +0.002988]` — **PASS**

### 3-round interleaved `tona-bench` A/B (`187d361e` BASE vs Wave 9 OPT, `--ctx 8192`, `d=16`, `b=1`)

| Model & Prompt | BASE prefill (tok/s, range) | OPT prefill (tok/s, range) | Prefill delta | Overlap | Decode `b=1` (BASE -> OPT) |
|---|---|---|---|---|---|
| **Bolt 74B `IQ2_XXS` (`512p`)** | 167.68 (167.49–167.73) | **182.95 (182.48–182.97)** | **+9.11%** | **no (0%)** | 24.01 -> 24.00 (-0.04%) |
| **Bolt 74B `IQ2_XXS` (`4096p`)** | 190.05 (189.97–190.05) | **210.66 (210.65–210.69)** | **+10.84%** | **no (0%)** | 23.15 -> 23.32 (+0.73%) |

## Findings vs Plan & Skipped Experiments

- **Bolt 74B Mamba-2 SSD (`kernels/mamba2_ssd.metal`, arXiv:2405.21060):**
  - Pre-run timing showed sequential `m2_scan` was **18.0%** of Bolt 74B `4096p` prefill (`190.00 tok/s` normal vs `231.67 tok/s` skipping `m2_scan`).
  - Keeping the `[8 x 128]` state per simdgroup purely in `simdgroup_float8x8 S[16]` registers across all `Q = 16` chunks (zero `.thread_elements()`, 15.94 KB TG memory = 2 TGs/core, FP32 MMA for `M = L * (C @ B^T)`, `y_intra = M @ X_dt`, `y_inter = exp(L_cs) * (S @ C^T)^T`, and `S = exp(L_cs[15]) * S + X_dt^T @ B_dec`) recovered **~55%** of the entire `m2_scan` time (`+9.11%` at `512p`, `+10.84%` at `4096p`, 0% overlap, 0% `b=1` decode regression).
- **Split-WY Chunked DeltaNet (profiled & skipped per plan):**
  - `TONA_METAL_PROFILE=1` on `Qwen4-35B-A3B 4096p` measured `dn_scan = 894.4 ms / 20062.4 ms` (**4.5%** of total prefill GPU time), below the `+5%` threshold (and `origin/main` already includes `#473`'s `dn_step_sub8` for Ornith 1.5). Skipped cleanly to move to the final 6-model sweep.
