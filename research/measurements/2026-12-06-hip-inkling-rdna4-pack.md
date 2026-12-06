# HIP Inkling-2-Mini Loop-Core-First VRAM Placement & RDNA4 Micro-Pack (#368)

Status: plan written before any GPU run (AGENTS.md rule 2). Results are appended below after each stage.

## Question and decision

1. **Loop-Core-First VRAM Expert Placement (`ik_llama.cpp #3077`):** On 8 GB and 12 GB VRAM budgets (`TONA_VRAM_GB=8`,
   `TONA_VRAM_GB=12`), does prioritizing Inkling-2-Mini's looped core layers `[6..17]` (visited 3x/token = 75 % of MoE
   expert traffic) to 100 % VRAM residency before prelude `[0..5]` and coda `[18..23]` substantially accelerate offload
   decode while staying 100 % bit-exact under `TONA_DETERMINISTIC=1` and leaving 16 GB full-VRAM decode untouched?
2. **RDNA4 `n=1` Matvec Cleanup (`llama.cpp #33582` / dead LDS audit):** Does removing the unused 2 KB `d_kmask8` LDS
   copy in `matvec.hip` (`IQ3_S`/`IQ2_S`) and specializing single-sub-block `k_expert_mv_one` (`in == 32 * L`, matching
   Inkling `exp_dn` `in=1024, L=32`) improve or preserve 16 GB resident Inkling decode while staying 100 % bit-exact?
3. **`GPU_MAX_HW_QUEUES=2` on RDNA4 (`vLLM #70223` / `ROCm/TheRock #10337`):** Does setting `GPU_MAX_HW_QUEUES=2` on
   RX 9060 XT (`gfx1200`) improve decode or prefill on Coder IQ1_M + MTP or Inkling-2-Mini + DSpark, or is default
   already optimal?

Source audit notes (no code change needed — already optimal in Tona HIP):
- **Inkling RMSNorm / depth-mix `D=2304` (`vLLM #71920`):** `k_rms_q8_batch` (`decode_fused.hip:182`) and
  `k_depth_mix_batched` (`kernels.hip:126`) already use `768` threads (24 waves, `2304 / 768 = 3` exact channels/thread,
  0 % wasted lanes), and `k_rms_rows` / `k_ctl_gate` use `256` threads (`2304 / 256 = 9` exact iterations).
- **DSpark dead proposal KV writes (`SGLang #55130`):** `DSpark::run_layer` (`dspark.hip:211-212`) already passes
  `nullptr` as the K/V cache destination for draft tokens; only `DSpark::inject` writes accepted target features to
  `L.K_cache` / `L.V_cache`.

Decision rules:
- Keep Loop-Core-First if 8 GB and 12 GB offload decode improve by >= 10 %, 16 GB resident decode does not regress
  (within +- 1 %), and all outputs are 100 % bit-identical under `TONA_DETERMINISTIC=1`.
- Keep the `matvec.hip` / `expert_mv.hip` cleanup if 16 GB resident decode is faster or equal (within spread) and
  100 % bit-identical against the CPU oracle and baseline server.
- Add a `GPU_MAX_HW_QUEUES=2` guard only if Stage 5 measures >= +2 % gain on at least one model without regressing
  any other model; otherwise document the measurement and keep default.

## Scope and size

- Baseline (Arm A): clean `origin/main` (`fdaa0e0e`, `work/build/base/tona-server`).
- Candidate (Arm B): `perf/hip-inkling-rdna4-pack` (`05fe9d38`, `work/build/engine/tona-server`).
- Inkling model: `work/models/inkling-2-mini/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` + DSpark
  `work/models/draft/dspark-Inkling-2-Mini-Q8_0.gguf`.
- Coder model (Stage 5): `work/models/coder-iq1_m/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf` + MTP
  `work/models/draft/mtp-Qwen3.8-Flash-Next-Q8_0.gguf`.
- Stage 1 (oracle/GPU tests): `test_gpu_inkling_ops` + `test_gpu_inkling_forward` (decode, chunk, verify, graph) (~1 min).
- Stage 2 (12 GB offload A/B): `ab.py`, `TONA_VRAM_GB=12`, `TONA_DETERMINISTIC=1`, `512:200`, `--ctx 8192`, 3 fixed rounds (~2.5 min).
  Size: PCIe expert traffic drops 2.0x (8.9 -> 4.5 offloaded layer-visits/token); 3 paired rounds resolve a > 15 % effect at > 10 sigma and verify bit-exact SHA across AB/BA/AB.
- Stage 3 (8 GB offload A/B): `ab.py`, `TONA_VRAM_GB=8`, `TONA_DETERMINISTIC=1`, `512:200`, `--ctx 8192`, 3 fixed rounds (~3 min).
  Size: PCIe expert traffic drops 34 % (28.1 -> 18.5 offloaded layer-visits/token); 3 paired rounds resolve a > 15 % effect and verify bit-exact SHA.
- Stage 4 (16 GB resident A/B): `ab.py`, default VRAM (16 GB), `TONA_DETERMINISTIC=1`, `512:200`, `--ctx 8192`, 4 fixed rounds (~2.5 min).
  Size: 4 paired rounds resolve resident decode within +- 1 % and verify bit-exact SHA.
- Stage 5 (`GPU_MAX_HW_QUEUES=2` probe): `ab.py`, single build `work/build/engine`, A unset vs B `GPU_MAX_HW_QUEUES=2`,
  3 fixed rounds on Inkling (`512:200`, `--ctx 8192`) and 3 fixed rounds on Coder (`2000:200`, `--ctx 262144`) (~4 min).

## Expectation

- Stage 1: all GPU ops and oracle forward tests pass 100 %.
- Stage 2 (12 GB offload): decode +15 % to +70 %, prefill -5 % to +25 %, output SHA 100 % identical.
- Stage 3 (8 GB offload): decode +15 % to +60 %, prefill -5 % to +25 %, output SHA 100 % identical.
- Stage 4 (16 GB resident): decode -0.5 % to +3.0 %, prefill -1.0 % to +2.0 %, output SHA 100 % identical.
- Stage 5 (`GPU_MAX_HW_QUEUES=2`): -2.0 % to +5.0 % (exploratory check against `vLLM #70223` and prior
  `2026-11-12-prefill-bimodal.md`).

## Active tooling

- `TONA_DETERMINISTIC=1` in Stages 2, 3, 4; `TONA_VRAM_GB=12` in Stage 2; `TONA_VRAM_GB=8` in Stage 3;
  `GPU_MAX_HW_QUEUES=2` on Arm B only in Stage 5.
- No profiler, no `TONA_DIAG`, no `TONA_PF_DEBUG`.
- `tools/hw_report.py` and `tools/quiet_check.py` before and after runs.

## Test conditions (before Stage 1)

```text
- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.30 GiB held by others before the run, 10 % busy before the run
- RAM: 60.5 GiB, 51.2 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.16.26385-0000000
- TONA_* variables: none set
- CPU use by other programs over 0.5 s: 0.7 % of all threads, swap in use 6.25 GiB
- Commit: 05fe9d38 (perf/hip-inkling-rdna4-pack)
- Quiet check: warning (1.30 GiB of 15.9 GiB VRAM held by others; desktop baseline, browser closed)
```

## Results

### Stage 1: GPU ops and CPU-oracle forward check (`test_gpu_inkling_ops`, `test_gpu_inkling_forward`)

- `test_gpu_inkling_ops`: **all passed** (every kernel within `<= 2.6e-5` max diff against reference).
- `test_gpu_inkling_forward` on `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`:
  - Plain decode (24 tokens): top-1 equal **24/24**, mean KL `0.00003`, **all passed**.
  - Verify width 5 (60 tokens): top-1 equal **84/84**, mean KL `0.00103`, **all passed**.
  - Graph decode (130 tokens): `experts differ at 0 of 6240 visits`, top-1 equal **129/130**, mean KL `0.00089`, 48.2 tok/s plain, **all passed**.

### Stage 2: 12 GB Offload A/B (`TONA_VRAM_GB=12`, Inkling-2-Mini IQ3_S + DSpark Q8_0, `TONA_DETERMINISTIC=1`)

- Quiet check: warning before/after (1.30 GiB VRAM desktop baseline; high 1-min load average from prior test fading).
- Arm A (`work/build/base`, uniform ~103/128 experts/layer) vs Arm B (`work/build/engine`, loop-core-first: core `[6..17]` 128/128 resident, prelude/coda ~78/128).
- Output SHA: `e627ad9bd6a9191d` in A and B on all rounds (`A = B: yes`).

| Metric | A (uniform), per round | B (core-first), per round | A median | B median | B vs A, mean [CI] | Decision |
|---|---|---|---|---|---|---|
| `prefill@512` (tok/s) | 867.8 / 978.7 | 988.8 / 1052.4 | 923.3 | 1,020.6 | **+10.73 %** [+6.63, +14.84] | **B faster** (round 2) |
| `decode@512` (tok/s) | 65.8 / 67.0 | 73.9 / 73.2 | 66.4 | 73.6 | **+10.74 %** [+8.59, +12.89] | **B faster** (round 2) |

- Against expectation (+15 to +70 %): 12 GB offload on PCIe 5.0 x16 already reached 66.4 tok/s vs 78.9 tok/s full-VRAM; loop-core-first recovered **58 % of the entire 12 GB offload penalty** (now within 6.7 % of full 16 GB VRAM speed).

### Stage 3: 8 GB Offload A/B (`TONA_VRAM_GB=8`, Inkling-2-Mini IQ3_S + DSpark Q8_0, `TONA_DETERMINISTIC=1`)

- Arm A (`work/build/base`, uniform ~52/128 experts/layer) vs Arm B (`work/build/engine`, loop-core-first: core `[6..17]` ~104/128, prelude/coda 0/128).
- Output SHA: `e627ad9bd6a9191d` in A and B on all rounds (`A = B: yes`).

| Run | Metric | A (uniform), per round | B (core-first), per round | A median | B median | B vs A, mean [CI] | Decision |
|---|---|---|---|---|---|---|---|
| Initial (`05fe9d38`) | `prefill@512` (tok/s) | 705.0 / 709.4 | 819.9 / 849.9 | 707.2 | 834.9 | **+18.05 %** [+15.53, +20.56] | **B faster** |
| Initial (`05fe9d38`) | `decode@512` (tok/s) | 47.4 / 47.5 | 55.7 / 55.5 | 47.4 | 55.6 | **+17.25 %** [+16.26, +18.24] | **B faster** |
| Final pure (`e5fc6d0d`) | `prefill@512` (tok/s) | 726.8 / 715.7 | 825.0 / 826.0 | 721.3 | 825.5 | **+14.45 %** [+13.09, +15.82] | **B faster** |
| Final pure (`e5fc6d0d`) | `decode@512` (tok/s) | 47.6 / 47.9 | 56.3 / 56.2 | 47.8 | 56.3 | **+17.75 %** [+16.81, +18.69] | **B faster** |

### Stage 4: 16 GB Full-VRAM Resident A/B & Drop Record for RDNA4 `n=1` Matvec Cleanup (`llama.cpp #33582`)

- **With DSpark (`512:200`, 4 rounds, `TONA_DETERMINISTIC=1`):**
  - `decode@512`: A median **78.9** (78.7-79.0) vs B median **78.9** (78.7-79.3) tok/s (**+0.10 %** [-0.70, +0.90]), SHA `610a591f052811bd` 100 % identical.
  - `prefill@512`: A median 1,161.9 vs B 1,123.4 tok/s (-1.67 % [-9.03, +5.70]; first-request order effect without #168 warm-up, equal on warm pairs: 1,164.1 vs 1,163.0).
- **Plain `T=1` without DSpark (`--drafter none`, `512:200`, 3 rounds, `TONA_DETERMINISTIC=1`):**
  - `decode@512`: A median **60.3** (60.1-60.4) vs B median **60.2** (60.2-60.4) tok/s (**-0.08 %** [-1.10, +0.93]), SHA `53e2caa5f9a0b550` 100 % identical.
- **Drop record (`docs/contribute/measurement.md#before-a-gain-is-dropped`):**
  - Tested: removing dead 2 KB `d_kmask8` LDS copy in `matvec.hip` (`IQ3_S`/`IQ2_S`) and specializing single-sub-block `k_expert_mv_one` (`in == 32 * L`, matching Inkling `exp_dn` `in=1024, L=32`).
  - Why gain was 0.0 %: Tona's HIP `k_matvec_q8` / `k_expert_mv` already run single-wave (`L <= 32`) with pure `__shfl_xor` (zero `__syncthreads()`/LDS reduction) and `ROWQ8_G = 2` K-unroll, and `exp_dn` (`in=1024, rows=2304`) is HBM bandwidth-bound on RX 9060 XT while `amdclang++` already optimizes the single-iteration loop.
  - Decision: Dropped both `expert_mv.hip` and `matvec.hip` edits in commit `e5fc6d0d` so zero shared HIP kernels are touched.

### Stage 5: `GPU_MAX_HW_QUEUES=2` RDNA4 Probe (`vLLM #70223` / `ROCm/TheRock #10337`)

Single build (`work/build/engine`), A unset vs B `GPU_MAX_HW_QUEUES=2`, 3 fixed rounds each. Quiet check before/after: warning (1.30 GiB VRAM baseline; 4 swapped pages in 1 s after run).

| Model | Workload | A median (range) | B (`GPU_MAX_HW_QUEUES=2`) median (range) | B vs A, mean [CI] | SHA A = B |
|---|---|---|---|---|---|
| Inkling-2-Mini + DSpark | `decode@512` | 78.0 (78.0-78.0) | 78.0 (78.0-78.4) | +0.12 % [-0.80, +1.05] | yes (`5c2e707ff2e13f23`) |
| Inkling-2-Mini + DSpark | `prefill@512` | 1,154.8 (1,083.5-1,158.4) | 1,157.1 (1,084.9-1,164.1) | +0.41 % [-7.28, +8.10] | yes (`5c2e707ff2e13f23`) |
| Coder IQ1_M + MTP | `decode@2000` | 71.6 (63.2-71.7) | 71.8 (69.4-72.4) | +3.69 % [-2.58, +9.96] (+0.3 % median) | yes (`c6f21bbc824ba71d`) |
| Coder IQ1_M + MTP | `prefill@2000` | 1,378.2 (1,286.7-1,620.1) | 1,405.9 (1,230.4-1,511.9) | -3.02 % [-8.43, +2.40] | yes (`c6f21bbc824ba71d`) |

- Decision: Not adopted. Default queue behavior on RX 9060 XT already avoids the `GPU_MAX_HW_QUEUES=16` pending-wait slowdown; forcing `GPU_MAX_HW_QUEUES=2` is neutral on Inkling (+0.12 % decode) and Coder median decode (+0.3 %) while trending slightly slower on Coder prefill (-3.02 %).

## Conclusion

- **Kept (`e5fc6d0d`):** Loop-Core-First VRAM expert placement for Inkling-2-Mini (`engine/backends/hip/runtime/inkling/` only): **+17.75 % decode / +14.45 % prefill** at 8 GB VRAM (`47.8 -> 56.3 tok/s`), **+10.74 % decode / +10.73 % prefill** at 12 GB VRAM (`66.4 -> 73.6 tok/s`, within 6.7 % of full 16 GB speed), **0 % regression** on 16 GB resident (`78.9 vs 78.9 tok/s`), **100 % bit-exact** under `TONA_DETERMINISTIC=1`.
- **Dropped / not needed:** `k_expert_mv_one` + `d_kmask8` LDS removal (0.0 % measured gain), `GPU_MAX_HW_QUEUES=2` (neutral on RX 9060 XT), `_blend_rms_norm` D=2304 (already uses 768 threads = 0 % wasted lanes), DSpark proposal KV writes (already passes `nullptr`).

