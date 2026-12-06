# CUDA Decode & Loop-Core-First VRAM Placement on RTX 4090 (2026-12-06)

Branch: `perf/cuda-decode-inkling-vram` vs `origin/main` (`0dfdd2bc`).
Related issues: #350, #87 (verified fixed on `main`).
Models:
- `Ornith-1.5-35B-Q4_K_M.gguf` (21.71 GB, resident on 24 GiB VRAM and offloaded at `TONA_VRAM_GB=14` for #87)
- `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (11.43 GB, resident at 24 GiB and offloaded at `TONA_VRAM_GB=12` and `TONA_VRAM_GB=8`)

## Plan (written before the runs)

- **Decision served:** Verify 100 % bit-exactness (`TONA_DETERMINISTIC=1`) and decide whether to ship three CUDA optimizations on `main`:
  1. Coalesced `Q4_K`/`Q6_K` paired expert decode (`k_q4k_exp_w32_coal_pair`, `k_q4k_exp_l8_coal_pair`, `k_q6k_exp_smem_pair`) replacing uncoalesced `k_matvec_q8_exp_pair` in `decode_fast.h`, plus fused DeltaNet norm-gate-Q8 (`deltanet.h`, `runner.cu`, `q4_runner.cu`) eliminating 30 `launch_quantize_q8` round-trips per token on Ornith (36 on Coder).
  2. Exact-byte Loop-Core-First VRAM expert placement for Inkling 2 Mini (`ik_vram_plan.h`, `ik_state.cu`, `ik_backend.cu`), filling looped core layers `[6..17]` (3 visits/token, 75 % of expert traffic) to 128/128 in VRAM before prelude `[0..5]` and coda `[18..23]` while using exact per-layer expert byte sizes (`layer_expert_bytes`) so mixed-precision GSQ-RCO quantizations never exceed `exp_room`, and keeping the 100 % VRAM fast path unchanged on 16/24 GB cards.
  3. Batched `eh_proj` (`q4_mtp.cu`) collapsing `nb` per-token matvecs into `BMAX`-wide batches (verified by build and `test_cuda_matvec`; Coder 58.4 GB exceeds this host's 45.1 GiB cgroup RAM cap and is not timed here).
- **Scope:**
  1. GPU unit tests: `test_inkling_cuda_plan`, `test_cuda_deltanet` (including fused `out_xq`/`out_meta` bit-exactness across `NB = 1..8`, `split = 1, 2, 4, 8`), `test_cuda_moe_tc_types`, `test_cuda_matvec`.
  2. Correctness (`TONA_DETERMINISTIC=1`):
     - Ornith 1.5: `tona-check` against FP32 CPU reference (`16/16` top-1 equal), `--check-widths 2,4` (`0` diffs), and byte-identical first-logits SHA-256 & generated IDs hash between BASE and OPT.
     - Inkling 2 Mini: byte-identical first-logits SHA-256 & generated IDs hash between BASE and OPT at 24 GB (resident), `TONA_VRAM_GB=12`, and `TONA_VRAM_GB=8`.
  3. Interleaved A/B speed (alternating BASE and OPT per round, quiet machine before and after):
     - Ornith 1.5 (`4096p`, `128` gen, `--ctx 8192`, `--widths 1,4`): 5 interleaved pairs.
     - Ornith 1.5 `tona-server` with MTP (`~4K` prompt, `max_tokens = 200`, `--ctx 8192`, `temperature = 0`): 3 interleaved pairs.
     - Inkling 2 Mini (`512p`, `64` gen, `--ctx 8192`, `--widths 1,4`): 3 interleaved pairs each at `TONA_VRAM_GB=8`, `TONA_VRAM_GB=12`, and uncapped 24 GB resident.
- **Size and cost:**
  - Quiet RTX 4090 `tona-cuda-bench` spread is `s < 0.5 %`. Over `n = 5` interleaved pairs on Ornith, 95 % CI half-width is `~2 * s / sqrt(5) ≈ 0.45 %`, resolving any `>= 1.0 %` decode change cleanly. Over `n = 3` interleaved pairs on Inkling, 95 % CI half-width is `< 1.0 %`, decisively resolving the expected `+15..100 %` offload decode gain and verifying `< 1 %` zero regression on 24 GB resident.
  - Wall time: ~10 minutes total GPU time across all interleaved pairs and determinism checks.
- **Expectation (with tolerance):**
  - Ornith 1.5 decode (`B = 1` and `B = 4`, plain & server MTP): **+3 % to +12 %**; prefill unchanged (**±1.0 %**).
  - Inkling 2 Mini decode at `TONA_VRAM_GB=8`: **+35 % to +100 %**; at `TONA_VRAM_GB=12`: **+15 % to +50 %**; at 24 GB resident: **0 % (±1.0 %)**.
- **Active tooling:** `work/build/cuda89_base` (`origin/main` `0dfdd2bc`) vs `work/build/cuda89` (`perf/cuda-decode-inkling-vram`), `python3 tools/hw_report.py`, `python3 tools/quiet_check.py`; no profiler or debug switches enabled during timed runs.

## Test conditions

- CPU: Intel(R) Core(TM) i7-10700F CPU @ 2.90GHz, 8 cores / 16 threads
- GPU: NVIDIA GeForce RTX 4090, 24.0 GiB VRAM, 0.0 GiB held by others before each run
- RAM: 47.0 GiB, 42.2–44.5 GiB available before each run
- OS: Ubuntu 24.04.5 LTS, kernel 6.8.0-151-generic (x86_64)
- Driver and toolkit: nvcc 13.3, NVIDIA driver 610.57.04
- TONA_* variables: none set during timed Ornith runs (`TONA_DETERMINISTIC=1` on determinism and server MTP A/B; `TONA_VRAM_GB=8` or `12` only on Inkling offload A/B; `TONA_VRAM_GB=14` and `TONA_CUDA_CPU_KEEP=-1|0` on #87 verification)
- cgroup limits of this shell: MemoryMax=45.1G, MemorySwapMax=0.0G
- CPU use by other programs over 0.5 s: 0.0–0.2 % of all threads, swap in use 0.05–0.08 GiB
- sandbox: yes (`/.dockerenv` exists)
- Base commit: `0dfdd2bc` (`origin/main`) vs `perf/cuda-decode-inkling-vram`
- Quiet checks:
  - Issue #87 bench (`18:15:51` ok) and 10-run 16K server matrix (`18:23:29` ok -> `18:25:03` ok)
  - Ornith 5-pair A/B: before `18:36:23` ok, after `18:39:00` ok
  - Inkling 24 GB resident 3-pair A/B: before `18:39:20` ok, after `18:56:37` ok
  - Inkling exact-byte 8 GB / 12 GB 3-pair A/B: before `19:03:38` ok, after `19:20:10` ok
  - Ornith `tona-server` MTP 3-pair A/B: before `19:20:10` ok, after `19:20:56` ok

## Issue #87 Verification on `origin/main` (`0dfdd2bc`)

Verified on Ornith 1.5 35B-A3B (`Q4_K_M`, 16K context, `TONA_DETERMINISTIC=1`):
- `test_cuda_moe_tc_types`: `ok`
- `tona-cuda-bench --prompt 16384 --gen 32 --ctx 18000 --check-widths 2,4`: `0 of 16 positions differ` on Resident (24 GB), Offloaded (`TONA_VRAM_GB=14`, `TONA_CUDA_CPU_KEEP=-1`), and Offloaded (`TONA_VRAM_GB=14`, `TONA_CUDA_CPU_KEEP=0`).
- `tona-cuda-bench --prompt 16384 --gen 32 --ctx 18000 --repeat 2`: across all 6 repeats (Resident 0 misses, Offloaded `CPU_KEEP=-1` 923 -> 99 CPU misses, Offloaded `CPU_KEEP=0` 874 -> 51 promoted misses), `first logits hash = e5aa67e09e926fa7` (6/6 equal), `generated ids hash = bf819bcfb1d1980e` (6/6 equal), and raw FP32 logits SHA-256 (`248,320` floats) = `f4c2bb200a10195c42e78272fd940ffb6c4fa90704e417a45540b252d4df48f9` (3/3 byte-identical).
- `tona-server --backend cuda --ctx 18000` (`14,783` prompt tokens, `max_tokens = 96`, `temperature = 0`, `seed = 42`, `TONA_DETERMINISTIC=1`): 10/10 runs across `resident_plain`, `resident_mtp`, `offload_keep_m1_plain`, `offload_keep_m1_mtp`, `offload_keep_0_mtp` (2 repeats each) produced **1 unique SHA-256**: `8c60761585b7ef39003539986b01f0e231a7f2808ffca9bc3e4e24c71a364626`.

## Correctness (`perf/cuda-decode-inkling-vram` vs `0dfdd2bc`)

- **Unit tests (RTX 4090):** `test_inkling_cuda_plan: all ok` (including mixed-bpw GSQ-RCO budget check), `deltanet split: ok` (state, output, and fused `out_xq`/`out_meta` bit-identical to standalone `launch_quantize_q8` across `NB = 1..8`, `split = 1, 2, 4, 8`), `moe tc types: ok`, `test_cuda_matvec: ok`.
- **Ornith 1.5 (`TONA_DETERMINISTIC=1`):**
  - `tona-check` vs FP32 CPU reference: **26/26** steps (10 prompt + 16 gen) top-1 equal (`worst rel 9.83e-02`).
  - `--check-widths 2,4`: `0 of 16 positions differ`.
  - BASE vs OPT raw FP32 first-logits SHA-256 (`4096p`): `cd8058bdd217c705afff6f7eca76c925387846f66383106fb2068b966cdefbe8` (**byte-identical**), `generated ids hash = 33e92d4664c42cf9` (**identical**).
  - `tona-server` MTP (6 runs, BASE vs OPT): **1 unique SHA-256** (`874c18c179508f4e`).
- **Inkling 2 Mini (`TONA_DETERMINISTIC=1`):**
  - 24 GB resident BASE vs OPT raw FP32 first-logits SHA-256: `79d6698503d34b12fd089cca587c62cf3087bcd575ae6c8ee0db83717e715a11` (**byte-identical**).
  - 12 GB offloaded BASE vs OPT raw FP32 first-logits SHA-256: `e45b22f97e29ddc509b7198e5cb411fbde98c30041f16bc308a30162a1ebc35f` (**byte-identical**).
  - 8 GB offloaded BASE vs OPT raw FP32 first-logits SHA-256: `e45b22f97e29ddc509b7198e5cb411fbde98c30041f16bc308a30162a1ebc35f` (**byte-identical**).
  - `generated ids hash = f6222418a5d7f9f3` across all 3 VRAM caps and both builds.

## Interleaved A/B results (RTX 4090 `cuda-sm89`)

All rates are medians with `[min..max]` spreads across alternating BASE/OPT pairs.

### Inkling 2 Mini `IQ3_S` — Exact-Byte Loop-Core-First VRAM Placement (`512p`, `64` gen, 3 pairs per cap)

| VRAM Cap (Placement) | Metric | BASE median (tok/s) | OPT median (tok/s) | Speedup |
|---|---|---:|---:|---:|
| **8 GB** (`TONA_VRAM_GB=8`, BASE `69/128` uniform `6.88 GB`; OPT core `128/128`, outer `0/128`, `6.92 GB`) | 512p warm prefill | 30 `[30..30]` | **62** `[61..62]` | **+106.7 % (2.07×)** |
| **8 GB** (`TONA_VRAM_GB=8`) | Decode `B = 1` | 6.87 `[6.86..6.89]` | **12.77** `[12.75..12.78]` | **+85.9 % (1.86×)** |
| **8 GB** (`TONA_VRAM_GB=8`) | Decode `B = 4` (DSpark verify) | 6.93 `[6.93..6.95]` | **13.32** `[13.31..13.34]` | **+92.2 % (1.92×)** |
| **12 GB** (`TONA_VRAM_GB=12`, BASE `123/128` uniform `10.89 GB`; OPT core `128/128`, outer `118/128`, `10.93 GB`) | 512p warm prefill | 252 `[251..253]` | **535** `[533..535]` | **+112.3 % (2.12×)** |
| **12 GB** (`TONA_VRAM_GB=12`) | Decode `B = 1` | 45.16 `[45.15..45.55]` | **90.71** `[90.54..90.87]` | **+100.9 % (2.01×)** |
| **12 GB** (`TONA_VRAM_GB=12`) | Decode `B = 4` (DSpark verify) | 53.97 `[53.87..54.29]` | **135.22** `[134.24..135.56]` | **+150.5 % (2.51×)** |
| **24 GB** (resident `128/128`) | 512p warm prefill | 1,322 `[1,322..1,323]` | **1,323** `[1,322..1,323]` | +0.08 % |
| **24 GB** (resident `128/128`) | Decode `B = 1` | 148.07 `[148.02..148.09]` | **147.83** `[147.76..148.13]` | -0.16 % |
| **24 GB** (resident `128/128`) | Decode `B = 4` | 327.24 `[327.13..327.51]` | **327.19** `[327.02..327.92]` | -0.02 % |

### Ornith 1.5 35B-A3B `Q4_K_M` — Coalesced `Q4_K`/`Q6_K` Expert Pair + Fused DeltaNet Norm-Gate-Q8 (`4096p`)

| Benchmark | Metric | BASE median (tok/s) | OPT median (tok/s) | Delta |
|---|---|---:|---:|---:|
| `tona-cuda-bench` (`4096p`, `128` gen, 5 pairs) | 4K warm prefill | 11,171 `[11,153..11,193]` | **11,164** `[11,144..11,194]` | -0.06 % |
| `tona-cuda-bench` (`4096p`, `128` gen, 5 pairs) | Decode `B = 1` | 241.02 `[240.60..241.19]` | **243.38** `[243.16..243.42]` | **+0.98 %** (`4.15 -> 4.11 ms`) |
| `tona-cuda-bench` (`4096p`, `128` gen, 5 pairs) | Decode `B = 4` | 598.35 `[597.30..600.03]` | **604.37** `[603.22..605.48]` | **+1.01 %** (`6.69 -> 6.62 ms`) |
| `tona-server` MTP (`3,967p`, `200` gen, 3 pairs) | Decode MTP (`1.97 tok/pass`) | 298.5 `[296.3..298.8]` | **302.8** `[302.5..303.1]` | **+1.44 %** |

## Reading against the plan

- **Inkling 2 Mini Loop-Core-First VRAM placement exceeded the upper end of the expectation on every offloaded metric** (**+85.9 % to +150.5 %** decode, **+106.7 % to +112.3 %** prefill across 8 GB and 12 GB simulated cards, 0.0 % regression on 24 GB resident, 100 % byte-identical FP32 logits).
- **Critical finding during measurement:** An initial uniform-slot-count core-first formula overshot the 8 GB VRAM budget by `+0.45 GB` (`7.33 GB` vs `6.88 GB` BASE) because GSQ-RCO allocates higher-bpw quants (`IQ3_S`/`IQ3_XXS`) to core layers `[6..17]` and lower-bpw quants (`IQ1_S`/`Q2_0`) to prelude `[0..5]`. Replacing it with exact per-layer byte accounting (`layer_expert_bytes`) eliminated the overshoot completely (`6.92 GB` vs `6.88 GB` at 8 GB; `10.93 GB` vs `10.89 GB` at 12 GB) while keeping all 12 core layers 128/128 in VRAM.
- **Ornith 1.5 decode gain landed below the `+3..12 %` expectation (`+0.98 %` `B = 1`, `+1.01 %` `B = 4`, `+1.44 %` server MTP, 5/5 and 3/3 rounds faster with `< 0.1 %` spread):** The RTX 4090's 72 MiB L2 already buffered much of the uncoalesced `Q4_K` pair traffic on `k = 2048`, so the net `-40 us/pass` (`B = 1`) / `-70 us/pass` (`B = 4`) comes cleanly from eliminating 30 `launch_quantize_q8` kernel launches + round-trips plus coalesced `uint4` expert loads, with zero regression on prefill and 100 % bit-exact logits. Kept because it is a clean, bit-exact, consistent `+1.0–1.4 %` win across every round and simplifies/unifies paired expert dispatch with the single-launch coalesced kernels.
