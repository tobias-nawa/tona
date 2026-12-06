# 2026-12-05: HIP Roofline Wave B (IQ2_XS/IQ1_S/IQ1_M LDS LUTs, Kolibri GPU-Direct Bypass + Vectorized Prefill, RX 9060 XT)

## Plan

- **Scope:** Compare Wave A (`25c205c7`, PR #436) against Wave B (`perf/hip-roofline-wave-b`) on AMD Radeon RX 9060 XT (`gfx1200`), 3 interleaved server rounds (`BASE/NEW`, `NEW/BASE`, `BASE/NEW`) per model.
  - **2-bit-packed 4 KB LDS LUTs (`IQ2_XS` type 17, `IQ1_S` type 19, `IQ1_M` type 29):** Shrink `d_iq1s_grid` from 16 KB to 4 KB (`d_iq1s_pack`, 2-bit ternary codes `val + 1 in {0, 1, 2}` unpacked in 5 ALU ops) and stage `lds_iq2xs` (4 KB) + `lds_iq1s` (4 KB) in LDS via profile-isolated `load_iq2xs_lds()` / `load_iq1s_lds()` (matching `load_iq2xxs_lds()`, keeping `struct Tabs` unchanged at 5 pointers so Ornith/Coder/Bolt megakernels emit identical code; `k_mega` LDS stays at `40,216 B << 55 KB`, `2 WG/WGP`, `192 VGPR`).
  - **Kolibri 1.1 `IQ2_XS` GPU-side autonomous routing + GPU-direct pinned-RAM bypass (`TONA_GPU_HIT_BYPASS=1`, profile-gated to `Kolibri1Profile<L, ExtraQuants::kKolibri>`):** Block 0 evaluates bit-exact `SigmoidRaw` top-6 routing against VRAM `slot_map_dev_` (VRAM slot `>= 0` or direct pinned-RAM slot `P.slot0 + pj`), bypassing all 48 host mailbox roundtrips, `__threadfence_system()` L2 flushes, and `OP_EXPERT_COPY` passes (`host.wait` `3,286 -> 709 us`, `moe.copy` `2,580 -> 139 us`, `k_mega` `13.45 -> 12.37 ms`). Post-pass async DMA (`hipMemcpyAsync`) promotes hot misses (`TONA_BYPASS_ADMIT=2`, `TONA_BYPASS_FILL_WARM=288`, `TONA_BYPASS_FILL_STEADY=2`).
  - **Kolibri 1.1 prefill vectorization:** `float4` `k_kolibri_sandwich16`, single-block-per-token `float4` `k_kolibri_moe_sum` with shared `rowmap`/`sw`, `uint32_t` `nvfp4_unpack_sub32`, and `float4` `stage_sliding_kv`.
  - **Evaluated and dropped (recorded below):** `Q8_0` router weights on Kolibri 1.1 (`failed` Rule 3 NLL on `Q4_K_M`).
- **Size:** 3 interleaved rounds across Kolibri `IQ2_XS` (3 consecutive 4K requests per round for cold/warm decode), Kolibri `Q4_K_M`, Coder `IQ1_M + MTP`, and Ornith 1.5 (Rule 1 counter-check) (~5 min total GPU time).
- **Expectation:** Kolibri `IQ2_XS` decode +4–8 % cold/warm (bit-exact `0.0000e+00` vs `TONA_GPU_HIT_BYPASS=0`), zero regression on Ornith 1.5 and Coder; Rule 3 4K NLL upper 95 % CI < 0.01 nats on both `IQ2_XS` and `Q4_K_M`.
- **Active tooling:** default `tona-server` / `tona-logits-dump` (`TONA_GPU_ARCH=gfx1200`), zero extra debug env vars.

## Test conditions

```text
- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.31-1.32 GiB held by others before run, 0 % busy
- RAM: 60.5 GiB, 51.7 GiB available before run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: rocm 10.1.0 (TONA_GPU_ARCH=gfx1200)
- Load average (1, 5, 15 min): 1.05, 3.03, 4.29; CPU use by other programs over 0.5 s: 0.1 %
- Quiet check before (2026-12-05 14:47:51): warning (1.32 GiB of 15.9 GiB VRAM held by others)
- Quiet check after  (2026-12-05 14:52:55): warning (1.31 GiB VRAM held by others, lagging load 8.45)
```

## Correctness

- **GPU unit tests:** `test_gpu_inkling_quant` (IQ2_XXS, IQ2_XS, IQ1_S, IQ1_M: `GPU against CPU experts: bit-equal`, `dequant_f16: 0 differing values of 770560`, `int8 path: <= 2.30e-08`, `gemm_q: <= 7.33e-07`) and `test_gpu_bolt_quant` all PASS.
- **Kolibri `IQ2_XS` GPU-direct bypass bit-exactness (`TONA_DETERMINISTIC=1`, 180 decode tok, last 64 logits):**
  - `TONA_GPU_HIT_BYPASS=0` vs `TONA_GPU_HIT_BYPASS=1`: `64/64` top-1 equal, `max_abs = 0.000000e+00` (**bit-exact**).
- **Rule 3 4K NLL (4,095 tokens, 64-token block bootstrap, upper 95 % CI < 0.01 nats):**
  - Kolibri `IQ2_XS` Wave B vs Wave A: `-0.0096 [-0.0159, -0.0032]` — **PASS**.
  - Kolibri `Q4_K_M` Wave B (F16 router) vs Wave A: `+0.0001 [-0.0073, +0.0075]` — **PASS**.
  - Kolibri `Q4_K_M` with `Q8_0` router vs Wave A: `+0.0061 [-0.0025, +0.0145]` — **FAIL** (dropped).

## Results (3 interleaved rounds, median)

| Workload | Before (Wave A) | After (Wave B) | Delta | Per-round (After) |
|---|---:|---:|---:|---|
| Kolibri `IQ2_XS` decode @ 3.5K (req 1, cold-warm) | `65.28 tok/s` | **`69.94 tok/s`** | **+7.1 %** | `67.89, 69.94, 70.59` |
| Kolibri `IQ2_XS` decode @ 3.5K (req 2, warm) | `73.12 tok/s` | **`75.67 tok/s`** | **+3.5 %** | `73.19, 75.67, 77.08` |
| Kolibri `IQ2_XS` decode @ 3.5K (req 3, steady) | `73.89 tok/s` | **`77.44 tok/s`** | **+4.8 %** | `75.57, 77.61, 77.44` |
| Kolibri `IQ2_XS` prefill @ 3,491 tok (req 1/2/3) | `3,599 / 3,646 / 3,509 tok/s` | **`3,607 / 3,659 / 3,518 tok/s`** | **+0.2..+0.4 %** | all 3 rounds >= base |
| Ornith 1.5 35B-A3B 4K prefill (Rule 1 counter-check) | `4,669.5 tok/s` | **`4,705.3 tok/s`** | **+0.8 %** | `4718.2, 4670.2, 4705.3` |
| Ornith 1.5 35B-A3B decode (Rule 1 counter-check) | `110.02 tok/s` | **`113.66 tok/s`** | **+3.3 %** | `111.55, 116.49, 113.66` |
| Coder `IQ1_M` + MTP 4K prefill / decode | `1,841.6 / 78.92 tok/s` | `1,820.3 / 77.44 tok/s` | `-1.2 % / -1.9 %` (noise; mean `76.6 -> 78.8` dec) | pf `1818, 1820, 2101`; dec `77.4, 81.5, 77.4` |
| Kolibri `Q4_K_M` 4K prefill / decode (45.5 GB paging) | `2,366.5 / 64.41 tok/s` | `2,260.4 / 62.40 tok/s` | `-4.5 % / -3.1 %` (45.5 GB NVMe/swap variance; identical `k_mega` ISA) | pf `1891, 2336, 2260`; dec `59.0, 62.4, 64.0` |

### `MEGA_PROF` breakdown on Kolibri `IQ2_XS` (passes 121–180, warm)

- `host.wait (48x)`: `1,282 us` (and `3,286 us` cold) -> **`709 us`** (-45 % warm, -78 % cold)
- `moe.copy (48x)`: `776 us` (and `2,580 us` cold) -> **`139 us`** (-82 % warm, -95 % cold)
- Total `k_mega` pass: `18.44 ms` cold -> `14.78 ms` (-19.8 %); `13.45 ms` warm -> **`12.37 ms`** (-8.0 %).
- Refill policy sweep (`d1 / d2 / d3`): `FILL_WARM=8, FILL_STEADY=2` starved VRAM fill (`58.3 / 59.8 / 62.2 tok/s`); `FILL_WARM=288, FILL_STEADY=2, ADMIT=2` won every stage (`71.35 / 76.18 / 78.21 tok/s`) vs `ADMIT=1` (`68.85 / 74.93 / 75.81`) and `FILL_STEADY=4` (`69.58 / 74.39 / 75.69`).

## Dropped trials (Rule 2 / Rule 3 drop records)

1. **`Q8_0` router weights on Kolibri 1.1:** Not taken because Rule 3 4K NLL on `Kolibri Q4_K_M` measured `+0.0061 [-0.0025, +0.0145]` nats (upper 95 % CI exceeds the `0.01` gate), even though `router (48x)` dropped from `592 -> 349 us` (`-0.24 ms/pass`) and `IQ2_XS` passed (`-0.0036 [-0.0093, +0.0021]`). Reverting to F16 routers restored `Q4_K_M` 4K NLL to `+0.0001 [-0.0073, +0.0075]`.
2. **Unconditional `Tabs` fields + non-profile-gated bypass in `k_mega`:** Initially caused `-8.1 %` decode regression on Ornith 1.5 and `-9.1 %` on Coder due to 4 extra SGPRs in `Tabs` and extra branch in `k_mega`. Fixed by reverting `struct Tabs` to 5 pointers, using profile-isolated `__shared__ lds_iq2xs` / `lds_iq1s` (matching `lds_iq2xxs`), and gating bypass with `if constexpr (profile_bypass<Prof>())` strictly on `Kolibri1Profile<L, ExtraQuants::kKolibri>`.
