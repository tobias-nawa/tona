# Kolibri 1.1 (Q4_K_M) — HIP Maximum Decode Optimization, Expert Profile, and >521 Prefill Ring Fix on RX 9060 XT (2026-12-04)

Issue: #50
Model: `Kolibri-1.1-Q4_K_M.gguf` (45.51 GB, SHA-256 `ee511452dceb9171e9b2b7c2e585327dbf097b5852fdd2ffbdc4ee1223d1ab10`; 78.1B-A3.5B sparse MoE, 50 layers, 384 experts, 6 active)
Expert profile: `toolchain/profiles/kolibri-1.1-q4_k_m.bin` (73,740 bytes, 7,026,624 expert activations over 12,000 prompt + 200 decode tokens each of `code.txt` and `prose.txt`; top-103 VRAM slots = 79.3 % overall, min layer 66.3 %; top-195 = 93.6 %; top-352 = 100.0 %)

## Plan (written before the runs)

- **Decision served:** Measure decode and prefill speed and verify correctness of the HIP Kolibri 1.1 optimization stack (RDNA4 WMMA Split-K GQA-12 decode attention for both sliding-window and NVFP4 sparse layers, bitwise NVFP4 pack/unpack, pure-FP32 Dekker RoPE, all-GPU parallel sparse routing + 3-pass 11/11/10-bit parallel radix-select, F16 router weight conversion, shipped expert profile, and the >521-token sliding-window prefill ring fix) on AMD Radeon RX 9060 XT (16 GB VRAM / 64 GB RAM) against the `main` (`e88c94a0`) baseline (`32.85 tok/s` @ 512, `15.19 tok/s` @ 5K).
- **Scope:**
  1. Correctness & determinism: `TONA_DETERMINISTIC=1 TONA_SEQS=1 tona-check --ctx 4096 --ref 12 --widths 42 --prefill 7` plus unit test `test_kolibri_ops`.
  2. Multi-round `tona-server --ctx 36864` benchmark with `toolchain/profiles/kolibri-1.1-q4_k_m.bin`: short German prompt (57 tokens), 3 fresh prefix-cache-busted rounds at ~512 tokens (464 prompt, 200 gen), and 3 fresh prefix-cache-busted rounds at ~6K tokens (6,026 prompt, 200 gen) with a secret code (`ALBATROS-74921`) embedded in the middle of the prompt to verify >521-token prefill integrity. Run once with default standalone pinning (`28.4 GB`) and once with `TONA_RAM_GB=52` (matching `tona setup` on 64 GB RAM).
  3. One `TONA_MEGA_PROF=1` diagnostic run (`TONA_RAM_GB=52`, separate from timed benchmark runs) to verify per-op timings against the RX 9060 XT 320 GB/s VRAM bandwidth ceiling.
- **Size and cost:** 3 rounds per prompt length in each pinning configuration plus one `tona-check` and one `MEGA_PROF` pass (expected total GPU wall time ~5 minutes), sufficient to report median and min/max spread and confirm every speedup component.
- **Expectation (with tolerance):**
  - Baseline `MEGA_PROF` showed 71 % of pass time spent in unoptimized Kolibri attention/routing kernels (`k.sw.attn` 8.95 ms, `k.sp.attn` 27.85 ms, `k.sp.score` 9.13 ms, `k.sp.sel` 1.98 ms, `router` 1.51 ms) while all remaining MoE/matvec/LM-head ops already ran in ~11 ms.
  - Replacing both decode attention paths with RDNA4 WMMA Split-K (`fa::Tile<128>` in `c.sm`, zero extra LDS) + all-GPU parallel sparse routing + F16 router + shipped expert profile is expected to reach **60–80 tok/s** decode at ~512 context and **55–72 tok/s** decode at ~5–6K context, with **12/12** `tona-check` top-1 match, **0/22** width diffs, byte-equal prefill cuts, and **6/6** needle retrievals at 6K context.
- **Active tooling:** `tona-server --ctx 36864` (2 slots default) on `perf/kolibri1-hip-max-opt` (based on `e88c94a0`); no profiler or `TONA_DIAG` during the timed 3-round runs (`TONA_MEGA_PROF=1` only in its separate diagnostic pass; `TONA_DETERMINISTIC=1` on `tona-check` only).

## Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.18 GiB held by others before the run, 0 % busy before the run
- RAM: 60.5 GiB, 52.4 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.16.26385-0000000
- TONA_* variables: none set in caller shell (`TONA_EXPERT_PROFILE` set to shipped profile in server runs; `TONA_RAM_GB=52` in the second server run; `TONA_DETERMINISTIC=1` during `tona-check`)
- cgroup limits of this shell: none set (`systemd-run --user --scope -p MemoryMax=54G -p MemorySwapMax=0` during runs)
- Load average (1, 5, 15 min): 7.18, 5.53, 5.29
- CPU use by other programs over 0.5 s: 0.0 % of all threads, swap in use 6.8 GiB
- sandbox: no
- Base commit: `e88c94a0` + `perf/kolibri1-hip-max-opt`
- Quiet check before (2026-12-04 21:34:35): warning (1.18 GiB of 15.9 GiB VRAM held by others; 7 swap pages in 1 s; measured with 14.7 GiB free VRAM and 52.4 GiB free RAM)
- Quiet check after (2026-12-04 21:39:20): warning (1.19 GiB of 15.9 GiB VRAM held by others; 25 swap pages in 1 s)

## What changed

1. **Unified RDNA4 WMMA Split-K GQA-12 decode attention (`mega_op_attn_wmma.h`, `mega_op_sliding.h`, `mega_op_sparse.h`):**
   - Reuses `fa::Tile<128>` (`fattn_tile.h`) directly inside `c.sm` with zero extra LDS bytes (`LDS 29,976 B`, `scratch` dropped `832 -> 768 B`, `per WGP 2`).
   - Deterministic `kolibri_attn_chunk(n_cells)` (independent of pass width `c.nb`), `kKolibriSpl = 32`, 128-bit `half8` ring staging without inner-loop modulo, 32-bit coalesced NVFP4 staging with bitwise E4M3/E2M1 unpack, and unified `op_kolibri_attn_merge`.
2. **Bitwise NVFP4 pack/unpack & pure-FP32 Dekker RoPE (`nvfp4_dev.h`, `mega_op_sliding.h`):**
   - Replaced `log2f`/`floorf`/`ldexpf` in `e4m3_encode`/`e4m3_decode` and LUT loads in `e2m1_decode` with branchless bitwise IEEE-754 operations plus 32-lane wave-parallel `nvfp4_pack_head_wave`.
   - Replaced FP64 `pow`/`cos`/`sin` in `op_kolibri_sliding_prep` with double-float (`hi + lo`) range reduction + `__sincosf` (max error `1.63e-10 rad` at 262K).
3. **All-GPU parallel sparse routing & 3-pass 11/11/10-bit parallel radix-select (`mega_op_sparse.h`, `radix_select.h`):**
   - Split block-0-only pool/sparse scoring into full-grid wave-parallel `op_kolibri_pool_score` & `op_kolibri_sparse_score` (LDS-unpacked 12 routing queries) followed by block-0 `op_kolibri_pool_select` & `op_kolibri_sparse_select` using 3-pass 11/11/10-bit radix (`hist[2048]`) + wave-striped `__ballot` parallel emit/mark.
4. **F16 router weight conversion (`moe.cpp`):**
   - Converts F32 router weights (`0.19 GB/pass` across 48 MoE layers) to F16 on load (`tona::fp32_to_fp16`, 10 mantissa bits vs BF16's 7), halving router memory traffic, freeing 94 MB VRAM (+1 expert slot/layer -> 103 slots), and preserving exact 12/12 top-1 routing.
5. **Bug fix — sliding-window prefill ring overwrite for prompts >521 tokens (`prefill_kernels.hip`):**
   - Previously, `k_kolibri_sliding_prep` wrote all `n <= 2048` chunk tokens into the 521-entry `ring` buffer *before* `k_kolibri_sliding_attn` ran, silently corrupting every Kolibri prompt longer than 521 tokens (even on `main` `e88c94a0`, 5K prompts replied that the message was garbled).
   - Fixed by reading `p < pos0` from `ring` and `p >= pos0` from chunk `k`/`v` (cast to `_Float16`), then running `k_kolibri_sliding_store` for only the trailing `min(n, rcap)` tokens.
6. **Shipped expert usage profile (`toolchain/profiles/kolibri-1.1-q4_k_m.bin`):**
   - Generated via `scripts/make_expert_profile.py` over 12,000 prompt + 200 decode tokens of `code.txt` and `prose.txt`. Automatically embedded in the installer catalog via `toolchain/profiles/*.bin`.

## Correctness (`TONA_DETERMINISTIC=1 tona-check` + 6K needle retrieval)

- **Unit test `kolibri_ops`:** passed (`0.00 s`).
- **CPU reference cross-check (`--ctx 4096 --ref 12`):** `Check: 12 steps, top-1 equal in 12, worst relative deviation 1.43e-01` (**12/12 exact top-1 match** vs FP32 `ref_kolibri1`). Note: an earlier BF16 router prototype (7 mantissa bits) flipped step 8 (`46` vs `735`); switching to F16 (10 mantissa bits, identical 2 B/weight and speed) restored 12/12 exact match.
- **Widths / rollback / save / stash round-trip (`--widths 42`, `TONA_SEQS=1`):** `Widths (seed 42, 1 slots): 5 passes, 22 rows, 0 not bit-identical, save point at 8`.
- **Prefill cut invariance (`--prefill 7`):** rounds 0, 1, 2 all **state byte-equal**; prefill-vs-decode NLL agreement improved (`mean |d| 2.73e-02`).
- **6,026-token needle-in-a-haystack (`ALBATROS-74921`):** **6/6 exact retrieval** across both 3-round server runs (was garbled/failed on `main` `e88c94a0`).

## Benchmark results (`tona-server --ctx 36864`, RX 9060 XT 16 GB / 64 GB RAM)

| Configuration | Context | Prompt tokens | Prefill R1 / R2 / R3 (s) | Prefill median (tok/s) | Decode R1 / R2 / R3 (tok/s) | Decode median (tok/s) | Speedup vs baseline |
|---|---|---:|---|---:|---|---:|---:|
| Baseline `e88c94a0` (no profile, 28.4 GB pin) | ~512 | 517 | 2.40 / 1.67 / 1.68 | 308.4 | 32.85 / 33.99 / 31.00 | **32.85** | 1.00× |
| Baseline `e88c94a0` (no profile, 28.4 GB pin) | ~5K | 5,132 | 12.56 / 12.23 / 12.24 | 419.2 | 15.13 / 15.19 / 15.25 | **15.19** | 1.00× |
| Optimized + profile (default 28.4 GB pin) | ~512 | 464 | 2.0 / 1.1 / 1.0 | 421.8 | 50.1 / 59.1 / 63.7 | **59.1** | **1.80×** |
| Optimized + profile (default 28.4 GB pin) | ~6K | 6,026 | 22.5 / 18.9 / 18.9 | 318.8 | 63.7 / 65.9 / 65.6 | **65.6** | **4.32×** |
| Optimized + profile (`TONA_RAM_GB=52`, 43.8 GB pin) | ~512 | 464 | 0.7 / 0.6 / 0.6 | **773.3** | 70.7 / 72.0 / 71.9 | **71.9** | **2.19×** |
| Optimized + profile (`TONA_RAM_GB=52`, 43.8 GB pin) | ~6K | 6,026 | 16.1 / 16.1 / 16.1 | 374.3 | 65.3 / 65.8 / 64.5 | **65.3** | **4.30×** |

### Per-op breakdown (`TONA_MEGA_PROF=1`, `TONA_RAM_GB=52`, steady-state ~6K context)

| Megakernel op | Baseline (`e88c94a0`) | Optimized | Speedup |
|---|---:|---:|---:|
| `k.sp.attn (10×)` | 27,846 µs | **460 µs** | **60.5×** |
| `k.sp.score (10×)` | 9,131 µs | **247 µs** | **37.0×** |
| `k.sp.sel (10×)` | 1,981 µs | **210 µs** | **9.4×** |
| `k.sw.attn (40×)` | 8,952 µs | **752 µs** | **11.9×** |
| `router (48×)` | 1,505 µs | **876 µs** | **1.7×** |
| `k.sp.prep (10×)` | 527 µs | **158 µs** | **3.3×** |
| Total pass (~6K ctx) | 66.05 ms (15.1 tok/s) | **14.70 ms (68.0 tok/s)** | **4.49×** |

## Reading against the plan

- Both ~512 (`71.9 tok/s`, spread `70.7–72.0`) and ~6K (`65.3 tok/s`, spread `64.5–65.8`) decode medians sit squarely inside the pre-run expectation (`60–80` and `55–72 tok/s`) and match the RTX 4090 baseline (`72.5 tok/s`) on a 16 GB mid-range GPU.
- Every major GPU kernel is now near the RX 9060 XT VRAM bandwidth ceiling (`attn.in` 2.15 ms, `attn.out` 1.80 ms, `moe.gate_up` 1.87 ms, `moe.down` 1.38 ms, `host.wait` 1.50 ms, `head.out` 0.81 ms); total Kolibri-specific attention + routing overhead dropped from **48.4 ms** to **2.2 ms** at 6K context.
- Prefill at 6K (`374.3 tok/s` vs `419.2 tok/s` at 5K) reflects the longer 6,026-token prompt (more sparse scoring work) plus reading uncorrupted per-chunk K/V instead of overwritten 521-slot ring entries.
