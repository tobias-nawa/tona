# 2026-12-05: HIP Roofline Wave A (Ministral 3 Decode/Prefill + Bolt Prefill, RX 9060 XT)

## Plan

- **Scope:** Compare `perf/hip-prefill-all-models` (`e1b8c150`, PR #435) against Wave A (`perf/hip-roofline-wave-a`) on AMD Radeon RX 9060 XT (`gfx1200`), 3 interleaved server rounds (`BASE/NEW`, `NEW/BASE`, `BASE/NEW`) per workload.
  - **Ministral 3 14B (`Q4_K_M`):** GQA-4 tiled Wave32 Split-K FlashDecoding (`k_m3_attn_decode_gqa_s1`, 8 KB LDS, 128-bit loads), fused `add_rmsnorm_q8` / `swiglu_q8` / `attn_s2_q8`, single-token `hipGraph` capture with device `pos_dev_` and pinned H2D/D2H, dynamic `prefill_chunk_ = 2048`, and batched `K+V` `gemm_fp8`.
  - **Nemotron 3.5 Bolt 74B:** `moe_experts_layered_ungated` (fixing skipped layered path when `gate_exps == nullptr`), FP8 output projections (`ssm_out`, `lat_up`, `attn.o` under `TONA_BOLT_OUT_FP8=1`), and single-pass `float4` `k_mamba_norm`.
  - **Evaluated and dropped (recorded below):** dedicated `k_gemm_q6k` on Ornith/Coder, 2-token shared-KV `k_attn_wmma2_pair_wide` (`G=12`) on Coder, and `TONA_PREFILL_FP8=1` on Ornith.
- **Size:** 3 interleaved rounds per model (~6 min total GPU time) decides gains > 2 % cleanly given < 1 % round-to-round spread.
- **Expectation:** Ministral 3 decode @ 4K–7K +40–75 % (reaching ~90 %+ of 315 GB/s DRAM ceiling), Ministral 3 prefill +10–15 %, Bolt 4K prefill +8–15 %; Rule 3 4K NLL upper 95 % CI < 0.01 nats.
- **Active tooling:** default `tona-server` / `tona-logits-dump` (`TONA_GPU_ARCH=gfx1200`), zero extra debug env vars.

## Test conditions

```text
- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.33-1.39 GiB held by others before runs, 0 % busy
- RAM: 60.5 GiB, 46.8-50 GiB available
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: rocm 10.1.0 (TONA_GPU_ARCH=gfx1200)
- Quiet check before Block 1 (2026-12-05 13:31:00): warning (1.36 GiB VRAM held by others)
- Quiet check before Block 2 (2026-12-05 13:43:25): warning (1.34 GiB VRAM, 1 swap page/s)
- Quiet check after  Block 2 (2026-12-05 13:45:19): warning (1.33 GiB VRAM, lagging load 8.17)
```

## Correctness

- **GPU unit tests:** `test_gpu_bolt_quant`, `test_gpu_inkling_quant`, `test_gpu_mamba`, `test_gpu_attn_wmma`, `test_gpu_fattn` all PASS.
- **Ministral 3 decode exactness:**
  - `GQA` vs `GQA + hipGraph` (pure decode 80 tok, last 16 logits): `16/16` top-1 equal, `max_abs = 0.0000e+00` (bit-exact).
  - `BASE` vs `NEW (GQA + hipGraph)` @ 4,096 ctx (64 decode tok): `64/64` top-1 equal.
- **Rule 3 4K NLL (4,095 tokens, 64-token block bootstrap, upper 95 % CI < 0.01 nats):**
  - Ministral 3 Wave A vs control: `+0.0025 [-0.0003, +0.0053]` — **PASS**.
  - Bolt 74B `TONA_BOLT_OUT_FP8=1` (`ssm_out` + `lat_up` + `attn.o`) vs control: `+0.0010 [-0.0022, +0.0043]` — **PASS**.
  - Ornith 1.5 `TONA_PREFILL_FP8=1` vs baseline: `+0.0185 [+0.0101, +0.0263]` — **FAIL** (kept off).

## Results (3 interleaved rounds, median)

| Workload | Before (`e1b8c150`) | After (Wave A) | Delta | Per-round (After) |
|---|---:|---:|---:|---|
| Ministral 3 decode @ 459 ctx (128t) | `31.89 tok/s` | **`34.59 tok/s`** | **+8.5 %** | `34.59, 34.48, 34.61` |
| Ministral 3 decode @ 3,521 ctx (128t) | `23.19 tok/s` | **`32.78 tok/s`** | **+41.3 %** | `32.77, 32.79, 32.78` |
| Ministral 3 decode @ 4,776 ctx (128t) | `20.72 tok/s` | **`31.99 tok/s`** | **+54.4 %** | `31.69, 32.05, 31.99` |
| Ministral 3 decode @ 6,922 ctx (64t) | `17.74 tok/s` | **`31.18 tok/s`** | **+75.7 %** | `31.18, 31.19, 31.18` |
| Ministral 3 prefill @ 3,521 tok (code) | `2,116.8 tok/s` | **`2,450.6 tok/s`** | **+15.8 %** | `2452.7, 2450.6, 2437.0` |
| Ministral 3 prefill @ 4,776 tok (prose) | `2,134.4 tok/s` | **`2,377.7 tok/s`** | **+11.4 %** | `2379.0, 2375.9, 2377.7` |
| Ministral 3 prefill @ 6,922 tok (code) | `2,050.6 tok/s` | **`2,300.7 tok/s`** | **+12.2 %** | `2300.7, 2304.3, 2279.0` |
| Bolt 74B prefill @ 3,534 tok | `2,075.8 tok/s` | **`2,287.4 tok/s`** | **+10.2 %** | `2287.4, 2307.4, 2259.6` |
| Bolt 74B prefill @ 3,992 tok | `2,111.3 tok/s` | **`2,309.8 tok/s`** | **+9.4 %** | `2309.8, 2316.5, 2289.0` |

## Dropped trials (Rule 2 drop records)

1. **`k_gemm_q6k` (dedicated Q6_K GEMM):** Not taken because Ornith 13.3K prefill measured `-0.2 %` (`5,148.9 -> 5,137.7 tok/s`) initially; cause measured via `llvm-readobj --notes`: `scratch = 16 B` from live `Q6kRaw raw_n` (12 VGPRs) + `qh_all[8]`; tried eliminating `raw_n` and `qh_all[8]` (result: still `scratch = 16 B`, Ornith 13.3K `4,965.6 -> 4,969.4 tok/s`, `+0.08 %` within noise — `k_gemm_q2_swiz<14>` already runs `2 WG/CU` with 0 B LDS tables); searched on 2026-12-05 (topics: quantization, amd-rocm, window 2025-12-05..2026-12-05): no faster zero-spill register schedule without reducing `TT`.
2. **`k_attn_wmma2_pair_wide` (`8 < G <= 16` paired QSA on Coder `G=12`):** Not taken because Coder 16K prefill measured `-0.6 %` (`2,393.7 -> 2,380.0 tok/s`, 4K `+1.5 %` noisy); cause measured via `llvm-readobj --notes`: `lds = 35,616 B > 32,768 B` and `194 VGPR` vs `k_attn_wmma2<2>` (`31,104 B`, `143 VGPR`), dropping from `2 WG/CU` to `1 WG/CU` while `G=12` already fills 75 % of a 16-row WMMA tile; tried keeping `part` shared across both tokens (still > 32 KB because `KV` alone is `20,480 B` + `part` `9,216 B` + `ublk` `2,048 B`); searched on 2026-12-05 (topics: amd-rocm, FlashAttention): union-paired attention only wins when `G <= 8` packs two tokens into a single 16-row WMMA tile.
3. **Ornith `TONA_PREFILL_FP8=1`:** Not taken because 4K Rule 3 NLL measured `+0.0185 [+0.0101, +0.0263]` nats (exceeds the `0.01` upper 95 % CI gate).
