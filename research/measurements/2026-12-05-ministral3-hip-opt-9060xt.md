# Ministral 3 14B Instruct (`Q4_K_M`) — HIP Decode & WMMA FlashAttention-2 Prefill Optimization on RX 9060 XT (2026-12-05)

## Plan (written before the runs)

**Question.** How much faster does `Ministral-3-14B-Instruct-2512-Q4_K_M.gguf` (8.24 GB, 7.67 GiB weights, 40 dense layers, GQA 32 Q / 8 KV heads, `head_dim=128`) run on the RX 9060 XT 16 GB (`gfx1200`, 320 GB/s VRAM) when we replace the baseline 723-launch per-token ungraphed decode loop and untiled causal prefill attention with:
1. **HIP Graph capture** for single-token decode (`graph_exec_[2]` for `splits=1` when `pos < 256` and `splits=32` when `pos >= 256`, reading a device-side `pos_dev_` scalar updated via pinned async H2D copy; toggle `TONA_M3_NO_GRAPH=1`).
2. **Fused decode kernels:** `k_m3_rmsnorm_q8` (optional residual add + RMSNorm + Q8_0 quantization in one pass), `k_m3_swiglu_q8` (decode SiLU*up + Q8_0 quantization), and `k_m3_swiglu_gu_wide` (prefill SwiGLU on interleaved `[gate | up]` output).
3. **Contiguous weight packing:** `Q+K+V` (or `Q+K`) and `gate+up` uploaded contiguously when types match, merging 3 QKV matvecs into 1 and 2 gate/up matvecs (and prefill `gemm_q`) into 1.
4. **1-wave GQA-4 vectorized FlashDecoding (`k_m3_attn_decode_hd128_s1` + `s2`):** 1 wave per KV head serving all 4 GQA query heads simultaneously (`float4` / `ushort4` loads, 4x KV prefetch in flight per lane, `kM3AttnSplits = 32`, zero `__syncthreads()` in the KV loop, fused in-register Q8_0 quantization of attention output).
5. **WMMA FlashAttention-2 prefill (`k_m3_attn_prefill_wmma`):** reuses `backends/hip/kernels/fattn_wave.h` (16 waves/block, `CCB = 64` FP16 K/V staged directly into LDS, RDNA4 `wmma_f16_w32` tensor cores, heaviest causal tiles scheduled first) + `kM3PrefillChunk = 512`.

**Decision.** Verify oracle-matching correctness (`TONA_DETERMINISTIC=1 tona-check --ref 6 --widths 42 --prefill 7` + `test_ministral3`) and measure 3-round quiet A/B speed against the `origin/main` baseline (`research/measurements/2026-12-03-ministral3-hip.md`: `31.23 tok/s` decode / `~801 tok/s` prefill at ~561p; `20.75 tok/s` decode / `~149 tok/s` prefill at ~4462p) plus an ablation of HIP Graph (`TONA_M3_NO_GRAPH=1` vs default) and a ~9.6K long-context check.

**Scope and size of the run.**
- Part 1 (Correctness, ~30 s):
  - `test_ministral3` unit test.
  - `TONA_DETERMINISTIC=1 tona-check work/models/ministral-3-14b-instruct-2512-q4_k_m.gguf "The capital of France is" --ctx 4096 --ref 6 --widths 42 --prefill 7`.
  - `TONA_DETERMINISTIC=1 tona-check ... --ctx 4096 --ref 0 --prefill 7 -n 8` on a 48-token prompt exercising `run_wide` (`k_m3_attn_prefill_wmma`).
- Part 2 (Speed A/B, 3 fresh rounds each, ~2 min total):
  - `tona-server --backend hip-gfx1200 --ctx 16384` measuring exact prefill (`prompt_n / prompt_ms`) and decode (`predicted_per_second`, `max_tokens = 128`, `temperature = 0.0`, unique nonce per round to prevent prefix-cache reuse) at `p~645`, `p~5196`, and `p~9583` for `TONA_M3_NO_GRAPH=1` and full HIP Graph.
  - Arithmetic: 3 rounds per prompt length resolve a >= 2 % shift at < 1 % run-to-run CV in ~2 min total.

**Expectation (with tolerance, source).**
- Theoretical decode ceiling on RX 9060 XT (320 GB/s): `38.4 tok/s` at `p~645` (8.34 GB/tok), `35.1 tok/s` at `p~5196` (9.10 GB/tok), `32.5 tok/s` at `p~9583` (9.85 GB/tok).
- Expected `p~645`: decode **34 to 38 tok/s**, prefill **1,200 to 2,000 tok/s**.
- Expected `p~5196`: decode **28 to 34 tok/s**, prefill **1,000 to 1,800 tok/s**.
- Expected `p~9583`: decode **26 to 31 tok/s**, prefill **1,000 to 1,800 tok/s**.

**Active tooling.**
- Timed runs: `TONA_DIAG` unset, `TONA_DETERMINISTIC` unset, no profiler, `ROCR_VISIBLE_DEVICES=0`.
- `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` immediately before and after each timed block.

## Test conditions

From `python3 tools/hw_report.py` and `python3 tools/quiet_check.py`:
- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Radeon RX 9060 XT, `gfx1200`, 15.9 GiB VRAM, 1.60 to 1.62 GiB held by others before and after the runs, 0 % busy before the runs
- GPU (integrated): AMD 1002:13c0, `gfx1036`, 2.0 GiB VRAM, 0.02 GiB held by others, 0 % busy (unused)
- RAM: 60.5 GiB, 51.0 GiB available before the runs
- OS: Fedora Linux 44 (Workstation Edition), kernel `7.3.4-200.fc44.x86_64` (`x86_64`)
- Driver and toolkit: `rocm 10.1.0`
- CPU use by other programs over 0.5 s: 0.1 % of all threads
- Quiet check before v2 (2026-12-05 03:48:53): warning (1.60 GiB VRAM held by others; load 0.34)
- Quiet check after v2 (2026-12-05 03:50:42): warning (1.62 GiB VRAM held by others)
- Server footprint (`--ctx 16384`): loaded in 0.3 s, VRAM 10.70 GB (100 % VRAM resident, 0.0 GB pinned RAM).

## Results

### 1. Correctness (`TONA_DETERMINISTIC=1`)

- `test_ministral3`: **ok**.
- `tona-check "The capital of France is" --ctx 4096 --ref 6 --widths 42 --prefill 7`:
  - **CPU oracle vs HIP (`--ref 6`):** 6/6 top-1 identical, worst relative deviation `5.12e-02`.
  - **Widths / rollback / save (`--widths 42`):** 4 passes, 20 rows, **0 not bit-identical**.
  - **Cut invariance (`--prefill 7`):** rounds 0, 1, 2 all **state byte-equal**.
  - **Prefill vs decode:** 8 tokens prefilled, mean `-log p` `3.09383` vs `3.09383`, `mean |d| = 4.22e-08`, `max |d nll| = 1.19e-07`, 0 tokens over `0.01`, followed by 5 decode steps with **5/5 top-1 equal** and **worst relative deviation `0.00e+00`**.
- 48-token prompt (`--ref 0 --prefill 7 -n 8`, exercising `run_wide` + `k_m3_attn_prefill_wmma`):
  - **Prefill vs decode:** 37 tokens prefilled, mean `-log p` `4.08044` vs `4.09140`, followed by 19 decode steps with **19/19 top-1 equal** (`worst relative deviation 2.24e-02`); cut invariance **state byte-equal** when both cut halves use `run_wide`.

### 2. Speed comparison (RX 9060 XT, 3 fresh rounds each)

Baseline (`origin/main`, `research/measurements/2026-12-03-ministral3-hip.md`) vs Iteration 1 (scalar tiled LDS FA2 + `splits=16` + `chunk=256`) vs final Iteration 2 (WMMA FA2 + 4x prefetched `splits=32` FlashDecoding + `chunk=512` + HIP Graph):

| Prompt length | Arm | Prefill median (min–max) | Prefill vs `main` | Decode median (min–max) | Decode vs `main` | % of 320 GB/s roof |
|---|---|---:|---:|---:|---:|---:|
| `p~561` | `origin/main` baseline | ~801 tok/s | 1.00x | 31.23 (30.98–31.33) tok/s | 1.00x | 81.3 % |
| `p~645` | Iter 1 (scalar FA2 + graph) | 1,076.2 (974.2–1,077.2) tok/s | 1.34x | 34.36 (33.99–34.45) tok/s | +10.0 % | 89.5 % |
| `p~645` | Iter 2 (`TONA_M3_NO_GRAPH=1`) | 1,459.5 (1,249.6–1,462.5) tok/s | 1.82x | 34.03 (33.77–34.18) tok/s | +9.0 % | 88.6 % |
| `p~645` | **Iter 2 (full HIP Graph)** | **1,449.9 (995.0–1,454.3) tok/s** | **1.81x** | **34.39 (34.21–34.43) tok/s** | **+10.1 %** | **89.6 %** |
| `p~4462` | `origin/main` baseline | ~149 tok/s (29.9 s) | 1.00x | 20.75 (20.34–20.80) tok/s | 1.00x | 59.1 % |
| `p~5196` | Iter 1 (scalar FA2 + graph) | 399.8 (396.6–401.1) tok/s | 2.68x | 30.14 (30.13–30.14) tok/s | +45.3 % | 85.9 % |
| `p~5196` | Iter 2 (`TONA_M3_NO_GRAPH=1`) | 1,571.1 (1,550.6–1,622.0) tok/s | 10.54x | 31.44 (31.43–31.44) tok/s | +51.5 % | 89.6 % |
| `p~5196` | **Iter 2 (full HIP Graph)** | **1,577.2 (1,545.4–1,616.7) tok/s** | **10.58x** | **31.62 (31.62–31.64) tok/s** | **+52.4 %** | **90.1 %** |
| `p~9583` | Iter 1 (scalar FA2 + graph) | 238.7 (238.6–240.4) tok/s | — | 27.03 (27.02–27.03) tok/s | — | 83.2 % |
| `p~9583` | Iter 2 (`TONA_M3_NO_GRAPH=1`) | 1,495.8 (1,493.1–1,542.4) tok/s | — | 29.37 (29.37–29.39) tok/s | — | 90.4 % |
| `p~9583` | **Iter 2 (full HIP Graph)** | **1,503.9 (1,500.4–1,547.4) tok/s** | — | **29.56 (29.56–29.57) tok/s** | — | **91.0 %** |

*(Note: round 1 at `p~645` includes one-time ROCm JIT/graph warmup; warm rounds 2–3 are `1,449.9–1,454.3 tok/s` prefill and `34.39–34.43 tok/s` decode.)*

## Reading against the plan

- **Iteration 1 finding (`400 tok/s` at `5.2K`, `239 tok/s` at `9.6K`):** Scalar tiled LDS attention fell well below the `1,000–1,800 tok/s` prefill expectation because it executed 4 serial `wave_sum` + `expf` passes per KV token instead of RDNA4 FP16 WMMA. Replacing it with `k_m3_attn_prefill_wmma` (reusing `fattn_wave.h` tensor cores directly on FP16 KV) and `kM3PrefillChunk = 512` lifted prefill **3.94x** at `5.2K` (**10.58x vs `origin/main`**, cutting 5.2K prompt time from ~30 s to **3.29 s**) and **6.30x** at `9.6K` (**1,503.9 tok/s**, flat across context length!).
- **Decode reaches 89.6–91.0 % of RX 9060 XT's 320 GB/s VRAM bandwidth ceiling across all tested contexts:** **34.39 tok/s** at `p~645` (+10.1 %), **31.62 tok/s** at `p~5196` (**+52.4 %** vs `20.75 tok/s` baseline), and **29.56 tok/s** at `p~9583`, with HIP Graph adding a clean, non-overlapping +0.2 to +0.4 tok/s over `TONA_M3_NO_GRAPH=1` across every context length.
