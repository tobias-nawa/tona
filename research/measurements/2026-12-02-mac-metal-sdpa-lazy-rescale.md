# Mac: Metal decode SDPA lazy max-rescale, `fast::exp2`, and `BK=4` blocking (`TONA_METAL_ATTN_LAZY`)

In the FP16 KV roofline check (`2026-12-02-mac-metal-fp16-kv.md`), `attend_gpart_f16` took `19.29 ms` at Ornith 64K
`B=1` (10 attention layers, 1.34 GB of KV reads = `3.35 ms` at 400 GB/s) and `54.8–64.1 ms` at Bolt 64K `B=4`. Because
`tona.metallib` compiles with `-fno-fast-math`, `exp()` in Metal expands to a software polynomial invoked twice per
cell (`exp(m - mn)` and `exp(s - mn)`), while unconditionally rescaling `a0`/`a1`/`l` on >99.9 % of cells where
`s <= m`.

`TONA_METAL_ATTN_LAZY=1` (default on; `0` falls back to `_legacy` for same-build A/B and Rule 3) optimizes
`attend_gpart` (`B=1`) and `attend_gpart_m` (`B=2..4`) in `engine/backends/metal/kernels/attend_group.metal` for both
f32 and FP16 KV caches with four techniques:

1. **4-cell K/V blocking (`BK=4`)**: compute 4 dot-product scores per token before a single block-level max update,
   amortizing the running-max rescale by 4× and exposing K/V load-to-use latency.
2. **Lazy max-rescaling**: rescale `l`, `a0`, `a1` only when the block maximum `mb > m` (`if (mb > st.m)`), matching
   FlashAttention-2's deferred rescaling without changing output algebra.
3. **Hardware `fast::exp2` in log2 space**: pre-scale `q` by `scale * log2(e)` once before the loop, replace software
   `exp(x)` with Apple GPU's single-cycle hardware `fast::exp2(x)` SFU instruction, and convert the partition maximum
   back via `m *= ln(2)` once at partition store so `attend_gjoin` is completely unchanged.
4. **Compile-time `TWO` specialization, low register pressure, and aligned causal tail (`attend_tail_bk4`)**:
   specialize `attend_gpart` on `bool TWO` (`hd=256` vs `hd=128`, matching `attend_gpart_m`), compute row offsets
   directly from `constant AttnGParams& P` (avoiding a live 64-bit `ulong stride` register that crossed an Apple GPU
   occupancy cliff and cost +4.3 ms on Ornith 64K `B=1` f32), and ensure every full aligned 4-cell block
   `[c0 + 4j, c0 + 4j + 4)` strictly inside `min(n0 + b, c0 + ps)` executes identical `BK=4` arithmetic in `B=1` and
   `B=2..4`, while the remaining `0..3` cells run the exact same 1-cell `attend_step_lazy_v` — preserving 100 % width
   bit-identity (`TONA_DETERMINISTIC=1`).

The Coder (`engine/gpu/` / `qwen4exp`) path is untouched.

## Prior art

Change type: `backend`

- Backend page: `docs/backends/metal.md`.
- **Tri Dao (2023), FlashAttention-2** (arXiv:2307.08691, Section 3.1): online softmax in blocks with deferred
  running-max rescaling and `exp2` in log2 space (`q * scale * log2(e)`) to use GPU hardware `EX2` / `exp2` units.
- **llama.cpp Metal FlashAttention** ([ggml-org/llama.cpp#6684](https://github.com/ggml-org/llama.cpp/pull/6684),
  status: merged): Apple silicon Metal decode/prefill attention using `fast::exp2` with pre-scaled `log2(e)` queries
  and multi-cell K/V tiling under `-fno-fast-math`.
- **Tona gfx1200 round-2 prefill attention** (`research/measurements/2026-11-19-prefill-attention.md`): prior Tona
  measurement confirming `exp2` / `log2(e)` scaling and blocked softmax rescaling eliminate the transcendental ALU
  bottleneck in attention kernels.

Search: tools/papers/scan.py topics v1; topics: metal-backend, attention; terms: "FlashAttention-2", "fast::exp2",
"lazy rescale", "Metal SDPA"; window: 2025-12-02..2026-12-02 (12 months); sources: arXiv, GitHub PRs, research/.

## Plan (written before the speed A/B run)

### 1. GPU ablation, audit, and correctness (completed)

- **Scope**:
  - 64K GPU ablation on Apple M1 Max comparing `legacy` → `M1` (lazy `exp`) → `M2` (lazy `fast::exp2`) → `M3` (`BK=4`
    + lazy `fast::exp2`) across Ornith/Bolt f32/FP16 `B=1/2/4`.
  - `test_metal_fp16_audit --bench`: bitwise width-identity (`B=1` vs `B=2/3/4`, `memcmp == 0`) across `n0 = 27, 31,
    33, 73` (covering `BK=4` and part-boundary crossings) on both f32 and FP16, accuracy `< 1e-6` vs `_legacy`, FP16 vs
    widened f32 bit-identity, and GPU kernel timing (`GPUEndTime - GPUStartTime`, median of 20 runs after 5 warmup)
    across all attention layers at 16K and 64K.
  - `TONA_DETERMINISTIC=1 tona-check` (`TONA_METAL_ATTN_LAZY=1`, both `TONA_METAL_KV_FP16=0` and `=1`) on mini and real
    Ornith and Bolt: oracle, `--widths 7` (1 and 2 slots), `--prefill 7`, and Ornith `--mtp embedded --golden` against
    a `TONA_METAL_ATTN_LAZY=0` dump.
- **Expectation**: 0 width bit-diffs across all tests and models; kernel `max |d| < 1e-6` vs `_legacy`; GPU attention
  time cut by 23–70 % across 16K and 64K.

### 2. Rule-3 decode quality (`TONA_METAL_ATTN_LAZY=0` vs `=1`, completed)

- **Scope**: since `attend_gpart` is decode-only (prefill kernels are unchanged), `tona-width-nll --same-width -w 8
  -p 2048 -n 2048 --ctx 4608 --seq` sequentially, A = `TONA_METAL_ATTN_LAZY=0`, B = `TONA_METAL_ATTN_LAZY=1`,
  `TONA_DETERMINISTIC=1`, `TONA_METAL_KV_FP16=0`, on real Ornith 35B and real Bolt 74B over `work/quality/code.txt` and
  `work/quality/shell.txt` (2,048 teacher-forced decode tokens at 2K–4K depth, scored with `scripts/nll-compare.py`,
  block bootstrap 64 blocks, 4,000 draws, seed 1).
- **Threshold**: upper end of 95 % CI `< 0.005` nats = pass; mean `>= 0.005` = fail; else undecided.
- **Expectation**: mean Δ(−log p) within `±0.0005` nats (all 4 pass), KL `< 0.0002`, top-1 `>= 99.8 %`.

### 3. Same-build speed A/B (`TONA_METAL_ATTN_LAZY=0` vs `=1`)

- **Scope**: same build (`work/build/sdpa-lazy` on `mac/metal-sdpa-lazy-rescale`), alternating arm order per point,
  `hw_report.py` and `quiet_check.py` before and after, `ab_load` (`"top"` stripped) beside every server start:
  1. **Direct `tona-bench -b 1` A/B** (single-token decode `B=1`):
     - Ornith 16K (`-d 32 -r 3`), both f32 (`kv=0`) and FP16 (`kv=1`).
     - Bolt 16K (`-d 32 -r 3`), both f32 (`kv=0`) and FP16 (`kv=1`).
     - Ornith 64K (`-d 32 -r 1`), default f32 (`kv=0`).
     Expected duration ~33 min.
  2. **Speculative `tona-server` A/B** (`--ctx 65536`, greedy C++ code summary, 1 prefill + 3 reuse rounds × 256 decode
     tokens, alternating arm order):
     - Ornith 35B (embedded MTP): f32 KV at 15K and 62K; FP16 KV at 62K.
     - Bolt 74B (`--dflash` LiLiCorr): f32 KV at 15K and 62K; FP16 KV at 62K.
     Expected duration ~65 min.
- **Expectation** (derived from the final GPU microbench in section 1):
  - **`tona-bench -b 1` decode**:
    - Ornith 16K: f32 `+4 %` to `+8 %` (`−1.8 ms/pass`), FP16 `+5 %` to `+9 %` (`−2.1 ms/pass`).
    - Bolt 16K: f32 `+2 %` to `+5 %` (`−1.9 ms/pass`), FP16 `+3 %` to `+6 %` (`−2.4 ms/pass`).
    - Ornith 64K (f32): **`+12 %` to `+20 %`** (`−7.5 ms/pass` on ~47 ms/pass → ~40 ms/pass, ~24–25 tok/s).
    - Prefill unchanged within `±1.5 %`.
  - **Speculative `tona-server` decode** (verify passes are `B=4..5` on Ornith = 2× `m2` + 1× `B=1`, saving ~38 ms/pass
    at 62K; and `B=8` on Bolt = 2× `m4`, saving ~88 ms/pass at 62K):
    - Ornith 15K MTP (f32): `+8 %` to `+15 %`.
    - Ornith 62K MTP (f32 & FP16): **`+28 %` to `+45 %`** (`ms/pass` `−22 %` to `−31 %`), acceptance unchanged (`±2 %`).
    - Bolt 15K LiLiCorr (f32): `+6 %` to `+13 %`.
    - Bolt 62K LiLiCorr (f32 & FP16): **`+35 %` to `+50 %`** (`ms/pass` `−26 %` to `−34 %`), acceptance unchanged (`±2 %`).
  - **Decision rule**: any decode regression `> 1.0 %`, any Rule-3 failure, or any width bit-diff is a finding.
- **Active tooling**: `TONA_DETERMINISTIC=1` in sections 1 and 2 only; `TONA_METAL_ATTN_LAZY=0/1` and
  `TONA_METAL_KV_FP16=0/1` per arm; no profiler; `HOME` and `TMPDIR` under `work/tmp/a3-home`; `hw_report.py` and
  `quiet_check.py` before and after.

## Results (2026-12-02)

Logs: `2026-12-02-mac-metal-sdpa-lazy-rescale-logs/` (`quality/`, `speed/`).

### 1. GPU ablation, audit, and correctness

- **64K GPU ablation (Apple M1 Max, all attention layers per pass, random Q/K/V):**
  - Ornith 64K f32 `B=1` (10L): legacy `22.23 ms` → M1 (lazy `exp`) `18.07 ms` (−18.7 %) → M2 (lazy `fast::exp2`)
    `14.76 ms` (−33.6 %) → **M3 (`BK=4` + lazy `fast::exp2`) `13.08 ms` (−41.2 %, 1.70×, `max |d| = 2.4e-9`)**.
  - Ornith 64K FP16 `B=1` (10L): legacy `21.17 ms` → M1 `16.43 ms` (−22.4 %) → M2 `13.99 ms` (−33.9 %) → **M3 `11.13 ms`
    (−47.4 %, 1.90×, `max |d| = 3.0e-9`)**.
  - Ornith 64K FP16 `B=2` (10L): legacy `33.75 ms` → M1 `26.17 ms` (−22.5 %) → M2 `19.48 ms` (−42.3 %) → **M3 `14.72 ms`
    (−56.4 %, 2.29×, `max |d| = 3.7e-9`)**.
  - Bolt 64K FP16 `B=1` (6L): legacy `23.46 ms` → M1 `15.44 ms` (−34.2 %) → M2 `11.53 ms` (−50.9 %) → **M3 `9.22 ms`
    (−60.7 %, 2.55×, `max |d| = 3.7e-9`)**.
  - Bolt 64K FP16 `B=4` (6L): legacy `62.38 ms` → M1 `46.50 ms` (−25.5 %) → M2 `26.08 ms` (−58.2 %) → **M3 `18.99 ms`
    (−69.6 %, 3.29×, `max |d| = 4.7e-9`)**.
  - Bolt 64K f32 `B=4` (6L): legacy `64.68 ms` → M1 `48.79 ms` (−24.6 %) → M2 `26.20 ms` (−59.5 %) → **M3 `19.71 ms`
    (−69.5 %, 3.28×, `max |d| = 5.1e-9`)**.

- **Register-pressure finding during implementation:** an initial refactor passed a precomputed `ulong stride` inside a
  struct to `attend_bk4`, which crossed an Apple GPU occupancy cliff on `hd=256` f32 `B=1` (`17.36 ms` vs `13.08 ms`,
  +4.3 ms slower) and caused an unexpected slowdown on an aborted early 64K `tona-bench` run. Computing
  `(ulong(c_blk + k) * P.nkv + kvh) * P.hd` directly from `constant AttnGParams& P` restored the full `13.08 ms`
  (`−36.4 %`) speed (also confirmed on 10 separate 2.68 GB KV buffers: `18.45 → 12.87 ms`, `−30.2 %`).

- **Final production `test_metal_fp16_audit --bench` (`metal_fp16_audit: ok`):**

| Kernel (all attention layers per pass) | f32 legacy (µs) | f32 lazy `BK=4` (µs) | f32 Δ | FP16 legacy (µs) | FP16 lazy `BK=4` (µs) | FP16 Δ | Combined f32→FP16+lazy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ornith 16K `B=1` (10L) | 7,803.2 | **6,009.3** | **−23.0 %** (1.30×) | 7,239.8 | **5,157.4** | **−28.8 %** (1.40×) | **−33.9 %** (1.51×) |
| Ornith 16K `B=2` (10L) | 9,448.3 | **6,033.0** | **−36.1 %** (1.57×) | 8,906.8 | **5,356.0** | **−39.9 %** (1.66×) | **−43.3 %** (1.76×) |
| Ornith 64K `B=1` (10L) | 20,558.0 | **13,084.0** | **−36.4 %** (1.57×) | 19,179.4 | **11,011.9** | **−42.6 %** (1.74×) | **−46.4 %** (1.87×) |
| Ornith 64K `B=2` (10L) | 35,748.8 | **16,298.5** | **−54.4 %** (2.19×) | 33,724.3 | **14,552.4** | **−56.8 %** (2.32×) | **−59.3 %** (2.46×) |
| Bolt 16K `B=1` (6L) | 6,274.4 | **4,406.9** | **−29.8 %** (1.42×) | 6,149.7 | **3,766.0** | **−38.8 %** (1.63×) | **−40.0 %** (1.67×) |
| Bolt 16K `B=4` (6L) | 13,789.1 | **5,592.3** | **−59.4 %** (2.47×) | 13,578.8 | **5,485.1** | **−59.6 %** (2.48×) | **−60.2 %** (2.51×) |
| Bolt 64K `B=1` (6L) | 18,982.5 | **12,985.2** | **−31.6 %** (1.46×) | 18,872.4 | **9,321.2** | **−50.6 %** (2.02×) | **−50.9 %** (2.04×) |
| Bolt 64K `B=4` (6L) | 64,425.9 | **19,518.9** | **−69.7 %** (3.30×) | 62,102.1 | **18,975.1** | **−69.4 %** (3.27×) | **−70.5 %** (3.39×) |

- **`tona-check` (`TONA_DETERMINISTIC=1`, `TONA_METAL_ATTN_LAZY=1`):**
  - All 16 checks passed (`0` width bit-diffs across mini & real Ornith and Bolt, 1-slot & 2-slot, both `kv=0` and
    `kv=1`; all prefill cuts byte-equal).
  - Real Ornith `kv=0`: prefill vs decode `27/27` top-1, worst rel dev `2.71e-6`; MTP vs `lazy=0` golden: **160/160
    top-1 equal**, median top-5 rel dev **`1.88e-7`**, worst `5.81e-7`.
  - Real Ornith `kv=1`: prefill vs decode `27/27` top-1, worst rel dev `8.55e-5`; MTP vs `lazy=0` golden: **160/160
    top-1 equal**, median top-5 rel dev `6.82e-5`, worst `3.61e-4`.
  - Real Bolt `kv=0`: prefill vs decode `27/27` top-1, worst rel dev **`7.03e-7`**.
  - Real Bolt `kv=1`: prefill vs decode `27/27` top-1, worst rel dev `2.96e-5`.

### 2. Rule-3 decode quality (`TONA_METAL_ATTN_LAZY=0` vs `=1`, 17:44 to 17:51)

2,048 teacher-forced decode tokens at 2K–4K depth (`tona-width-nll --same-width -w 8 -p 2048 -n 2048 --ctx 4608 --seq`,
`TONA_DETERMINISTIC=1`, `TONA_METAL_KV_FP16=0`):

| Model | Text | 2,048-tok decode, mean Δ(−log p) [95 % CI] | KL [95 % CI] | Top-1 | Spread | Verdict (`< 0.005`) |
|---|---|---:|---:|---:|---:|---|
| Ornith | code | **+0.0000 [−0.0003, +0.0003]** | 0.00005 [0.00003, 0.00009] | **99.85 %** | 0.0096 | **pass** |
| Ornith | shell | **+0.0004 [−0.0003, +0.0012]** | 0.00007 [0.00002, 0.00016] | **99.90 %** | 0.0120 | **pass** |
| Bolt | code | **−0.0000 [−0.0000, +0.0000]** | **0.00000** [0.00000, 0.00000] | **100.00 %** | 0.0000 | **pass** |
| Bolt | shell | **+0.0008 [−0.0001, +0.0018]** | 0.00018 [0.00012, 0.00025] | **99.85 %** | 0.0193 | **pass** |

Read against the plan: **4/4 pass cleanly** (every upper 95 % CI `<= +0.0018`, top-1 `99.85–100.00 %`).

### 3. Same-build speed A/B (`TONA_METAL_ATTN_LAZY=0` vs `=1`, 18:49 to 21:24)

Conditions (`speed/`): Apple M1 Max (10 cores / 10 threads, 32.0 GiB unified memory, macOS 27.0.1, kernel 27.0.0),
build `work/build/sdpa-lazy` on `7a3fbbf5` (dirty tree); before 18:49 load average `3.67 / 3.21 / 2.31`, other
programs `19.1 %` (`quiet_check.py`: warning, `17.4 %` CPU, load `3.67`); after 21:24 load average `3.65 / 12.66 /
8.77`, other programs `15.7 %` (`quiet_check.py`: warning, `12.7 %` CPU, load `3.65`). `ab_load` beside every server
start (`"top"` stripped in `speed/server_runs.jsonl`): `warning_share = 0.0`; our server held `95.5–99.2 %` GPU time
across all 8 runs. Note: the laptop ran on battery through `bolt-kv1-lazy0`, where low-battery throttling hit rounds
2–3 (`15.51 → 14.23 → 7.45 tok/s`) and macOS slept during `bolt-kv1-lazy1` round 0 prefill (`35.1 tok/s`); after
reconnecting AC power, `bolt-kv1-lazy1` decode rounds 1–3 ran cleanly unthrottled (`23.96–24.06 tok/s`).

#### 3a. Direct `tona-bench -b 1` A/B (single-token decode `B=1`)

16K: 1 warmup + 3 rounds (`-d 32 -r 3`); 64K: 1 warmup + 1 round (`-d 32 -r 1`); alternating arm order per point.

| Model | P | KV | Rate | Legacy (`lazy=0`), median [range] | Lazy `BK=4` (`lazy=1`), median [range] | Δ (`lazy=1` vs `=0`) | Plan |
|---|---|---|---|---:|---:|---:|---|
| Ornith | 16K | f32 | decode | 32.38 [32.31, 32.44] | **34.09** [33.60, 34.32] | **+5.3 %** | in plan (+4 to +8 %) |
| Ornith | 16K | f32 | prefill | 363.40 [363.37, 363.42] | 363.32 [363.10, 363.66] | 0.0 % | in plan (±1.5 %) |
| Ornith | 16K | FP16 | decode | 32.61 [32.59, 33.02] | **35.33** [35.23, 35.42] | **+8.3 %** | in plan (+5 to +9 %) |
| Ornith | 16K | FP16 | prefill | 364.62 [364.60, 364.63] | 364.66 [364.60, 364.66] | 0.0 % | in plan (±1.5 %) |
| Bolt | 16K | f32 | decode | 18.50 [18.50, 18.57] | **19.53** [19.47, 19.53] | **+5.6 %** | above (+2 to +5 %) |
| Bolt | 16K | f32 | prefill | 157.83 [157.81, 157.85] | 157.82 [157.82, 157.86] | 0.0 % | in plan (±1.5 %) |
| Bolt | 16K | FP16 | decode | 18.59 [18.54, 18.59] | **19.65** [19.55, 19.70] | **+5.7 %** | in plan (+3 to +6 %) |
| Bolt | 16K | FP16 | prefill | 157.81 [157.75, 157.83] | 157.95 [157.91, 157.96] | +0.1 % | in plan (±1.5 %) |
| Ornith | 64K | f32 | decode | 21.76 (`45.96 ms`, 35,908 page-ins) | **22.22** (`45.01 ms`, 3,484 page-ins) | **+2.1 %*** | below (+12 to +20 %)* |
| Ornith | 64K | f32 | prefill | 175.34 | 174.69 | −0.4 % | in plan (±1.5 %) |

`*` At 64K with f32 KV, Ornith 35B uses `25.64 GB` VRAM on a `32 GB` unified-memory Mac, triggering heavy paging
(`3,484–35,908` major faults) during the single-round `tona-bench -b 1` run; see 3b below for the clean 3-round reuse
measurements at 62K depth where both f32 and FP16 gain **+41–49 %**.

#### 3b. Speculative `tona-server` A/B (`--ctx 65536`, 1 prefill + 3 reuse rounds × 256 greedy tokens)

Median of the 3 cached reuse rounds (`r = 1..3`, `enable_thinking = false`, C++ code summary), alternating arm order.

| Point | Legacy (`lazy=0`) decode (tok/s) | Lazy `BK=4` (`lazy=1`) decode (tok/s) | Δ tok/s | `lazy=0 / 1` `tpp` | `lazy=0 / 1` `ms/pass` | Δ `ms/pass` | Prefill `0 / 1` (tok/s) | Plan |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Ornith 15K MTP (f32) | 37.67 (36.66–37.70) | **41.27** (41.12–42.47) | **+9.6 %** | 2.15 / 2.15 | 57.1 / **52.1** | **−8.8 %** | 364.8 / 367.2 | in plan (+8 to +15 %) |
| Ornith 62K MTP (f32) | 21.99 (21.90–22.01) | **31.40** (29.89–31.48) | **+42.8 %** | 2.15 / 2.17 | 97.8 / **69.1** | **−29.4 %** | 177.1 / 176.1 | in plan (+28 to +45 %) |
| Ornith 62K MTP (FP16) | 22.69 (22.67–22.71) | **32.09** (32.03–32.34) | **+41.4 %** | 1.95 / 1.97 | 86.1 / **61.4** | **−28.7 %** | 180.8 / 180.9 | in plan (+28 to +45 %) |
| Bolt 15K LiLiCorr (f32) | 24.98 (24.97–24.99) | **28.40** (28.40–28.42) | **+13.7 %** | 3.37 / 3.36 | 134.9 / **118.6** | **−12.1 %** | 157.2 / 145.2† | above (+6 to +13 %) |
| Bolt 62K LiLiCorr (f32) | 16.09 (16.08–16.09) | **22.73** (22.72–22.81) | **+41.3 %** | 3.28 / 3.28 | 204.0 / **144.4** | **−29.2 %** | 121.9 / 121.9 | in plan (+35 to +50 %) |
| Bolt 62K LiLiCorr (FP16) | 15.51* (r=1; A1: 16.11) | **24.02** (23.96–24.06) | **+54.9 %*** (+49.1 % vs A1) | 3.20 / 3.20 | 206.3* (A1: 198.6) / **133.2** | **−35.4 %*** (−32.9 % vs A1) | 121.9 / 35.1* | in plan (+35 to +50 %) |

`†` Cold model-switch start (`pageins = 22.4 GB` on round 0).
`*` Low-battery throttling hit `bolt-kv1-lazy0` rounds 2–3 (`14.23 / 7.45 tok/s`) and macOS slept during
`bolt-kv1-lazy1` round 0 prefill (`35.1 tok/s`); `bolt-kv1-lazy0` r=1 (`15.51`, `tpp 3.20`) and `bolt-kv1-lazy1`
r=1..3 (`23.96–24.06`, `tpp 3.20`, identical SHA `c080efe235b6a36b` to `bolt-kv0-lazy0`) ran unthrottled.

- **Combined A1 (FP16 KV) + A3 (Lazy `BK=4` + `fast::exp2`) vs f32 legacy at 62K:**
  - **Ornith 35B 62K MTP:** `21.99 →` **`32.09 tok/s` (+45.9 %)**, pass latency `97.8 →` **`61.4 ms/pass` (−37.2 %)**,
    VRAM `25.64 → 24.18 GB` (`−1.46 GB`).
  - **Bolt 74B 62K LiLiCorr:** `16.09 →` **`24.02 tok/s` (+49.3 %)** (identical SHA `c080efe235b6a36b`), pass latency
    `204.0 →` **`133.2 ms/pass` (−34.7 %)**, VRAM `25.64 → 25.10 GB` (`−0.54 GB`).

## State and verdict

- **Clear default-on win (`TONA_METAL_ATTN_LAZY=1`):**
  - **Correctness & Rule 3:** 100 % width bit-identity (`0` mismatches across `test_metal_fp16_audit` and 16
    `tona-check` runs on mini & real Ornith/Bolt, 1 & 2 slots, f32 & FP16), real Ornith MTP `160/160` top-1 equal at
    `1.88e-7` median top-5 rel dev, and **4/4 Rule-3 decode quality pass** (`−0.0000` to `+0.0008` nats, upper 95 % CI
    `<= +0.0018`, top-1 `99.85–100.00 %`).
  - **Speed:** cuts 64K GPU decode attention time by **−31.6 % to −69.7 % (1.46×–3.30×)**, boosting speculative 62K
    `tona-server` decode by **+42.8 %** on Ornith 35B MTP (`21.99 → 31.40 tok/s` f32; `32.09 tok/s` with FP16 = **+45.9 %**)
    and **+41.3 %** on Bolt 74B LiLiCorr (`16.09 → 22.73 tok/s` f32; `24.02 tok/s` with FP16 = **+49.3 %**), plus
    **+5.3 % to +8.3 %** on 16K single-token `tona-bench -b 1` and **+9.6 % to +13.7 %** on 15K `tona-server` decode,
    with zero prefill regression and `engine/gpu/` untouched.
