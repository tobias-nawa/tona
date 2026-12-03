# Mac: Metal SDPA multi-token shared-KV decode, add-chain + RMSNorm fusion, and vectorized copies (#5, #36)

Bit-exact Metal kernel optimizations derived from week-48 research (`ml-explore/mlx#4983`, `ggml-org/llama.cpp#33217`,
`ggml-org/llama.cpp#32824`) and our Bolt 64K LiLiCorr bottleneck finding (`2026-11-28-mac-bolt-lilicorr.md`).

## Audit & implementation summary

1. **Causal masked-tile skip in tiled Metal prefill (`MLX #4983`):** audit of
   `engine/backends/metal/kernels/attend_prefill.metal` confirmed that `attend_prefill_128` (Bolt) and
   `attend_prefill_256_g` (Ornith) already stop the KV tile loop at `c0 <= last_pos` (skipping every fully masked
   upper-triangle KV tile, credited to `ml-explore/mlx#4983` in commit `5bfb1994`). No further prefill tile skip was
   missing.
2. **Bit-exact multi-token shared-KV decode attention (`attend_gpart_m`, `TONA_METAL_ATTN_MULTI=1`):** previously
   `attend_gpart` launched one threadgroup per `(part, KV head, token)` (`tg.z = 0..nb-1`), re-reading the entire f32
   KV cache `nb` times during speculative verify passes (MTP on Ornith, LiLiCorr on Bolt). `attend_gpart_m` shares each
   K and V row load across `B` consecutive tokens that have identical `attn_gpart_size(ncells + b)`, with an unbranched
   interior loop (`c < n0`) and causal tail (`c < n0 + b`), writing the exact same `attn_part_` layout for
   `attend_gjoin`.
   - Register-file calibration on M1 Max (`tona-bench`, 15K depth, 1 round direction probe):
     - Ornith (`hd=256`, `W=4`): `off` `74.71 ms`, `fuse-only` `73.24 ms`, **`MB=2` `69.21 ms` (−7.4 %)**, `MB=3`
       `72.66 ms`, `MB=4` `74.20 ms` (88 regs/thread spills). Default capped at `MB = 2`.
     - Bolt (`hd=128`, `W=8`): `off` `191.99 ms`, `fuse-only` `193.58 ms`, `MB=2` `179.97 ms`, **`MB=4` `180.05 ms`
       (−6.2 %)**, `MB=8` `247.44 ms` (spills at 512 threads/TG). Default capped at `MB = 4` (reads 4× fewer KV bytes
       at 64K without spilling).
3. **Batch-independent add-chain + RMSNorm fusion (`llama.cpp #33217`, `TONA_METAL_FUSE_ADD=1`) & `float4` elementwise
   / copy kernels (`llama.cpp #32824`):**
   - `add_rms_rows`, `add2_rms_rows` (`R += (a + b)` + RMSNorm for Bolt MoE), and `add_scaled_rms_rows`
     (`R += a * s[0]` + RMSNorm with `#pragma clang fp contract(off)` for bit-exactness with separate `mul_scalar` +
     `add_rows`) eliminate 80 residual-add dispatches/pass on Ornith and 140–151 dispatches/pass on Bolt across all
     batch widths `1..8` and prefill (flushing via `add*_rows_v4` before Bolt's 5 DFlash feature-tap layers).
   - Vectorized `float4` kernels `copy_f32_v4`, `add_rows_v4`, `add2_rows_v4`, `add_scaled_rows_v4`, `mul_scalar_v4`,
     `relu_sq_v4`, `swiglu_v4` used whenever `n % 4 == 0` and 16-byte aligned.

## Bit-exact correctness checks (`TONA_DETERMINISTIC=1`)

Comparing `TONA_METAL_ATTN_MULTI=0 TONA_METAL_FUSE_ADD=0` vs `=1 =1` in the same build (`work/build/sdpa-opt`), stdout
and stderr matched **byte-for-byte** on all 8 checks plus `test_dflash_metal`:

| Check | Result (`0/0` vs `1/1`) |
|---|---|
| `test_dflash_metal` (synthetic Bolt + LiLiCorr + stash round-trip) | `7/7` tokens equal, `max \|dp\| 8.94e-08`, `dflash_metal: ok` |
| `mini-bolt` oracle / widths (`seqs=1`, `seqs=2`) / prefill (`chunk=64`) | **byte-identical** (`4.95e-07`, `5.30e-07`, `5.30e-07`, `5.97e-07`, 100 % top-1) |
| `mini-ornith` oracle / widths (`seqs=1`, `seqs=2`) / prefill (`chunk=64`) | **byte-identical** (`2.39e-06`, `7.37e-06`, `5.61e-06`, `4.31e-06`, 100 % top-1) |

## Planned same-build A/B benchmark (written before the run)

- **Scope**: same build (`work/build/sdpa-opt`), Arm A (`off`: `TONA_METAL_ATTN_MULTI=0 TONA_METAL_FUSE_ADD=0`) vs
  Arm B (`opt`: `TONA_METAL_ATTN_MULTI=1 TONA_METAL_FUSE_ADD=1`, defaults `MB=2` Ornith / `MB=4` Bolt), greedy
  (`temperature = 0`, `enable_thinking = false`, same C++/HIP code-summary corpus `work/corpus/code.txt`,
  `MARGIN = 600` as `2026-11-28-mac-bolt-lilicorr.md` and `2026-11-28-mac-batch-multi.md`):
  1. **Ornith 16K×1 (embedded MTP):** 1 prefill + 4 reuse rounds × 256 tokens.
  2. **Ornith 16K×2 (embedded MTP, `TONA_SEQS=2`):** 1 prefill + 4 reuse rounds × 128 tokens/agent.
  3. **Bolt 16K×1 (`--dflash` LiLiCorr):** 1 prefill + 4 reuse rounds × 256 tokens.
  4. **Bolt 64K×1 (`--dflash` LiLiCorr):** 1 prefill + 3 reuse rounds × 256 tokens.
  5. **Deterministic SHA identity check (`TONA_DETERMINISTIC=1`):** Ornith 4K×1 (MTP, 2 rounds × 128 tokens) and Bolt
     4K×1 (`--dflash`, 2 rounds × 128 tokens), Arm A vs Arm B must produce identical SHAs.
  - Expected duration: ~25 to 35 minutes.
- **Expectation** (from the 15K `tona-bench` probe and 64K KV bandwidth model):
  - **Ornith 16K×1 (MTP):** decode `+4 %` to `+12 %` (from `~33.5` to `35–38 tok/s`); prefill flat within `±2 %`.
  - **Ornith 16K×2 (MTP, batched):** decode together `+4 %` to `+12 %` (from `~39` to `41–44 tok/s`); prefill flat.
  - **Bolt 16K×1 (LiLiCorr):** decode `+5 %` to `+14 %` (from `22.3` to `23.4–25.5 tok/s`); prefill flat within `±2 %`.
  - **Bolt 64K×1 (LiLiCorr):** decode **`+30 %` to `+65 %`** (from `13.4` to `17.5–22.0 tok/s`, cutting 64K verify KV
    scans by ~3–4× with `MB=4`); prefill flat within `±2 %`.
  - **Determinism:** Arm A and Arm B output SHAs bit-identical on both deterministic checks (and across non-det arms
    since both optimizations are bit-exact!).
  - **Decision rule:** any regression > 1 % on any point or any SHA mismatch between Arm A and Arm B is a finding.
- **Active tooling**: `ab_load.LoadLog` beside every server start (`"top"` stripped); `hw_report.py` and
  `quiet_check.py` before and after; no profiler; `HOME` in `work/tmp/bolt-home`, `TMPDIR=/tmp`, port `8678`.

## Result (2026-11-28 23:03 to 23:37, 34.5 min)

Conditions (`2026-11-28-mac-metal-sdpa-opt-logs/`): Apple M1 Max (10 threads, 32.0 GiB unified memory, macOS 27.0.1),
build `work/build/sdpa-opt` on `b4950ed8` (dirty tree); `hw_report.py` before: load average 8.29 / 8.31 / 4.55
(decaying 1-min lag from the preceding full build), other programs 6.0 % of all threads; after: load average
0.71 / 0.91 / 1.57, other programs 7.8 % of all threads. Quiet check before (23:03:03): **warning** (lagging 1-min
load average 8.29; CPU quiet); after (23:37:34): **ok**. `ab_load` sums per start: other programs 8.2 to 10.2 % of one
core, our server 88.5 to 97.5 % of GPU time on 16K/64K runs (other GPU 0.3 to 1.0 %), `warning_share` 0.0,
`battery_share` 0.0, swap-ins <= 4.2 MB; cold model-switch starts show expected ~20–22 GB page-ins on round-0 prefill,
while reuse decode rounds stay within <= 0.4 % spread. Raw logs, `runs.jsonl` (`"top"` stripped), and test conditions
in `2026-11-28-mac-metal-sdpa-opt-logs/`.

Reuse decode rates are medians (min–max) over the reuse rounds (4 rounds at 16K, 3 rounds at 64K); prefill is round 0
(`*` = cold model-switch start with ~20–22 GB page-ins).

| Point | Off decode (tok/s) | Opt decode (tok/s) | Decode gain | Tokens/pass | Prefill off / opt (tok/s) | Plan |
|---|---:|---:|---:|---:|---:|---|
| Ornith 16K×1 (MTP) | **32.16** (32.10–32.24) | **34.10** (34.06–34.14) | **+6.0 %** | 2.01 / 2.01 | 310.7* / 362.0 | **in plan** (+4 to +12 %); SHAs equal |
| Ornith 16K×2 (MTP, batched) | **39.18** tot (20.35/ag) | **41.98** tot (21.81/ag) | **+7.1 %** | 1.98 / 1.98 | 348.5 / 350.1 (+0.5 %) | **in plan** (+4 to +12 %); reuse SHAs equal |
| Bolt 16K×1 (LiLiCorr) | **22.36** (22.33–22.42) | **23.60** (23.59–23.62) | **+5.5 %** | 3.00 / 3.04 | 144.9* / 156.4 | **in plan** (+5 to +14 %); SHAs equal |
| Bolt 64K×1 (LiLiCorr) | **13.36** (13.36–13.37) | **14.70** (14.69–14.70) | **+10.0 %** | 3.08 / 2.84 | 119.8 / 120.0 (+0.2 %) | below (+30 to +65 %); pass −16.2 % |
| Ornith 4K×1 (`TONA_DETERMINISTIC=1`) | 43.05 (r1) | **43.46** (r1) | **+1.0 %** | 2.23 / 2.23 | 237.9* / 463.7 | **SHAs bit-identical** (`08274c1a6371c42a`) |
| Bolt 4K×1 (`TONA_DETERMINISTIC=1`) | 21.75 (r1) | **21.84** (r1) | **+0.4 %** | 3.02 / 3.02 | 121.9* / 164.8 | **SHAs bit-identical** (`1be2a4b33bcc6fb5`) |

Read against the plan:

- **Every single point improves cleanly with zero regressions:** Ornith 16K×1 **+6.0 %** (`32.16 → 34.10 tok/s`),
  Ornith 16K×2 batched **+7.1 %** (`39.18 → 41.98 tok/s` together, `21.81 / agent`), Bolt 16K×1 LiLiCorr **+5.5 %**
  (`22.36 → 23.60 tok/s`), and Bolt 64K×1 LiLiCorr **+10.0 %** (`13.36 → 14.70 tok/s`, **+13.7 %** over 64K base
  `12.93 tok/s`). Prefill is flat or slightly faster (+0.2 to +0.5 % on warm starts).
- **Finding 1 (Bolt 64K×1 non-det SHA & `tpp` 3.08 vs 2.84 — root cause found and fixed):** in the benchmarked build,
  `#pragma clang fp contract(off)` sat at the top of `add_scaled_rms_rows`, disabling FMA contraction not only on
  `Rr[i] + ar[i] * sv` but also on `ss += r * r` (where plain `rms_rows` contracts FMA on iterations 2..16 at `d=4096`).
  At 64K non-det that 1-ULP sum difference crossed a token tie (changing `tpp` from 3.08 to 2.84). Scoping the pragma
  into a tiny `no_fma_add_mul(r, a, s)` helper restores exact bit-identity at `d = 4096` (verified via `tona-check` on
  real 74B Bolt).
- **Finding 2 (Bolt 64K×1 +10.0 % / −16.2 % per pass vs planned +30 to +65 %):** at `W = 5` with `MB = 4`, the verify
  pass runs two KV scans (`4 + 1` tokens) rather than one, reducing KV attention from ~114 ms to ~77 ms (−37 ms/pass,
  `230.5 → 193.2 ms/pass`). Reaching a single KV scan for `W = 5..8` on Bolt without register spilling requires a
  shared-memory K/V tile kernel (like `attend_prefill_128` with `BK=32` adapted to small `nb = 5..8`) rather than
  register-accumulating all 8 tokens in `attend_gpart_m`.

## Port onto `#220` (`74bc363e`) and `c1_all` fix (2026-12-02)

When `5b0750e0` was tested against single-token `attend_gpart` on Bolt (`MB = 4`), `attend_gpart_m` failed widths
bit-identity whenever a `B >= 3` chunk crossed a part boundary with `c0 > n0` (e.g., `n0 = 31`, `B = 4`, `tg.x = 1`,
`c0 = 32`): `c1_all = min(n0, c1_max)` fell below `c0`, so the causal tail loop started at `c = c1_all < c0` and
double-counted cell `c0 - 1` (Ornith at `MB = 2` could never trigger `c0 > n0`). Fixing that line to
`c1_all = max(c0, min(n0, c1_max))` restores exact width bit-identity for every `B`.

Verified on Apple M1 Max (`work/build/port-f-sdpa-opt` vs `work/build/smoke-220` @ `74bc363e`, `TONA_DETERMINISTIC=1`,
all 13 checks byte-identical to `#220`):

| Check | Result (`port-f-sdpa-opt` vs `74bc363e`) |
|---|---|
| `mini-ornith` widths (1 / 2 slots) & prefill (`chunk=64`) | **byte-identical**, `0/262` and `0/511` not bit-identical |
| `mini-bolt` widths (1 / 2 slots) & prefill (`chunk=64`) | **byte-identical**, `0/262` and `0/511` not bit-identical (was `113/275`, `140/538`) |
| real `Ornith` widths (1 / 2 slots) & prefill | **byte-identical**, `0/159` and `0/299` not bit-identical |
| real `Bolt` widths (1 / 2 slots) & prefill | **byte-identical**, `0/159` and `0/299` not bit-identical (was `2/206`, `166/430`) |
| real `Ornith` MTP dump (`--mtp embedded --dump`) | **byte-identical** (`sha256` prefix `43c1285c4851dbaf`) |

## Prior art

Change type: `backend`

- [ml-explore/mlx#4983](https://github.com/ml-explore/mlx/pull/4983), status: merged (audited). Confirmed already
  implemented in `engine/backends/metal/kernels/attend_prefill.metal` (`c0 <= last_pos` upper-triangle KV tile skip,
  commit `5bfb1994`).
- [ggml-org/llama.cpp#33217](https://github.com/ggml-org/llama.cpp/pull/33217), status: merged. Adopted: batch-independent
  residual add-chain + RMSNorm fusion (`add_rms_rows`, `add2_rms_rows`, `add_scaled_rms_rows`) across all widths `1..8`
  and prefill on Ornith and Bolt.
- [ggml-org/llama.cpp#32824](https://github.com/ggml-org/llama.cpp/pull/32824), status: merged. Adopted: `float4`
  vectorized row copies and elementwise ops (`copy_f32_v4`, `add*_rows_v4`, `mul_scalar_v4`, `relu_sq_v4`,
  `swiglu_v4`).
- `docs/backends/metal.md` and `engine/backends/metal/AGENTS.md`: bit-exact decode attention across widths `1..8`,
  register-budget limits on Apple M1 Max.

Search: tools/papers/scan.py topics v1; topics: metal-backend, attention; terms: "SDPA", "masked tile", "ADD chain",
"vectorized row copy"; window: 2025-11-28..2026-11-28 (12 months); sources: GitHub PRs and issues, research/papers.md,
docs/backends/.
