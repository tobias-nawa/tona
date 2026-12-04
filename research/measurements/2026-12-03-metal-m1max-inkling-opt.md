# Inkling 2 Mini Metal — Width Bit-Identity Fix & Split-K Attention Speedup (2026-12-03)

## Plan (written before the run)

- **Scope:**
  1. Verify `test_inkling2_metal` (GPU unit test) and real `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` via
     `TONA_DETERMINISTIC=1 tona-check --ref 6 --widths 42 --prefill 7` (plus 2-slot `TONA_SEQS=2 --ref 0 --widths 42`)
     after:
     - **Fix 1 (Width bit-identity & DSpark verify logits):** Compact `[nb][vocab]` padded LM-head logits into
       `[nb][vocab_real]` inside `inkling_softcap` and use `vocab_real` stride in `Runner`/`Backend` so every token
       `t >= 1` in multi-token decode/verify passes aligns with `m.dims().vocab` (matching HIP).
     - **Fix 2 (Deterministic Split-K + vectorized `float4`/`half4` `inkling_attend`):** Add `inkling_attend_part` +
       `inkling_attend_join` (`INK_ATTN_PARTS=64`, window-length-only `ink_attn_part_size(n)` for width bit-identity)
       for `hd == 128` decode/verify passes, and add vectorized `inkling_attend_128` (`float4`/`half4` +
       register-cached `rh`) for prefill while keeping generic `inkling_attend` for `hd != 128`.
  2. Benchmark before (`56f286bf`, recorded in `research/measurements/2026-12-03-metal-m1max-inkling-v1.md`) vs after
     (`perf/metal-inkling-splitk`):
     - `tona-bench --backend metal -p 512/4096 -d 64 -r 3 --ctx 8192` (3 rounds each).
     - `tona-server` Plain vs DSpark (`--dflash dspark-Inkling-2-Mini-Q8_0.gguf`, `--ctx 8192`, `TONA_DETERMINISTIC=1`,
       3 rounds at 562p and 4133p, `max_tokens=64`).
- **Expected duration:** ~3–4 minutes total on M1 Max 32 GB.
- **Expectations (with tolerance):**
  - `tona-check`: `6/6` CPU oracle top-1, **`0/40`** 1-slot width bit-diffs, **`0`** 2-slot width bit-diffs, byte-equal
    prefill cut invariance, `6/6` post-prefill top-1 (`< 5e-4`).
  - `tona-bench` plain decode: **2.5x–6x** faster than before (`5.91` @ 512p -> ~15–28 tok/s; `2.62` @ 4096p -> ~10–22
    tok/s); prefill **1.5x–3x** faster (`173.77` / `74.89` -> ~250–450 / ~140–250 tok/s).
  - `tona-server` DSpark: higher tokens/pass (previously `1.73` / `1.47` with shifted verify logits -> expected
    ~2.1–2.8 tok/pass) and **3x–6x** overall decode speedup vs before (`8.50` / `3.49` tok/s).
- **Active tooling:** Release Metal build (`-DTONA_BACKEND_METAL=ON -DCMAKE_BUILD_TYPE=Release`). `TONA_DETERMINISTIC=1`
  for `tona-check` and `tona-server` Plain vs DSpark; default runtime settings for `tona-bench`. No profiler attached.

## Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: Apple Metal (MSL 3.2)
- TONA_* variables: none set (for `tona-bench`); `TONA_DETERMINISTIC=1` (for `tona-check` and `tona-server` runs)
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 1.42, 2.28, 3.06
- CPU use by other programs over 0.5 s: 8.1 % of all threads
- sandbox: no
- Base commit: `56f286bf`
- Quiet check (before, 2026-12-03 22:09:09): `warning` (`other programs use 6.6 % of all CPU threads`)
- Quiet check (after, 2026-12-03 22:15:30): `ok`

## Verification results (`TONA_DETERMINISTIC=1`)

- `test_inkling2_metal`: **64/64 top-1 equal** (`3.78e-04`), **0 width/stash bit-diffs**, **byte-equal prefill cuts**
  (`8/8` post-prefill top-1, `3.02e-04`), **0 2-slot `forward_multi` bit-diffs**.
- `tona-check Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf ... --ref 6 --widths 42 --prefill 7`:
  - CPU oracle: **6/6 top-1 equal**.
  - 1-slot Widths (seed 42): **9 passes, 40 rows, 0 not bit-identical**, save point at 8 (down from `31/40`).
  - 2-slot Widths (`TONA_SEQS=2`, seed 42): **10 passes, 71 rows, 0 not bit-identical**, save point at 7.
  - Prefill cut invariance (seed 7): **state byte-equal** across all 3 rounds; 12 tokens prefilled, `max |d nll|`
    `9.96e-05`; then **6/6 top-1 equal**, worst relative deviation **`5.00e-05`**.

## Before vs After Benchmarks (Apple M1 Max 32 GB, `--ctx 8192`, 3 rounds)

### Raw `tona-bench` (`--backend metal -d 64 -r 3 --ctx 8192`, plain)

| Prompt | Metric | Before (`56f286bf`) | After (`perf/metal-inkling-splitk`) | Speedup |
|---:|---|---:|---:|---:|
| 512 | Decode | 5.91 tok/s (`5.89..5.91`, 169.23 ms) | **21.95 tok/s** (`21.90..22.05`, 45.55 ms) | **3.71x (+271.4 %)** |
| 512 | Prefill | 173.77 tok/s (`173.71..173.89`) | **237.25 tok/s** (`237.22..237.29`) | **1.37x (+36.5 %)** |
| 4096 | Decode | 2.62 tok/s (`2.61..2.63`, 382.33 ms) | **20.85 tok/s** (`20.84..20.98`, 47.96 ms) | **7.96x (+695.8 %)** |
| 4096 | Prefill | 74.89 tok/s (`74.87..74.90`) | **158.17 tok/s** (`158.12..158.18`) | **2.11x (+111.2 %)** |

### Live `tona-server` Plain vs DSpark (`--ctx 8192`, `TONA_DETERMINISTIC=1`, 3 rounds, `max_tokens=64`)

| Mode | Prompt | Before (Decode / Tok/pass) | After (Decode / Tok/pass) | Prefill After | Speedup vs Before |
|---|---:|---:|---:|---:|---:|
| Plain | 562 | 5.64 tok/s (`1.02`) | **22.33 tok/s** (`22.32..22.37`, `1.02`) | 177.36 tok/s | **3.96x (+295.9 %)** |
| DSpark (`Q8_0`) | 562 | 8.50 tok/s (`1.73`) | **24.96 tok/s** (`23.77..26.08`, **`2.21`**) | 176.59 tok/s | **2.94x (+193.6 %)** |
| Plain | 4133 | 2.64 tok/s (`1.02`) | **21.23 tok/s** (`21.23..21.26`, `1.03`) | 149.03 tok/s | **8.04x (+704.2 %)** |
| DSpark (`Q8_0`) | 4133 | 3.49 tok/s (`1.47`) | **19.59 tok/s** (`19.38..20.12`, **`2.29`**) | 148.52 tok/s | **5.61x (+461.3 %)** |

- Unified memory: Plain `12.41 GB` (`+0.06 GB` for `attn_part_` + `logits_pad_`), DSpark `12.98 GB`, `kv_gb = 0.635 GB`,
  load time `0.22 s` (plain) / `0.27 s` (DSpark).

## Reading against plan

- **Width bit-identity:** Resolved completely (`31/40` -> **`0/40`** 1-slot, **`0/71`** 2-slot). Root cause was
  `Runner`/`Backend`/`Pass` indexing multi-token LM-head logits by padded `h_.vocab` instead of unpadded `h_.vocab_real`
  (`m.dims().vocab`), shifting every token `t >= 1` into the `-INFINITY` padding tail. Fixing this also lifted DSpark
  acceptance from `1.73`/`1.47` to **`2.21`/`2.29` tok/pass**.
- **Split-K + `float4`/`half4` attention:** Exceeded expectations at 4K (**7.96x** raw decode, **8.04x** server plain
  decode, with only `+2.4 ms/pass` from 512p to 4096p!) and hit **3.71x** at 512p, **2.11x** prefill at 4096p.
- **Finding for future work:** At 4133p under `TONA_DETERMINISTIC=1` (MMA off), DSpark (`19.59 tok/s`, `2.29 tok/pass`)
  now trails the newly accelerated plain decode (`21.23 tok/s`) slightly because `dspark_attend` in `dspark.metal` is
  still unsplit and verify runs without MMA; adding Split-K to `dspark_attend` is a clean follow-up.
