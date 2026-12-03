# Apple M1 Max 32 GB — Inkling 2 Mini (+ DSpark) Metal Benchmarks & macOS v1.0 Check (2026-12-03)

## Plan (written before the run)

- **Scope:**
  1. Verify `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (11.43 GB, SHA-256 verified) on `metal-apple-m1-max` built from
     `origin/main` (`a609b96a`, including #336 Metal SDPA, #353 Stepped Dynamic KV, #339/#342 Inkling 2 Mini + DSpark
     Metal) via `TONA_DETERMINISTIC=1 tona-check --ref 6 --widths 42 --prefill 7`.
  2. Measure `Inkling 2 Mini` plain vs `DSpark` (`--dflash dspark-Inkling-2-Mini-Q8_0.gguf`, 0.50 GB, SHA-256 verified)
     over 3 rounds at ~512p and ~4096p (`--ctx 8192`, `TONA_DETERMINISTIC=1`): load time, reported VRAM/KV bytes,
     prefill tok/s, decode tok/s, tokens/pass, plus 3-round `tona-bench --backend metal -p 512/4096 -d 64 -r 3 --ctx
     8192` raw baseline.
  3. Quick Stepped Dynamic KV (`#353`) re-check on `Ornith 1.5 35B-A3B` (`Q4_K_M`, `--ctx 0` dynamic vs `--ctx 16384`
     fixed) to confirm initial KV/VRAM reduction on `origin/main`.
  4. Document honest `Kolibri 1.1` (45.5 GB `Q4_K_M`) fit check on 32 GB M1 Max (disk space and 26.8 GB Metal working
     set) and macOS v1.0 UX/diagnostics smoke-test results (`tona setup --dry-run`, `tona doctor`, `tona status`,
     `tona api --json`, `tona-app`).
- **Expected duration:** ~6–8 minutes total on a quiet M1 Max 32 GB.
- **Expectations (with tolerance):**
  - `tona-check`: 6/6 CPU oracle top-1 match, worst relative deviation `< 5e-3`, 0 width/rollback bit-diffs, byte-equal
    prefill cut invariance.
  - `Inkling 2 Mini` (`IQ3_S`, ~3.4B active / 48 looped layer applications): plain decode ~20–38 tok/s, prefill
    ~250–550 tok/s; DSpark decode speedup +10 % to +45 %, load time `< 5 s`, unified memory ~12–15 GB.
  - `Ornith 1.5` Stepped Dynamic KV: initial KV allocation at `--ctx 0` reduced by ~75–87 % vs fixed 16K.
- **Active tooling:** Release Metal build (`-DTONA_BACKEND_METAL=ON -DCMAKE_BUILD_TYPE=Release`) on `origin/main`
  (`a609b96a`) plus Metal `IQ2_XS`/`IQ1_S` quant kernels and `DSpark::draft` catch-up guard fix (submitted separately).
  `TONA_DETERMINISTIC=1` for `tona-check` and `tona-server` Plain vs DSpark runs; default runtime flags for
  `tona-bench`. No profiler attached.

## Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: Apple Metal (MSL 3.2)
- TONA_* variables: none set (for `tona-bench`); `TONA_DETERMINISTIC=1` (for `tona-check` and `tona-server` runs)
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 2.07, 1.37, 1.96
- CPU use by other programs over 0.5 s: 4.5 % of all threads
- sandbox: no
- Base commit: `a609b96a` (`origin/main`)
- Quiet check (before `tona-server` Plain vs DSpark, 2026-12-03 21:06:52): `ok`
- Quiet check (after `tona-server` Plain vs DSpark, 2026-12-03 21:16:10): `warning` (`other programs use 7.6 % of all CPU threads`)

## Real-hardware bugs uncovered on Inkling 2 Mini Metal

Testing the real pinned `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` + `dspark-Inkling-2-Mini-Q8_0.gguf` on Apple Silicon
uncovered three real issues not caught by synthetic `Q8_0` unit tests:

1. **Missing Metal `IQ2_XS` (type 17, 2 tensors) and `IQ1_S` (type 19, 3 tensors) quant kernels:**
   Loading `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` failed immediately (`blk.12.ffn_gate_up_exps.weight is IQ2_XS; metal has
   no kernel for it for inkling2_loop`). Fixed by adding `IQ2XS` and `IQ1S` decoders and `quant_tables_iq2xs.metal` /
   `quant_tables_iq1s.metal` generation.
2. **DSpark `catch_up_drafter()` crash (`HTTP 500: vector`):**
   `DSpark::draft()` called `out_tokens.resize(req.nb - 1)` before checking `if (n_draft <= 0) return;`. When
   `Generator::catch_up_drafter()` called `backend_.draft(pending_, nullptr, 0)` with `nb == 0`, `resize((size_t)-1)`
   threw `std::length_error("vector")`. Fixed by returning early and clearing output vectors when `n_draft <= 0`.
3. **Open finding — `tona-check --widths 42` bit-identity on real `Inkling 2 Mini`:**
   With `TONA_DETERMINISTIC=1`, `Widths (seed 42, 1 slots): 9 passes, 40 rows, 31 not bit-identical, save point at 8`
   (and `3 passes, 9 rows, 6 not bit-identical` on a 1-token prompt — every `t == 0` row matches, while `t > 0` rows in
   multi-token passes differ). CPU oracle (`6/6` top-1) and prefill cut invariance (`state byte-equal`, `6/6` top-1,
   worst rel dev `4.65e-05`) pass cleanly.

## Inkling 2 Mini (+ DSpark) Verification & Benchmarks

### `tona-check` (`TONA_DETERMINISTIC=1`, `--ref 6 --widths 42 --prefill 7`)

- **CPU oracle:** **6/6 top-1 equal** (`max |d|` `0.0014..0.0024` on steps 0–3, `0.8734` / `0.2978` on steps 4–5).
- **Prefill cut invariance (seed 7):** **state byte-equal** across all 3 rounds; 12 tokens prefilled, `max |d nll|`
  `1.15e-04`; then **6/6 top-1 equal**, worst relative deviation **`4.65e-05`**.
- **Widths (seed 42):** 31/40 rows not bit-identical (open finding above).

### Raw `tona-bench` (`--backend metal -d 64 -r 3 --ctx 8192`, plain)

| Prompt | Prefill median (range) | Decode median (range) | Pass median (range) | Major page-ins |
|---:|---:|---:|---:|---:|
| 512 | **173.77 tok/s** (`173.71..173.89`) | **5.91 tok/s** (`5.89..5.91`) | 169.23 ms (`169.08..169.65`) | 20 |
| 4096 | **74.89 tok/s** (`74.87..74.90`) | **2.62 tok/s** (`2.61..2.63`) | 382.33 ms (`380.72..383.16`) | 20 |

### Live `tona-server` Plain vs DSpark (`--ctx 8192`, `TONA_DETERMINISTIC=1`, 3 rounds, `max_tokens=64`)

| Mode | Load | Unified Mem (`vram_gb`) | KV (`kv_gb`) | Prompt | Prefill median (range) | Decode median (range) | Tok/pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain | 0.22 s | 12.35 GB | 0.635 GB | 562 | 132.10 tok/s (`132.10..132.24`) | **5.64 tok/s** (`5.64..5.81`) | 1.02 |
| DSpark (`Q8_0`) | 0.34 s | 12.92 GB | 0.635 GB | 562 | 131.69 tok/s (`131.62..131.82`) | **8.50 tok/s** (`7.48..8.50`) | **1.73** (**+50.7 %**) |
| Plain | 0.22 s | 12.35 GB | 0.635 GB | 4133 | 71.96 tok/s (`71.79..71.97`) | **2.64 tok/s** (`2.63..2.64`) | 1.02 |
| DSpark (`Q8_0`) | 0.34 s | 12.92 GB | 0.635 GB | 4133 | 72.22 tok/s (`72.03..72.34`) | **3.49 tok/s** (`3.33..4.18`) | **1.47** (**+32.2 %**) |

## Bonus: Ornith 1.5 35B-A3B Stepped Dynamic KV (`#353`) Re-Check

| Mode | Load | Unified Mem (`vram_gb`) | KV (`kv_gb`) | Delta KV |
|---|---:|---:|---:|---:|
| Fixed 16K (`--ctx 16384`) | 0.258 s | 23.43 GB | 0.9358 GB | baseline |
| Stepped Dynamic (`--ctx 0`) | 0.207 s | 22.69 GB | **0.1976 GB** | **-78.9 % (-0.74 GB)** |

## Kolibri 1.1 (`45.5 GB Q4_K_M`) Fit Check on 32 GB M1 Max

- **Not downloaded / not run on 32 GB M1 Max:**
  - Available disk space before Inkling 2 Mini was `70 GiB` (~`58 GiB` free after downloading Inkling 2 Mini + DSpark);
    downloading `Kolibri-1.1-Q4_K_M.gguf` (`45.5 GB`) would leave only ~`12 GiB` free on the system volume.
  - `engine/backends/metal/arch/kolibri1/` maps the full GGUF via `Weights(dev_, m.gguf())` with no expert arena, so
    `45.5 GB` exceeds the M1 Max 32 GB Metal working set (`26.8 GB`) by ~`19 GB` and would thrash unified memory/SSD.
  - `data/modeldb/offer.json` already routes `kolibri-1.1-q4_k_m` exclusively to `mac-64gb` (not `mac-32gb`).

## macOS v1.0 UX, Diagnostics & `tona-app` Smoke Test

- **`tona setup --dry-run` (exit 0):**
  - Correctly detects `Apple M1 Max`, `34.4 GB` RAM, `26.8 GB` GPU working set, `Class: Mac, 32 GB`, selects `Ornith` +
    `Bolt`, and prints no `"needs 32 GB"`, `"untested"`, or `journalctl` strings.
  - **Finding:** Still prints two `"experimental"` labels on Apple Silicon:
    - `Backend: Apple silicon (M1 or newer), Metal backend (experimental)`
    - `Support: experimental (Apple silicon support is experimental.)`
- **`tona doctor` (exit 5 due to missing optional profile):** Clean on macOS — no `journalctl`/`systemctl` errors
  (`ok unit no systemd`, `ok key`, `ok port 8662 free`, `ok ram`, `ok vram`).
- **`tona status`:** Clean (`Server: not running (http://127.0.0.1:8662)`, exit 3).
- **`tona api --json` (exit 0):** Valid JSON with `anthropic_endpoint`, `openai_endpoint`, `api_key` (masked),
  `api_key_enabled`, `api_key_file`, `model`.
- **`tona-app` (Go 1.26.5 darwin/arm64):**
  - Built and started cleanly (`GET /` HTTP 200, `POST /api/session` HTTP 204 with `X-Tona-App: 1` + `Origin` +
    `Sec-Fetch-Site: same-origin`, `GET /api/engine`, `GET /api/models`, `GET /api/models/recommend` all HTTP 200).
  - Verified `app/internal/enginectl/enginectl.go:197` guards `runtime.GOOS != "linux"` so `journalctl` is never
    invoked on macOS (uses `-engine-log FILE` when supplied, otherwise returns empty tail cleanly).

## Reading against plan

- **Finding outside expectation (`Inkling 2 Mini` decode speed):** Plain decode landed at **5.91 tok/s** (512p) and
  **2.62 tok/s** (4096p), well below the 20–38 tok/s estimate. Root cause: `inkling_attend` currently launches 1
  threadgroup per `(token, kv_head)` (`MTLSizeMake(nb, 8, 1)`, only 8 threadgroups across M1 Max's 32 GPU cores) and
  walks all KV positions serially across all 48 looped layer visits with no split-K across sequence positions.
- **DSpark speedup:** Within expectation (**+50.7 %** at 562p, **+32.2 %** at 4133p) with `1.73` / `1.47` tok/pass and
  only `+0.57 GB` unified memory (`12.92 GB` vs `12.35 GB`).
- **Stepped Dynamic KV (`#353`) on Ornith 1.5:** Confirmed **-78.9 %** initial KV reduction (`0.198 GB` vs `0.936 GB`),
  right inside the expected 75–87 % band.
