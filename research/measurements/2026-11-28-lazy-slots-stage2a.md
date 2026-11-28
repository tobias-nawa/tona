# Lazy sequence slots and canonical SeqPtrPatch (Stage 2a, #32)

### Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.53 GiB held by others before the run, 8 % busy before the run
- RAM: 60.5 GiB, 54.4 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.16.26385-0000000
- TONA_* variables: none set (except `TONA_LAZY_SLOTS` / `TONA_SEQS` / `TONA_VRAM_LOG` in the startup counter check as listed)
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 2.04, 2.79, 2.05
- CPU use by other programs over 0.5 s: 0.0 % of all threads, swap in use 3.97 GiB
- sandbox: no
- Base commit: `0dfbd6a9` (`work/build/golden-win1b`, identical engine code to `6111fd2b`)
- Candidate commit: `716fad3d` (`work/build/dynamic-stage2a`, `feat/dynamic-kv-stage2a`)

- Quiet check before (2026-11-28 19:17:25): warning (`1.53 GiB of 15.9 GiB VRAM are held by others`; desktop idle, 0.0 % CPU by other programs, 54.4 GiB RAM available)
- Quiet check after (2026-11-28 19:42:34): warning (`1.58 GiB of 15.9 GiB VRAM are held by others`; 6 swap pages/s right after the 4-slot 262K startup check)

## Plan

- **Scope:**
  1. **R2 kernel identity:** `scripts/isa-diff.py` comparing base (`work/build/golden-win1b`) against candidate (`work/build/dynamic-stage2a`).
  2. **R5 speed (`ctx` workload, `TONA_LAZY_SLOTS=1`):** `scripts/ab.py` with `TONA_SEQS=2` (default) at `--ctx 140000` and `--ctx 262144` (2K prompt + 400 decode tokens on slot 0, followed by `2000:write` + 400 decode tokens triggering slot-1 activation), 6 rounds AB/BA.
  3. **Deterministic startup memory counters (`TONA_SEQS=4`, `--ctx 262144`):** `TONA_VRAM_LOG=1` server startup comparing `TONA_LAZY_SLOTS=0` (eager default) vs `TONA_LAZY_SLOTS=1` (lazy opt-in) on Coder IQ1_M + MTP Q8_0.
  4. **R3 golden checks (all 5 parts):** `scripts/gpu-status.sh` (`gpu`, `cpu plan`, `prefill`, `prefill dflash`, `server`) on the final build.
- **Expectation:**
  - R2: `all kernels identical` (295/295 functions, zero device code touched).
  - R5 (`TONA_LAZY_SLOTS=1`): decode rates equal within `-0.5 to +3.5 %` and prefill rates `-1 to +35 %`, 100 % identical SHAs.
  - Startup memory (`TONA_SEQS=4`, `--ctx 262144`): `TONA_LAZY_SLOTS=1` saves ~1.7 GB VRAM and ~12.2 GB pinned RAM/GTT at startup relative to `TONA_LAZY_SLOTS=0` without reducing `g_.slots_`.
  - R3: all 5 golden checks bit-identical.
- **Active tooling:** ROCm 10.1 toolchain (`toolchain/env.sh`), `scripts/isa-diff.py`, `scripts/ab.py`, `scripts/gpu-status.sh`, `TONA_VRAM_LOG=1` for startup counter check only.

## Results

### R2: Kernel identity

`python3 scripts/isa-diff.py work/build/golden-win1b work/build/dynamic-stage2a`:
- `295 functions in A, 295 in B`
- `all kernels identical`

### Startup memory counters (`TONA_SEQS=4`, `--ctx 262144`, Coder IQ1_M + MTP Q8_0)

| Mode | Load time | Weights + buffers VRAM | Total VRAM | Expert slots / layer | Pinned RAM | Userptr huge pages |
|---|---:|---:|---:|---:|---:|---:|
| `TONA_LAZY_SLOTS=0` (eager) | 29.7 s | 7.59 GB | 13.43 GB | 58 | 37.4 GB | 0.4 / 11.7 GB |
| `TONA_LAZY_SLOTS=1` (lazy, 1 active) | **9.8 s** | **5.83 GB** | **11.87 GB** | **60** | **25.1 GB** | **11.3 / 11.7 GB** |
| **Delta (lazy vs eager)** | **-19.9 s (3.0x faster)** | **-1.76 GB** | **-1.56 GB** | **+2** | **-12.3 GB** | **+10.9 GB THP** |

All three idle slots (`1..3`) stay Cold at startup (`586 MB VRAM and 4075 MB pinned per further slot on demand`).

### R5: Speed comparison (`scripts/ab.py --workload ctx`, `TONA_LAZY_SLOTS=1` on B vs eager A, 6 rounds AB/BA)

Two earlier pilot findings were fixed before the final run:
1. **Finding 1 (KV in `userptr`):** An intermediate attempt fell back to `register_host_memory()` (`userptr`) for slot-1 KV when `pin_experts()` had filled the 32.5 GB GTT pool. Under 4 KB page compaction that triggered 2.2 s KFD evictions and dropped `decode@2000:write/ctx262144` from `128.6` to `9-22 tok/s`. **Fix:** never place KV in `userptr`; reserve `cold_slot_pin_bytes()` in `Mega::pin_experts()` so KV stays in GTT while read-only experts overflow cleanly to `userptr`.
2. **Finding 2 (upfront KV `memset`):** Clearing 1.9-3.6 GB of newly allocated KV buffers with `std::memset` added ~200 ms on first slot activation. **Fix:** zero-initialize only small recurrent/conv state buffers (`zero_init = true`); KV and indexer pools are written at `[0..pos)` before being read.

Final 6-round `scripts/ab.py` (`TONA_LAZY_SLOTS=1` on B, rounds 5-6 also saw background CPU compilation noise on both arms):

| Metric | A median (range) | B median (range) | B vs A mean [CI] | SHA A = B | Verdict vs plan |
|---|---:|---:|---:|---|---|
| `prefill@2000/ctx140000` | 1434.3 (1378.6-1477.0) | 1471.9 (1101.5-1487.1) | -1.74 % [-11.74, +8.25] | yes (`75eff9b8784c7d4c`) | R1-R5 +0.5 to +3.5 %; R6 outlier |
| `decode@2000/ctx140000` | 76.9 (73.3-77.4) | 76.4 (50.2-77.8) | -5.41 % [-21.32, +10.50] | yes | R1-R5 within noise; R6 outlier |
| `prefill@2000:write/ctx140000` | 1758.3 (1662.4-1769.9) | 1418.6 (1084.6-1636.3) | **-19.86 %** [-33.60, -6.12] | yes (`a6f07fd6fb86e448`) | **Finding** (first-activation `hipHostMalloc`) |
| `decode@2000:write/ctx140000` | 131.2 (130.5-131.4) | 130.8 (109.8-131.5) | -2.80 % [-10.05, +4.46] | yes | R1-R5 equal (131.1 vs 131.0) |
| `prefill@2000/ctx262144` | 1126.9 (1057.6-1159.5) | 1415.5 (1050.4-1469.7) | **+19.53 %** [+0.63, +38.44] | yes (`75eff9b8784c7d4c`) | **B faster** (within plan) |
| `decode@2000/ctx262144` | 75.2 (70.3-76.5) | 75.6 (60.9-75.9) | -1.84 % [-11.58, +7.89] | yes | R1-R4 +0.1 to +2.2 %; R5 noise |
| `prefill@2000:write/ctx262144` | 1707.9 (1616.7-1758.7) | 1295.9 (870.9-1396.9) | **-27.54 %** [-41.76, -13.32] | yes (`a6f07fd6fb86e448`) | **Finding** (first-activation `hipHostMalloc`) |
| `decode@2000:write/ctx262144` | 128.5 (84.9-129.1) | 128.2 (79.4-129.2) | -1.75 % [-6.16, +2.66] | yes | **Fixed** (R1-R4 128.2-129.2 vs 128.6-129.1) |

- **Output SHAs:** 100 % identical between A and B across all 4 workloads and all 6 rounds.
- **Expert cache hits (`ctx262144`):** B gains +423 hits on request 1 (`128,937` vs `128,514`) and +463 hits on request 2 (`82,220` vs `81,757`).
- **Finding and decision (`TONA_LAZY_SLOTS=0` default in Stage 2a):** Even without `memset`, a single `hipHostMalloc` of the full `--ctx` GTT KV buffer (1.93 GB at 140K, 3.62 GB at 262K) costs ~150-360 ms on the first request that activates slot 1, which lowers `prefill@2000:write` by 20-28 % for a short 2K prompt. Decision: keep `TONA_LAZY_SLOTS=0` as the default in Stage 2a (opt-in via `TONA_LAZY_SLOTS=1`) so default reference performance has zero regression (Rule 1). Stage 2b stepped RAM KV (`16K -> 256K`) cuts initial slot-1 GTT allocation 16x (3.62 GB to 226 MB, ~15 ms) and enables lazy slots by default.
