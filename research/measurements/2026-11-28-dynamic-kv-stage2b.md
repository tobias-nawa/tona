# Dynamic KV memory: stepped GTT RAM KV and chunked VMM VRAM (Stage 2b, #32)

### Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.51 GiB held by others before the run, 9 % busy before the run
- RAM: 60.5 GiB, 54.2 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.16.26385-0000000
- TONA_* variables: none set in caller shell; benchmark starts set `TONA_DESKTOP_GUARD=off`, `TONA_SEQS=4`, and the shipped Ornith expert profile (`toolchain/profiles/ornith-1.5-35b-a3b.bin`); determinism checks additionally set `TONA_DETERMINISTIC=1` (plus `TONA_KV_STEP_INIT=1024`, `TONA_KV_HOST=1` for forced multi-step growth and `TONA_VRAM_LOG=1` for per-slot counters)
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 2.22, 3.91, 5.73
- CPU use by other programs over 0.5 s: 0.0 % of all threads, swap in use 4.15 GiB
- sandbox: yes (standard workspace sandbox; `/dev/kfd` and loopback sockets active)
- Base commit: `c902e721` (`work/build/hw-step1-gpu-ref`, `main`)
- Candidate commit: `7fce4718` (`work/build/dynamic-stage2b`, `feat/dynamic-kv-stage2b`)

- Quiet check before (2026-11-28 23:09:02): warning (`1.51 GiB of 15.9 GiB VRAM are held by others`, `3 swap pages in 1 s`; desktop idle, 0.0 % CPU by other programs, 0 % discrete GPU busy, 54.1 GiB RAM available)
- Quiet check after (2026-11-28 23:12:03): warning (`1.51 GiB of 15.9 GiB VRAM are held by others`, `1 swap page in 1 s`; desktop idle, 0.0 % CPU by other programs, 0 % discrete GPU busy, 53.9 GiB RAM available)

## Plan

- **Scope:**
  1. **R2 kernel identity:** `scripts/isa-diff.py` comparing base (`work/build/golden-win1b`) against candidate (`work/build/dynamic-stage2b`).
  2. **Ornith 35B (`qwen35moe`, 21.7 GB) 3-round alternating AB/BA direct-server benchmark (`TONA_SEQS=4`, `--ctx 262144`, `TONA_DESKTOP_GUARD=off`, greedy `temperature=0`, `enable_thinking=false`):**
     - Arm A: `work/build/hw-step1-gpu-ref` (`main` `c902e721`, eager 4-slot allocation, `TONA_LAZY_SLOTS=0`).
     - Arm B: `work/build/dynamic-stage2b` (`7fce4718`, Stage 2b defaults: `TONA_LAZY_SLOTS=1`, `TONA_KV_STEPPED=1`, `TONA_KV_STEP_INIT=16384`, `TONA_KV_VMM=1`).
     - Warm-up: 1 discarded start of Arm A, followed by 3 rounds alternating `AB`, `BA`, `AB` (6 measured starts). Each start waits until discrete GPU VRAM returns below 3.0 GiB before launching.
     - Measured per start:
       - Startup load time, total startup VRAM, startup pinned RAM, and GPU expert slots per layer.
       - `req1` (`2000`, `sum` from `work/corpus/code.txt`, 1,934 prompt tokens, 128 decode tokens): slot 0 first-request **prefill** and **decode**.
       - `req2` (`2000:write`, disjoint `write` slice at offset 1,000,000, 1,816 prompt tokens, up to 128 decode tokens): slot 1 cold-activation **prefill** and **decode**.
       - `req3` (`steady0`, warm continuation on slot 0, 128 decode tokens) and `req4` (`steady1`, warm continuation on slot 1, up to 128 decode tokens): warm steady-state **decode** on both active slots without activating slots 2..3.
     - Expected duration: ~2 to 4 minutes total.
  3. **Deterministic bit-identity (`TONA_DETERMINISTIC=1`):**
     - Ornith 35B (`TONA_SEQS=4`, `--ctx 262144`): `main` vs `stage2b` defaults vs forced multi-step GTT growth (`TONA_KV_STEP_INIT=1024`, `TONA_KV_HOST=1`).
     - Mini-Coder (`qwen4exp` + MTP, `TONA_SEQS=2`, `--ctx 65536`, `TONA_KV_HOST=1`): kill-switch (`TONA_KV_STEPPED=0`, `TONA_KV_VMM=0`, `TONA_LAZY_SLOTS=0`) vs forced multi-step (`TONA_KV_STEP_INIT=1024`, `TONA_KV_VMM=1`, `TONA_LAZY_SLOTS=1`).
  4. **Pending outside-sandbox check:** Coder IQ1_M `scripts/ab.py --workload ctx` could not run inside the standard sandbox because `work/models/coder-iq1_m/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00002-of-00002.gguf` is a symlink outside the workspace and `systemd-run --user` is unavailable in the sandbox.
- **Expectation:**
  - R2: `all kernels identical` (295/295 functions, zero device code touched).
  - Startup (`TONA_SEQS=4`, `--ctx 262144`, Ornith 35B): faster load, startup VRAM `-7.0 to -7.5 GB` (2 MiB VMM arena + lazy slots), pinned RAM `-4.5 to -5.5 GB`, per-further-slot initial allocation reduced from ~1.86 GB VRAM / ~1.63 GB pinned to ~86 MB VRAM / ~274 MB pinned, GPU expert slots `+2 to +4`.
  - Slot 0 `prefill@2000`: `-2 to +10 %` (extra expert slots balanced against first-time VMM chunk commit).
  - Slot 1 cold-activation `prefill@2000:write`: `-8 to +5 %` (eliminating Stage 2a's `-20 % / -28 %` cold-alloc dip in [2026-11-28-lazy-slots-stage2a.md](2026-11-28-lazy-slots-stage2a.md)).
  - Steady-state **decode** (`decode@2000`, `decode@2000:write`, `decode@steady0`, `decode@steady1`): `-1.0 to +6.0 %` (zero regression, slight upside from extra GPU expert slots); 100 % identical SHAs.
- **Active tooling:** ROCm 10.1 toolchain (`toolchain/env.sh`), `scripts/isa-diff.py`, direct `tona-server` alternating AB/BA harness reusing `scripts/ab_server.py` prompt and timing helpers, `tools/hw_report.py`, `tools/quiet_check.py`.

## Results

### R2: Kernel identity

`python3 scripts/isa-diff.py work/build/golden-win1b work/build/dynamic-stage2b`:
- `295 functions in A, 295 in B`
- `all kernels identical`

### Startup memory and speed (`TONA_SEQS=4`, `--ctx 262144`, Ornith 35B Q4_K_M)

Across all 3 measured rounds (6 starts, warm page cache):

| Metric | Arm A (`main` `c902e721`) | Arm B (`stage2b` `7fce4718`) | Delta (B vs A) |
|---|---:|---:|---:|
| Load time (warm, 3 starts) | 5.6 s (5.6-5.8 s) | **5.2 s** (5.2-5.2 s) | **-8.2 %** (-0.4 to -0.6 s) |
| Startup total VRAM | 13.53 GB | **6.47 GB** | **-7.06 GB (-52.2 %)** |
| Startup pinned RAM (GTT) | 24.4 GB | **19.5 GB** | **-4.9 GB (-20.1 %)** |
| GPU expert slots / layer | 46 | **50** | **+4 slots** |

Per-slot breakdown from the `TONA_VRAM_LOG=1` determinism run (`TONA_SEQS=4`, `--ctx 262144`, cold/unprofiled):
- Weights and buffers VRAM at startup: `9.94 GB` (`5.06 GB` free per sysfs) on `main` -> **`2.57 GB`** (`12.68 GB` free per sysfs, **-7.37 GB**) on `stage2b`; cold load `7.96 s` -> **`5.44 s`** (**-32 %**).
- Per further slot at activation: `1,862 MB VRAM / 1,631 MB pinned` on `main` -> **`86 MB VRAM / 274 MB pinned`** (**21.7x less VRAM, 6.0x less pinned RAM**) on `stage2b`, plus **`+46.1 MB VRAM VMM`** mapped on demand in 2 MiB chunks for a 3.1K-token request (vs 1,776 MB eager).

### Alternating 3-round AB/BA speed (`TONA_SEQS=4`, `--ctx 262144`, Ornith 35B Q4_K_M)

Rounds ran in order `AB`, `BA`, `AB` after 1 discarded Arm A warm-up start. Every start logged `req1` on slot 0 (1,934 prompt tokens, 0 reused), `req2` activating slot 1 cold on Arm B (1,816 prompt tokens, 0 reused), `req3` reusing slot 0 (2,061 reused, 35 new), and `req4` reusing slot 1 (1,816 reused, 49 new). 95 % intervals use paired Student-$t$ ($df = 2$).

| Metric | A median (range) | B median (range) | B vs A mean [95 % CI] | SHA A = B | Verdict vs plan |
|---|---:|---:|---:|---|---|
| **prefill** `2000` (slot 0) | 2,738.4 (2,735.4-2,740.6) | 2,719.4 (2,716.8-2,834.1) | **+0.68 %** [-5.20, +6.56] | yes (`536f631f20f4faa7`) | Equal (within plan) |
| **decode** `2000` (slot 0, 128 tok) | 103.0 (102.9-103.4) | 102.7 (101.0-104.4) | **-0.39 %** [-5.26, +4.48] | yes | Equal (within plan) |
| **prefill** `2000:write` (slot 1 cold) | 3,449.2 (3,434.0-3,454.2) | 3,454.4 (3,446.9-3,460.4) | **+0.24 %** [-0.07, +0.54] | yes (`c95e64857321e030`) | **Dip eliminated** (within plan) |
| **decode** `2000:write` (slot 1, 65 tok) | 104.8 (103.8-106.3) | 105.8 (103.0-106.1) | **-0.04 %** [-4.61, +4.53] | yes | Equal (within plan) |
| **decode** `steady0` (warm slot 0, 128 tok) | 90.9 (87.8-94.9) | 96.4 (95.4-96.7) | **+5.59 %** [-4.26, +15.45] | yes (`d128bb4c80ab8fa7`) | Within plan (+4 expert slots) |
| **decode** `steady1` (warm slot 1, 103 tok) | 95.5 (86.8-95.7) | 97.1 (88.9-97.2) | **+2.15 %** [-21.45, +25.75] | yes (`bb150e6538ff97e5`) | Within plan (+4 expert slots) |

- **Output SHAs:** 100 % identical between A and B across all 4 requests and all 3 rounds.
- **Expert cache hits per request (median across 3 rounds):**
  - `2000`: B `33,354` vs A `32,948` (**+406 hits** of 38,345).
  - `2000:write`: B `17,687` vs A `17,423` (**+264 hits** of 20,597).
  - `steady0`: B `36,433` vs A `35,997` (**+436 hits** of 42,155).
  - `steady1`: B `30,634` vs A `30,293` (**+341 hits** of 34,826).
- **Key finding vs Stage 2a:** In Stage 2a, cold-activating slot 1 allocated the full `--ctx` GTT buffer in one `hipHostMalloc`, costing `-19.9 %` to `-27.5 %` on `prefill@2000:write`. With Stage 2b's stepped 16K GTT allocation and 2 MiB VMM VRAM chunking, `prefill@2000:write` on slot-1 cold activation is **`+0.24 % [-0.07, +0.54]`** (`524.8-526.8 ms` vs `525.7-528.8 ms`), completely eliminating the cold-activation dip and justifying enabling `TONA_LAZY_SLOTS=1` by default when `TONA_KV_STEPPED=1`.

### Deterministic live growth and multi-step verification (`TONA_DETERMINISTIC=1`)

| Model / setup | Baseline SHAs | Stage 2b SHAs | Growth events verified |
|---|---|---|---|
| **Ornith 35B** (`qwen35moe`, `TONA_SEQS=4`, `--ctx 262144`) | `main`: `11074801a5e102e3`, `38c7f62b07b0d97e` | defaults: **identical**; forced multi-step (`TONA_KV_STEP_INIT=1024`, `TONA_KV_HOST=1`): **identical** | Defaults: `+46.1 MB VRAM VMM` per 3.1K req; forced multi-step: `+38.9 MB pinned GTT` live growth on slot 0 and lazy slot 1 (`3.1 / 3.1 GB` 100 % THP on overflow experts) |
| **Mini-Coder** (`qwen4exp` + MTP, `TONA_SEQS=2`, `--ctx 65536`, `TONA_KV_HOST=1`) | kill-switch (`stepped=0`, `vmm=0`, `lazy=0`): `b7765c1fefbdac83`, `15c3d2da9d780cab` | forced multi-step (`TONA_KV_STEP_INIT=1024`, `vmm=1`, `lazy=1`): **identical** | `69 GB` VA arena (2 MiB granule); live `+8.4 MB VRAM VMM, +14.2 MB pinned GTT` on slot 0 and lazy slot 1 (`5 MB VRAM / 9 MB pinned` initial vs `38 MB / 307 MB`) |

### Remaining outside-sandbox verification

- Run `scripts/ab.py --a hw-step1-gpu-ref --b dynamic-stage2b --workload ctx` on Coder IQ1_M + MTP Q8_0 (outside the workspace sandbox so the external part-2 GGUF symlink and `systemd-run --user` are accessible) and `scripts/gpu-status.sh` (`gpu-golden`) before merge.
