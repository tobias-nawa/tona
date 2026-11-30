# CUDA M4a Deep `sm_120` Optimizations on RTX 5060 Ti 16 GB (`sm_120`, #40)

Verification and benchmark record for Milestone M4a (**Deep `sm_120` Optimizations on Ornith 35B**) of the NVIDIA CUDA
backend (`engine/backend/cuda/`, `cuda-sm120`) on official `Ornith-1.5-35B-Q4_K_M.gguf` (21.71 GB on 16 GB VRAM, 40
trunk layers + 1 embedded MTP layer), measured against [M3](2026-11-28-cuda-m3-mtp-prefill-rtx5060ti.md) and
`llama.cpp` b11876.

## Plan

- **Scope:**
  1. **Unit tests (CPU-only host build, `-DTONA_BACKEND_CUDA=OFF`):** Expanded `test_cuda_plan` (`host_embd` mapped
     embeddings, `borrow_prefill_scratch`, `borrow_layers`, `LruCache::invalidate_all()` / `has_empty()`) plus full
     `ctest -L unit` suite (88 tests).
  2. **A/B ablations prior to formal run (`f90d4167`):**
     - `TONA_CUDA_FLASH_TC=0` (M3 scalar prefill attention) vs `1` (M4a Tensor-Core FlashAttention-2 `m16n8k16`) at 16K.
     - `TONA_CUDA_L2_PERSIST=0` vs `1` (`cudaAccessPropertyPersisting` 20 MiB L2 window for DeltaNet recurrent state) at
       `ctx = 18000` across `B = 1, 2, 4, 8`; keep only if faster.
  3. **Gate 1 — Formal Tensor-Core FlashAttention-2 prefill (2K / 8K / 16K / 32K) & long-context plain decode
     (`tona-bolt-bench`, default `chunk = 2048`, `CUBLAS_COMPUTE_32F`):**
     - 2K (`2047` tok, 1 cold + 5 warm rounds, `ctx = 4096`)
     - 8K (`8191` tok, 1 cold + 5 warm rounds, `ctx = 10240`)
     - 16K (`16383` tok, 1 cold + 5 warm rounds, `ctx = 18000`) + 128-token plain 16K decode
     - 32K (`32767` tok, 1 cold + 3 warm rounds, `ctx = 34000`) + 64-token plain 32K decode
     - Comparison against M3 and `llama-bench` (`llama.cpp` b11876, `-ngl 99 -n 0 -t 16 -ncmoe 12`, including `pp32768`).
  4. **Gate 2 — Formal Speculative MTP vs Plain Decode (`tona-server --ctx 18000`, `TONA_DETERMINISTIC=1`):**
     - Same code & prose prompts as M3 (1 cold + 5 warm reps, `max_tokens = 200`, `temperature = 0`), verifying
       `Plain == MTP` bit-exact SHA-256 and measuring slot reclamation (`163 -> 173` slots/layer) and decode speedup.
     - 16K long-context speculative MTP (`16,829` prompt tokens, 128 generated tokens, cold + cached-prompt warm).
  5. **Gate 3 — Rule 3 Quality & Width Bit-Identity (`tona-check --prefill 42 --widths 42 --ref 12`,
     `TONA_CUDA_PREFILL_MIN=1`, `TONA_DETERMINISTIC=1`):**
     - Verify 12/12 initial decode top-1, 0 width mismatches (`--widths 42`), prefill `mean |d nll| < 0.01 nats` vs
       CPU FP32 oracle (`cpu/ref_qwen35moe.cpp`), and 16/16 post-prefill decode top-1 matches.
  - Expected duration: ~8 min on the remote RTX 5060 Ti VM.
- **Expectations (from [M3](2026-11-28-cuda-m3-mtp-prefill-rtx5060ti.md)):**
  - 16K prefill rises from M3's `1,150 tok/s` to `>= 1,550 tok/s` (`+35 %+`), closing the quadratic drop from 2K.
  - 32K prefill stays `>= 1,400 tok/s` (`+50 %+` vs `llama.cpp -ncmoe 12` `941.7 tok/s`).
  - `ctx = 18000` expert slots rise by `+10` slots/layer, lifting plain code decode above `100 tok/s`, speculative MTP
    code decode above `130 tok/s`, and 16K plain decode above `85 tok/s` via `kAttnSplits = 64`.
  - Rule 3 `mean |d nll|` stays `< 0.01 nats` and `Plain == MTP` stays 100 % bit-exact.
- **Active tooling:** `nvcc 13.2` (`-arch=sm_120`, `-O3`), `g++-14`, `libcublasLt.so.13` (`dlopen`), `CUDA_VISIBLE_DEVICES=0`,
  `OMP_NUM_THREADS=16`, `TONA_BACKEND=cuda`, `TONA_CUDA_FLASH_TC=1` (default), `TONA_CUDA_HOST_EMBD=1` (default),
  `TONA_VRAM_RESERVE_MB=512` (headless default).

## Test conditions

From `python3 tools/hw_report.py` on the headless Linux CUDA machine (commit `0ce5813`, clean tree):

- CPU: AMD EPYC 7742 64-Core Processor, 64 cores / 128 threads (AVX2)
- GPU: NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM, 0.0 GiB held by others before the run (`CUDA_VISIBLE_DEVICES=0`,
  PCIe 4.0 x8, 36 SMs, 32 MiB L2, 20 MiB max persisting L2, 99 KiB opt-in shared memory)
- RAM: 503.5 GiB, 370.2 GiB available before the run
- OS: Ubuntu 24.04.5 LTS, kernel 6.8.0-138-generic (`x86_64`)
- Driver and toolkit: CUDA 13.2, `nvcc 13.2`, NVIDIA driver `595.104.02`
- `TONA_*` variables: `TONA_BACKEND=cuda` (explicit overrides noted per gate)
- cgroup limits: `MemoryMax=241.7G`, `MemorySwapMax=0.0G`
- Load average (1, 5, 15 min): `1.77, 1.30, 1.52`
- CPU use by other programs over 0.5 s: `0.0 %` of all threads, swap in use `0.0 GiB`
- Quiet check before the run: `ok` (`2026-11-28 23:38:22`)
- Quiet check after the run: `ok` (`2026-11-28 23:45:58`)

## Implementation summary

- **Tensor-Core FlashAttention-2 (`kernels/flash_attn_tc.h`, `prefill.cu`):**
  - Replaces scalar FP32 warp loops in `k_gqa_prefill_256<16>` with `k_gqa_prefill_tc_256`: `BM = 64` (4 warps / 128
    threads), `BN = 32`, `HD = 256`, `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`, `ldmatrix` (`x4` for Q, `x2`
    for K, `x2.trans` for V).
  - Packs `s_q[64][256]` + reused `s_kv[32][256]` into exactly 48 KiB static shared memory with 16-byte XOR swizzle
    (`col ^ ((row & 7) << 3)`), achieving zero bank conflicts and **2 blocks/SM** occupancy on `sm_120`.
  - Converts FP32 softmax probabilities `P` directly in registers (`__floats2half2_rn`) into `m16n8k16` operand-A
    fragments (zero shared-memory roundtrip), skips strictly-masked causal KV tiles, runs branchless interior tiles, and
    launches `grid = (n_head, ceil(T / 64))` so all 8 GQA heads sharing a `kvh` hit the 32 MiB L2 cache concurrently.
- **VRAM Reclamation (`plan.h`, `weights.h`/`cu`, `prefill.h`/`cu`/`_moe.cu`, `offload.h`/`cu`, `device.h`):**
  - **Aliased prefill workspace pool:** Merges 18 separate `PrefillEngine` device buffers (`426 MiB`) into one aliased
    phase-union workspace (`~234 MiB`) and reuses dead `[xn_f32 .. y0)` inside `compute_chunk_nll` (zero temporary
    `cudaMalloc`).
  - **Zero-static-pool tail-layer borrowing:** In offloaded mode, `Weights` packs the last `borrow_layers` (1 layer on
    16 GB Ornith) expert arena contiguously in `borrow_arena_`; `PrefillEngine` borrows it during `run()` (keeping only
    the 32 MiB `cuBLASLt` workspace permanently allocated), `OffloadEngine::evict_tail_layers` invalidates only that
    layer's `LruCache`, and empty-slot refills boost to `fill_k = 8` on `copy_stream_` right after prefill.
  - **Zero-copy mapped pinned `tok_embd_` (`TONA_CUDA_HOST_EMBD=1`):** Moves `417 MB` (`398 MiB`) `tok_embd_` into
    `cudaHostAllocMapped` host RAM when offloaded (100 % CUDA-Graph compatible, 1-8 rows read per pass).
  - **Tight decode scratch budget (`kDecodeScratchBytes = 32 MiB`, down from `128 MiB`):** Keeps `512 MiB` headless
    reserve (`kVramReserveBytes`) to safely hold all 960 CUDA Graph execs under `--widths 42` + `--prefill 42`.
  - Net result at `ctx = 18000` + MTP: expert slots rise from **`163` -> `173` slots/layer (`+400` experts in VRAM)**,
    raising warm server hit rate from `96.3 %` -> `97.3 %` (`-23 %` CPU misses).
- **Decode GQA Bandwidth & Offload Hygiene (`kernels/attn.h`, `offload.cu`):**
  - Raised `kAttnSplits` from `16` (`32` blocks < 36 SMs) to **`64`** (`128` blocks = `3.55` blocks/SM) and switched
    shared-memory staging from FP32 `TileC = 8` to **F16 `TileC = 16`** with fast early-exit on empty splits (fixed
    split count preserves bit-identity across `B = 1..8`).
  - Pre-allocated `miss_pos_` in `OffloadEngine` (removes 40 heap allocations per decode pass).
- **Rejected optimization — L2 Persistence (`TONA_CUDA_L2_PERSIST=1`):**
  - Pinning 20 MiB of the 32 MiB L2 for DeltaNet recurrent states (`63 MiB` total) measured `-0.9 %` at `B = 2`,
    `-2.3 %` at `B = 4`, and `-4.4 %` at `B = 8` (`332.71 -> 318.18 tok/s`) by starving batch weight reuse; dropped
    before the formal commit (`0ce5813`).

## Results

### 1. Unit tests (`ctest -L unit`)

- Local CPU-only build (`-DTONA_BACKEND_CUDA=OFF`): **88/88 passed** (`0` failed, `1` skipped `uring`), including
  expanded `test_cuda_plan`.
- Remote CUDA machine (`0ce5813`): `test_cuda_plan` -> `cuda plan: ok`.

### 2. Formal Tensor-Core FlashAttention-2 Prefill (2K / 8K / 16K / 32K) & Long-Context Plain Decode

| Prompt | M4a Cold (prefill tok/s) | M4a Warm Median (range) | M3 Prefill | `llama.cpp` `-ncmoe 12` | M4a vs M3 | M4a vs `llama.cpp -ncmoe 12` |
|---|---|---|---|---|---|---|
| **2K** (`2047` tok, 5 warm) | 1,593 | **1,770** (`1,770-1,771`) | 1,657 | 992.41 ± 8.04 | **+6.8 %** | **+78.4 %** (`6.23x` M2) |
| **8K** (`8191` tok, 5 warm) | 1,728 | **1,776** (`1,775-1,776`) | 1,413 | 980.48 ± 4.70 | **+25.7 %** | **+81.1 %** (`4.34x` CPU-MoE) |
| **16K** (`16383` tok, 5 warm) | 1,692 | **1,711** (`1,711-1,714`) | 1,149.5 | 967.22 ± 0.81 | **+48.8 %** | **+76.9 %** |
| **16K Server w/ MTP KV** (`16,829` tok) | **1,809** (`9.301 s`) | — | 1,227 | 967.22 ± 0.81 | **+47.4 %** | **+87.0 %** |
| **32K** (`32767` tok, 3 warm) | 1,584 | **1,591** (`1,591-1,592`) | — | 941.66 ± 3.26 | — | **+69.0 %** |

- Isolated 16K A/B on the same M4a build (`f90d4167`): `TONA_CUDA_FLASH_TC=0` (scalar) `1,156 tok/s` (`14.174 s`) ->
  `TONA_CUDA_FLASH_TC=1` (Tensor-Core FlashAttention-2) **`1,712 tok/s` (`9.568 s`, `+48.1 %`, `4.61 s` saved)**.
- **Plain long-context decode (`tona-bolt-bench`, width 1, no drafter):**
  - 2K: `91.49 tok/s` (M3 `90.61`, `+1.0 %`, identical `generated ids hash` `48a7eb32a95c1a11`)
  - 8K: `85.80 tok/s` (M3 `81.47`, **`+5.3 %`**, identical `generated ids hash` `b241b32e30798e58`)
  - **16K (128 tok):** **`87.88 tok/s`** (M3 `77.48`, **`+13.4 %`**, 89.4 % hits)
  - **32K (64 tok):** **`77.47 tok/s`** (matches M3's 16K decode at 2x the context length)

### 3. Formal Speculative MTP vs Plain Decode (`tona-server --ctx 18000`, `TONA_DETERMINISTIC=1`)

Server config: `Ornith-1.5-35B-Q4_K_M.gguf`, `n_ctx = 18000`, **`173/256` expert slots/layer** in VRAM (`15.83 GiB`
VRAM, `0.57 GiB` F16 KV in VRAM, `19.79 GiB` pinned RAM including mapped `tok_embd_`, `0` yields).

| Workload (`max_tokens = 200`, 5 warm reps) | M4a Plain (`TONA_SPEC_OFF=1`) server `dec_tps` median (range) | M4a Speculative MTP server `dec_tps` median (range) | Client wall median (Plain -> MTP) | M3 MTP `dec_tps` | `tokens_per_pass` (M4a MTP) | M4a MTP vs M4a Plain / vs M3 MTP | Output SHA-256 (`Plain == MTP`) |
|---|---|---|---|---|---|---|---|
| **Code** (warm, 5 reps) | **101.21** (`101.00-101.56`) | **133.88** (`133.00-134.37`) | 101.11 -> **133.67** tok/s | 124.83 | **2.65** (`2.62-2.69`) | **+32.3 %** / **+7.2 %** | `ad3deb9745a32da7` (**bit-exact**) |
| **Code** (cold, 1 rep) | 87.85 | **114.69** | 77.44 -> **96.31** tok/s | 110.17 | **2.62** | **+30.6 %** / **+4.1 %** | `ad3deb9745a32da7` (**bit-exact**) |
| **Prose** (warm, 5 reps) | **108.58** (`108.50-110.19`) | **118.67** (`116.05-123.67`) | 108.44 -> **118.50** tok/s | 117.49 | **1.95** (`1.93-1.97`) | **+9.3 %** / **+1.0 %** | `445a9c8795ad205a` (**bit-exact**) |
| **16K long context** (`16,829` prompt, 128 out) | 87.88 (`tona-bolt-bench` plain 16K) | **89.07** cold / **99.04** cached-prompt | 94.37 tok/s cached wall | 97.17 | **1.88** (cold `1.91`) | **+12.7 %** vs plain / **+1.9 %** vs M3 | `82114e900dec7d6b` (exact across cold/cached) |

- Note on SHA vs M3: changing `kAttnSplits` from 16 to 64 changes the split-K FP32 attention combine reduction order by
  1 ULP across 200 tokens, so M4a's greedy SHA differs from M3 while remaining **100 % bit-exact between `Plain` and
  `Speculative MTP`** (`ad3deb9745a32da7` code, `445a9c8795ad205a` prose) and across all pass widths `B = 1..8`.
- Even at `ctx = 18000` with MTP resident, M4a speculative code decode (`133.88 tok/s`, peak `134.37 tok/s`) is
  **`+19.2 %` faster than `llama.cpp -ncmoe 10` (`112.36 tok/s`)** and **`+15.7 %` faster than M2 plain decode at
  `ctx = 2048` (`115.72 tok/s`)**.
- Session totals across all 14 `[mtp]` requests: `2,645` generated tokens in `1,203` trunk passes (`2.20 tok/pass`),
  `2,615` MTP draft passes, **`97.3 %` expert cache hit rate** (`1,205,644` hits / `33,716` misses), **`0` yields**.

### 4. Rule 3 Quality & Width Determinism (`tona-check --prefill 42 --widths 42 --ref 12`, `TONA_CUDA_PREFILL_MIN=1`)

| Check | Result | Gate |
|---|---|---|
| Initial decode vs CPU FP32 oracle (`12` steps) | **12/12** top-1 equal (`rel 7.05e-02`) | 12/12 (`<= 0.10`) |
| Width & save-point determinism (`--widths 42`, `TONA_DETERMINISTIC=1`) | **23 passes, 107 rows, 0 not bit-identical** | 0 diffs |
| **Tensor-Core FlashAttention-2 prefill `mean \|d nll\|` vs CPU FP32 oracle (`12` tokens)** | **`2.622e-03` nats** (M3 scalar: `2.702e-03`; decode int8: `7.700e-02`) | **`< 0.01` nats** |
| Post-prefill decode vs CPU FP32 oracle (`31` prefilled + `16` steps) | **16/16** top-1 equal (`rel 7.53e-02`) | 16/16 (`<= 0.10`) |

### 5. L2 Persistence A/B Ablation (Dropped)

| Mode (`Ornith`, `ctx = 18000`, `prompt 128`, `gen 128`) | `B = 1` warm (tok/s) | `B = 2` (tok/s / ms) | `B = 4` (tok/s / ms) | `B = 8` (tok/s / ms) | Verdict |
|---|---|---|---|---|---|
| `TONA_CUDA_L2_PERSIST=0` (default) | 111.78 | **162.33** (`12.32 ms`) | **236.03** (`16.95 ms`) | **332.71** (`24.04 ms`) | Kept |
| `TONA_CUDA_L2_PERSIST=1` (20 MiB DeltaNet window) | 111.99 (`+0.2 %`) | 160.91 (`-0.9 %`) | 230.62 (`-2.3 %`) | 318.18 (`-4.4 %`) | Dropped |

## Findings & next steps (M4b)

1. **Prefill now flat at ~1,710–1,780 tok/s from 2K through 16K (and 1,591 tok/s at 32K):** Tensor-Core
   FlashAttention-2 eliminated the quadratic attention bottleneck (`+48.8 %` at 16K), placing Ornith prefill squarely at
   the PCIe 4.0 x8 expert-streaming ceiling (`+69–87 %` faster than `llama.cpp -ncmoe 12`).
2. **VRAM reclamation lifted `ctx = 18000` decode across the board:** `+10` expert slots/layer + `kAttnSplits = 64`
   lifted plain code decode `+8.8 %` (`93.1 -> 101.2 tok/s`), speculative MTP code decode `+7.2 %` (`124.8 -> 133.9`),
   and 16K plain decode `+13.4 %` (`77.5 -> 87.9 tok/s`).
3. **Next milestone (M4b):** Add `nemotron_h_moe` (Bolt 74B) and/or `qwen4exp` (Coder IQ1_M + external MTP) support on
   the CUDA backend.
