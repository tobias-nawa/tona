# Inkling-2-Mini (IQ3_S) — CUDA Zero-Copy MoE Host-RAM Offload Verification (2026-12-03)

## Plan

- **Decision served:** Verify that `engine/backends/cuda/ik/` zero-copy MoE host-RAM expert offload (`exp_ptrs` per-layer device pointer table + `PinnedBuf::alloc_mapped`) enables `Inkling-2-Mini` on 12 GB and 8 GB NVIDIA GPUs with 100 % bit-exact output (`24 GB == 12 GB == 8 GB`), preserves the 100 % VRAM fast path on 16/24 GB GPUs (`exp_ptrs == nullptr`), and passes all 18 CUDA ctests.
- **Scope:**
  1. Full CUDA test suite (`ctest -R cuda`, 18 tests including `test_inkling_cuda_plan`).
  2. Live RTX 4090 (`cuda-sm89`) `tona-check` (`TONA_DETERMINISTIC=1`) against CPU reference (`10/10` top-1).
  3. Live `tona-server` 512-token and 4096-token runs at `24 GB` (full VRAM), `TONA_VRAM_GB=12` (12 GB offload), and `TONA_VRAM_GB=8` (8 GB offload), verifying bit-identical outputs across all three VRAM tiers.
- **Size:** 3 VRAM caps (`24 GB`, `12 GB`, `8 GB`) on the same deterministic prompt to prove placement-invariant bit-identity and measure baseline decode/prefill throughput per tier.
- **Expectation:**
  - `24 GB`: 100 % VRAM resident (`0 GB` host RAM), decode ~135–145 tok/s, 4K prefill ~3,400–3,600 tok/s.
  - `12 GB`: ~1 GB cold experts spilled to mapped host RAM, decode ~45–65 tok/s, 100 % bit-identical to 24 GB.
  - `8 GB`: ~5 GB cold experts spilled to mapped host RAM, decode ~12–20 tok/s, 100 % bit-identical to 24 GB.
- **Active tooling:** `TONA_DETERMINISTIC=1`, `TONA_VRAM_GB={24,12,8}`, CUDA Graph capture enabled (`use_graph = true`), no profilers enabled.

### Test conditions

- GPU: NVIDIA GeForce RTX 4090 (`cuda-sm89`, 24.0 GiB VRAM, 0.03 GiB held by others before the run)
- RAM: 62.7 GiB host RAM
- OS: Ubuntu 24.04.5 LTS, kernel 6.8.0-138-generic (x86_64)
- Driver and toolkit: nvcc 13.4, NVIDIA driver 615.71.09
- TONA_* variables: `TONA_DETERMINISTIC=1` (`TONA_VRAM_GB=12` and `TONA_VRAM_GB=8` for the simulated 12 GB / 8 GB runs)
- Commit: `001aa6e0` (rebased cleanly onto `main` + `kWorkspace` 640 -> 256 MiB fix in `338461b1`)
- Quiet check before: ok
- Quiet check after: ok

## Results

### 1. Correctness & Unit Tests

- **CUDA ctests:** **18/18 passed** on RTX 4090 (`cuda-sm89`), including `test_inkling_cuda_plan`.
- **CPU reference cross-check:** **10/10 top-1 identical** to CPU oracle.
- **Placement-invariant bit-identity (`TONA_DETERMINISTIC=1`):** **`24 GB == 12 GB == 8 GB: True`** (identical generated token sequences across full-VRAM and both zero-copy host-RAM offload tiers).

### 2. Throughput by VRAM Tier (RTX 4090 `cuda-sm89`, `Inkling-2-Mini-IQ3_S.gguf`)

| VRAM tier | VRAM used | Mapped host RAM | Decode (512 / 4K) | Prefill (4K) | Bit-exact vs 24 GB |
|---|---|---|---|---|---|
| 24 GB (100 % VRAM fast path) | 11.77 GB | 0.0 GB | **141.74 / 137.59 tok/s** | **3,495.8 tok/s** | baseline |
| 12 GB (`TONA_VRAM_GB=12`) | 10.22 GB | 1.0 GB | **56.20 / 54.85 tok/s** | **323.7 tok/s** | True (100 %) |
| 8 GB (`TONA_VRAM_GB=8`) | 6.21 GB | 5.1 GB | **15.26 / 15.23 tok/s** | **84.8 tok/s** | True (100 %) |

## Reading against the plan

- All three VRAM tiers matched the planned expectations: 24 GB retains full-VRAM speed (`141.74 tok/s` decode, `3,495.8 tok/s` prefill) with zero overhead (`exp_ptrs == nullptr`), while 12 GB (`56.20 tok/s`) and 8 GB (`15.26 tok/s`) run cleanly with CUDA Graphs active and 100 % bit-identical tokens.
- Removing the `kWorkspace` + `res_mb` double-counting (`640 MiB -> 256 MiB`) frees an additional `384 MiB` of VRAM on 8 GB and 12 GB cards for extra resident expert slots.
