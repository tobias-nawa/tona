# RTX 4060 Ti 8 GB CUDA Inkling-2-Mini (+ DSpark) MoE Offload Benchmark (2026-12-03)

Issue: #363. Branch measured: `feat/inkling-cuda-offload-opt` (`0fa05f8`, PR #369).
Model: `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (11.43 GB, 24 physical layers / 48 visits, 128 experts/layer, 8 active/token) + optional drafter `dspark-Inkling-2-Mini-Q8_0.gguf` (386 MiB).

## Test conditions

- CPU: Intel(R) Core(TM) i7-7700K CPU @ 4.20GHz, 4 cores / 8 threads
- GPU: NVIDIA GeForce RTX 4060 Ti, 8.0 GiB VRAM, 0.0 GiB held by others before the run
- GPU: NVIDIA 10de:2803
- RAM: 31.3 GiB, 29.0 GiB available before the run
- OS: Ubuntu 24.04.5 LTS, kernel 5.15.0-140-generic (x86_64)
- Driver and toolkit: cuda 12.8, nvcc 12.8, NVIDIA driver 570.153.02
- TONA_* variables: `TONA_DETERMINISTIC=1` (default VRAM reserve, no `TONA_VRAM_GB` override)
- cgroup limits of this shell: `MemoryMax=21.2G, MemorySwapMax=0.0G`
- Load average (1, 5, 15 min): 3.02, 5.62, 4.83 (settled before measured run; `quiet_check.py` `ok` before and after)
- CPU use by other programs over 0.5 s: 0.2 % of all threads, swap in use 0.01 GiB
- sandbox: yes (`/.dockerenv` exists)
- Commit: `0fa05f8` (clean tree)
- Quiet check before (2026-12-03 19:53:35): ok
- Quiet check after (2026-12-03 20:12:21): ok

## Plan (written before the run)

- Scope: `tona-server --backend cuda --ctx 8192` with `TONA_DETERMINISTIC=1` on a real 8 GB RTX 4060 Ti (`sm_89`), comparing:
  1. **Plain** (no drafter)
  2. **+ DSpark** (`--dflash dspark-Inkling-2-Mini-Q8_0.gguf`)
  across 3 rounds per arm on a short code prompt (`697` tokens, `200` generated) and a long code prompt (`5,179` tokens, `200` generated), using unique round prefixes so prefill runs cold on every round.
- Size and duration: 3 rounds × 2 prompts × 2 arms (~18 min total) to measure real-hardware 8 GB VRAM fit, load time, decode/prefill throughput with spread, and `Plain == DSpark` determinism.
- Expectation:
  - Both Plain and + DSpark load cleanly on 8 GB VRAM with zero OOM (previously OOM before #369).
  - Plain places ~65–72/128 experts/layer in VRAM; + DSpark places ~58–65/128 experts/layer in VRAM (640 MiB drafter budget).
  - Under uncached PCIe 3.0 zero-copy `cudaHostAllocMapped` reads (~45–52 % of experts in host RAM), decode is PCIe-bandwidth-bound (~6–15 tok/s) and prefill is ~30–80 tok/s, with Plain matching or beating DSpark because verify passes amplify uncached host-RAM expert reads.
- Active tooling: `TONA_DETERMINISTIC=1`, default VRAM reserve, CUDA 12.8 build (`-DTONA_BACKEND_CUDA=ON -DTONA_CUDA_ARCHS=89 -DTONA_MARCH=x86-64-v3`).

## Result

### Memory footprint (`--ctx 8192`, KV 0.27 GB in VRAM)

| Arm | Experts in VRAM / layer | VRAM used | Host RAM pinned | Load time |
|---|---|---|---|---|
| Plain (no drafter) | `70 / 128` (54.7 %) | `6.95 GB` (peak `7,230 / 8,188 MiB`) | `4.32 GB` | `21.9 s` |
| + DSpark (`dspark-Inkling-2-Mini-Q8_0.gguf`) | `61 / 128` (47.7 %) | `6.95 GB` | `4.98 GB` | `14.3 s` |

### Throughput (3 rounds, greedy, `TONA_DETERMINISTIC=1`)

| Arm | Prompt tokens | Decode median (per round) | Prefill median (per round) |
|---|---|---|---|
| Plain | `697` | **8.83 tok/s** (`8.83 / 8.82 / 8.87`) | **39.3 tok/s** (`39.3 / 39.1 / 40.0`) |
| Plain | `5,179` | **8.93 tok/s** (`8.90 / 9.03 / 8.93`) | **50.0 tok/s** (`49.7 / 50.0 / 50.1`) |
| + DSpark | `697` | **6.79 tok/s** (`6.90 / 6.79 / 6.79`) | **34.9 tok/s** (`34.8 / 35.0 / 34.9`) |
| + DSpark | `5,179` | **6.91 tok/s** (`6.89 / 6.96 / 6.91`) | **44.1 tok/s** (`44.1 / 44.1 / 44.1`) |

- Determinism: `Plain == DSpark` across all 3 rounds on both prompt lengths (stable across all rounds).
- All metrics within expectation.

## Findings

1. **Zero-OOM 8 GB CUDA enablement confirmed on real hardware**: both Plain (`70/128` VRAM experts, `6.95 GB` VRAM) and + DSpark (`61/128` VRAM experts, `6.95 GB` VRAM) run cleanly on an 8 GB RTX 4060 Ti with `--ctx 8192` and default reserve (previously OOM).
2. **Plain beats DSpark under PCIe 3.0 zero-copy offload**: Plain (`8.83 / 8.93 tok/s` decode, `39.3 / 50.0 tok/s` prefill) is **1.30× faster** than + DSpark (`6.79 / 6.91 tok/s` decode, `34.9 / 44.1 tok/s` prefill), matching the RTX 4070 12 GB PCIe 3.0 finding (`2026-12-03-cuda-rtx4070-12gb-inkling-offload.md`). Two causes compound: DSpark displaces 9 VRAM expert slots per layer (`70 -> 61`), and multi-token verify passes multiply uncached PCIe 3.0 `cudaHostAllocMapped` expert reads.
3. **Next speed lever for 8/12 GB CUDA**: adding an LRU VRAM expert cache or CPU-side expert execution (as used by `Ornith 1.5 35B`, which reached `39.32 tok/s` decode on this same 8 GB GPU in `2026-12-03-cuda-rtx4060ti-8gb.md`) avoids uncached PCIe 3.0 re-reads across Inkling's 3× looped middle layers.
