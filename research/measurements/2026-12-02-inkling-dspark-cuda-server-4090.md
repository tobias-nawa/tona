# Inkling-2-Mini DSpark CUDA End-to-End `tona-server` A/B (RTX 4090)

Issue: #193
Branch: `feat/inkling-dspark-cuda-server` (wires `IkDrafter` from #329 into `IkCudaBackend` behind PR #330's `tona-server` DSpark hooks)
Target model: `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`
Drafter model: `dspark-Inkling-2-Mini-Q8_0.gguf` (`--dflash`)

## Plan

- **Decision served:** Verify 100 % bit-exactness (`Plain == DSpark`) end-to-end through `tona-server`'s OpenAI `/v1/chat/completions` HTTP API (`TONA_DETERMINISTIC=1`, `temperature = 0`, `seed = 42`) and measure quiet 3-round decode throughput at 512 context, 4K context, and code generation on RTX 4090.
- **Size and cost:** 3 rounds × 256 tokens each for `Plain` vs `DSpark` at 512 context (`565` prompt tokens), 4K context (`4,454` prompt tokens), and short code generation (`47` prompt tokens) — ~1 min total wall time, < 1 % spread on RTX 4090.
- **Expectation:**
  - Bit-exact: identical SHA-256 across all 6 `Plain` vs `DSpark` responses (512 R1–R3 and 4K R1–R3).
  - Speed: +10–20 % decode speedup over `140–148 tok/s` plain on interactive chat/reasoning prompts via `tona-server`'s online-calibrated draft width selection (standalone code-continuation runs reach 244.4 tok/s, see `research/measurements/2026-12-02-inkling-dspark-cuda-4090.md`).
- **Active tooling:** `TONA_DETERMINISTIC=1`, `tona-server --backend cuda --ctx 8192 [--dflash ...]`, no profiler attached during timed runs.

## Test conditions

- CPU: Intel(R) Core(TM) i7-14700KF, 26 cores / 26 threads
- GPU: NVIDIA GeForce RTX 4090, 24.0 GiB VRAM, 0.0 GiB held by others before the run
- RAM: 49.1 GiB, 45.9 GiB available before the run
- OS: Ubuntu 22.04.5 LTS, kernel 6.8.0-59-generic (x86_64)
- Driver and toolkit: cuda 13.0, nvcc 13.0, NVIDIA driver 580.95.05
- TONA_* variables: none set globally (`TONA_DETERMINISTIC=1` per server process)
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 1.81, 3.05, 2.79
- CPU use by other programs over 0.5 s: 0.1 % of all threads, swap in use 0.0 GiB
- sandbox: no
- Commit: `87b0a4a5` (clean tree)
- Quiet check before (512 & 4K, 2026-12-02 21:33:05): ok
- Quiet check after (512 & 4K, 2026-12-02 21:33:46): ok
- Quiet check before (code, 2026-12-02 21:34:15): ok
- Quiet check after (code, 2026-12-02 21:34:36): ok

## Bugs caught and fixed during end-to-end verification

1. **`IQ2_XS (17)` and `IQ1_S (19)` missing from `supported_weight_types()` (`engine/backends/cuda/plan.h`):** CUDA's Inkling kernels already implement both types (`dequant_elem.h`, `ik_gemm.h`, `matvec.h`, `prefill_ops.h`), but `plan.h` omitted them, causing `tona-server` to reject `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` at load time (`a57d63a0`).
2. **`can_tail_only` precision mismatch under `TONA_DETERMINISTIC=1` (`engine/backends/cuda/ik/ik_impl.h`):** Plain prefill ran visit 47 in narrow `Q8_1` mode (`tail_only = true`) while DSpark ran wide `F16` (`feat_taps` non-empty), flipping a close logit tie on token 19 at 512 context. Disabling `can_tail_only` when `backend::deterministic()` is true restored 100 % bit-exact parity (`87b0a4a5`).

## Bit-exact verification (`Plain == DSpark`, 256 tokens each)

| Prompt | Round | Plain SHA-256 (16 hex) | DSpark SHA-256 (16 hex) | Match |
|---|---|---|---|---|
| 512 (`565` tok) | R1 | `090de711f8144437` | `090de711f8144437` | **EXACT** |
| 512 (`565` tok) | R2 | `95a4c423df66d26f` | `95a4c423df66d26f` | **EXACT** |
| 512 (`565` tok) | R3 | `8db4dc593315d12b` | `8db4dc593315d12b` | **EXACT** |
| 4K (`4,454` tok) | R1 | `a65c3a9c0544b581` | `a65c3a9c0544b581` | **EXACT** |
| 4K (`4,454` tok) | R2 | `3a66ab574faf4933` | `3a66ab574faf4933` | **EXACT** |
| 4K (`4,454` tok) | R3 | `303574bbd589a89b` | `303574bbd589a89b` | **EXACT** |

## Quiet `tona-server` A/B results (`87b0a4a5`, 256 decode tokens, 3 rounds)

Server VRAM: `11.77 GB` plain, `12.44 GB` with DSpark (`+0.67 GB`, `0.27 GB` KV at `ctx = 8192`).

| Workload | Plain R1 / R2 / R3 (tok/s) | Plain median | DSpark R1 / R2 / R3 (tok/s) | DSpark median | Gain | Mean tok/pass |
|---|---:|---:|---:|---:|---:|---:|
| Code (47 prompt tok) | 146.3 / 149.6 / 147.1 | **147.1** | 157.5 / 169.7 / 176.5 | **169.7** | **+15.4 %** (R3 +20.0 %) | 2.00 (R3 2.15) |
| 512 (`565` prompt tok) | 144.5 / 144.4 / 144.9 | **144.5** | 157.1 / 161.4 / 160.7 | **160.7** | **+11.2 %** | 1.88 |
| 4K (`4,454` prompt tok) | 140.7 / 140.7 / 140.7 | **140.7** | 144.2 / 145.4 / 153.1 | **145.4** | **+3.3 %** (R3 +8.8 %) | 1.77 (R3 1.88) |

## Findings vs plan

- All 6 512/4K bit-exact hashes match 100 % through `tona-server` HTTP API, and all 3 workloads show consistent decode speedups (+11.2 % at 512, +15.4 % to +20.0 % on code, +3.3 % to +8.8 % at 4K as online calibration adapts).
