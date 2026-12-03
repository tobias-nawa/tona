# Inkling-2-Mini CUDA Performance Turbo on RTX 4090 (Refs #193)

Question: do exact-BF16 storage for loop controllers and MoE routers (lever 2 of `research/77-inkling-speed.md`),
fused RMSNorm+F16 conversion on wide prefill, zero-sync pinned host input/logit transfers, narrow `n <= 8` CUDA Graphs,
and last-visit tail-only MoE prefill (lever 6) speed up Inkling-2-Mini on CUDA while remaining 100 % bit-exact?

### Test conditions

- CPU: Intel(R) Core(TM) i7-14700KF, 26 cores / 26 threads
- GPU: NVIDIA GeForce RTX 4090, 24.0 GiB VRAM, 0.0 GiB held by others before the run
- RAM: 49.1 GiB, 47.1 GiB available before the run
- OS: Ubuntu 22.04.5 LTS, kernel 6.8.0-59-generic (x86_64)
- Driver and toolkit: cuda 13.0, nvcc 13.0, NVIDIA driver 580.95.05
- TONA_* variables: none set (except `TONA_IK_MAX_PASS=2048` on 4K prefill and `TONA_DETERMINISTIC=1` on hash checks)
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 0.41, 1.44, 2.31
- CPU use by other programs over 0.5 s: 0.1 % of all threads, swap in use 0.0 GiB
- sandbox: no
- Commit: `22143a3` (against `origin/main` `13d1d7ec`)
- Model: `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, 10.6 GiB
- Quiet check before (2026-12-02 18:38:55): ok
- Quiet check after (2026-12-02 18:42:56): ok

## Plan (written before the run)

- **Scope:** Interleaved A/B (`BASE` = `origin/main` `13d1d7ec` vs `TURBO` = `perf/inkling-cuda-turbo` `22143a3`), both
  Release builds (`-DTONA_PORTABLE_X86=ON -DTONA_BACKEND_CUDA=ON -DTONA_CUDA_ARCHS=89`) on the same GPU and file
  (`Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`):
  1. Bit-exactness (`TONA_DETERMINISTIC=1`): SHA-256 of `--last 8` logits on 512 tokens, and FNV64 of `--wide-hash --prefill 2048` on 4,096 tokens.
  2. Decode speed (`tona-ik-dump --time 128 --prefill W --ctx 8192`) at 512 (`W=512`) and 4,096 (`W=2048`) tokens, 3 interleaved rounds.
  3. Prefill speed (`tona-ik-dump --prefill W --ctx 8192`, round 2) at 512 (`W=512`) and 4,096 (`W=2048`) tokens, 3 interleaved rounds.
  4. All 12 Inkling unit & GPU tests (`ctest -R "cuda_ik|cuda_dense|inkling"`), including new BF16 controller, BF16 router, and fused RMSNorm+Q8 tests.
- **Expectation:** Exact 0-bit diff on narrow and wide hashes; +2 to +4 % prefill gain from BF16 3-MMA row GEMM + fused F16 norm + last-visit tail-only MoE; decode parity or small gain on 1,008 GB/s RTX 4090 (where decode is latency-bound; larger +2.5 to +3 % decode gain expected on 427 GB/s RTX 5060 Ti from -141.5 MB/tok controller+router traffic). Tolerance: 1 %.
- **Size:** Decision is whether to merge `perf/inkling-cuda-turbo` for #193. Spread on this machine is < 0.3 %, so 3 interleaved rounds resolve a 1 % difference cleanly (~4 min total).
- **Active tooling:** none during timed runs (`TONA_IK_PROF=2 TONA_IK_GRAPH_OFF=1` used only in the separate diagnostic pass).

## Finding during iteration (Rule 2: why narrow Q8 fusion was dropped)

In `75c931bf`, fusing Q8 quantization into `k_ik_rmsnorm`, `k_ik_rmsnorm3`, and `k_ik_depth_mix` cut CUDA Graph nodes from
`1,328` to `1,231` (-97 launches/token) and sped up eager decode (`TONA_IK_GRAPH_OFF=1`: `81.63 -> 84.10 tok/s`), but
**slowed CUDA Graph decode by `0.09 ms/tok`** (`144.22 -> 142.21 tok/s`, `6.77 -> 6.86 ms/tok`).

Profiling with `TONA_IK_GRAPH_OFF=1 TONA_IK_PROF=2` isolated the cause:
- `k depth mix`: `1.119 -> 1.235 ms` (`+0.116 ms`)
- `k rmsnorm`: `0.421 -> 0.525 ms` (`+0.104 ms`)
- Cause: for `n_tok = 1`, `k_ik_rmsnorm` and `k_ik_depth_mix` launch only 1–3 blocks, so fusing `ik_quant_warp` serialized 9 warp reductions on 1 SM, whereas `launch_quantize_q8` spreads 72 warps across 72 SMs in parallel (and has negligible launch cost inside a CUDA Graph).

Fix (`22143a3`): keep fused F16 conversion (`__float2half`, zero warp shuffles, `nt` blocks) on wide prefill (`wide_pass == true`), and keep 72-SM parallel `launch_quantize_q8` on narrow decode (`wide_pass == false`).

## Results (`22143a3` vs `13d1d7ec`)

### Exactness & Unit Tests

- **Narrow 512 `--last 8` (`TONA_DETERMINISTIC=1`):**
  - BASE:  `b12d675f4711485bbb6ee286878ae042df2d0a1275c5ea422cca9a32456f980d`
  - TURBO: `b12d675f4711485bbb6ee286878ae042df2d0a1275c5ea422cca9a32456f980d` (**bit-identical**)
- **Wide 4,096 `--wide-hash --prefill 2048` (`TONA_DETERMINISTIC=1`):**
  - BASE:  `d266ca539a13313d`
  - TURBO: `d266ca539a13313d` (**bit-identical**)
- **GPU & host tests:** 12/12 passed (`ref_inkling_ops`, `inkling2_loop`, `chat_inkling`, `cuda_ik_gemm`, `cuda_ik_expert_gemm`, `cuda_dense_gemm`, `cuda_ik_conv`, `cuda_ik_attn`, `cuda_ik_mix`, `cuda_ik_quant`, `cuda_ik_moe`, `cuda_ik_head`).
- **GGUF BF16 audit:** 100 % of `loop_*_ctrl_{down,gain,forget}.weight` and `ffn_gate_inp.weight` F32 tensors have zero low-16 bits (-141.5 MB VRAM and -141.5 MB/token decode traffic).

### Prefill (batched, tok/s, 3 interleaved rounds)

| Prompt | Chunk | BASE (rounds) | BASE mean | TURBO (rounds) | TURBO mean | Delta |
|---|---|---|---|---|---|---|
| 512 | 512 | 3397.5 / 3402.2 / 3394.1 | 3,397.9 | 3497.1 / 3499.8 / 3496.7 | 3,497.9 | **+2.94 %** |
| 4,096 | 2,048 | 5445.5 / 5449.3 / 5444.2 | 5,446.3 | 5572.1 / 5577.8 / 5574.4 | 5,574.8 | **+2.36 %** |

### Decode (128 tokens after prompt, tok/s, 3 interleaved rounds)

| Prompt | BASE (rounds) | BASE mean | TURBO (rounds) | TURBO mean | Delta |
|---|---|---|---|---|---|
| 512 | 144.20 / 143.82 / 143.30 | 143.77 | 143.73 / 143.70 / 143.30 | 143.58 | -0.1 % (within spread) |
| 4,096 | 138.73 / 139.73 / 139.68 | 139.38 | 138.88 / 139.06 / 139.04 | 138.99 | -0.3 % (within spread) |

Reading against the plan: both prefill cells (+2.94 % at 512, +2.36 % at 4K) match the +2 to +4 % expectation cleanly with < 0.2 % spread, and decode is at parity on the latency-bound RTX 4090 while cutting 141.5 MB of VRAM and 141.5 MB/tok of weight traffic.
