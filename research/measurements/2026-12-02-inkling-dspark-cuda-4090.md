# Inkling-2-Mini DSpark Drafter on CUDA (RTX 4090)

Issue: #193 (parent: #49)
Branch: `feat/inkling-dspark-cuda` (from `perf/inkling-cuda-turbo` @ `45f5decb`)
Target model: `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`
Drafter model: `dspark-Inkling-2-Mini-Q8_0.gguf` (503.9 MiB, Apache-2.0; 3-layer `dflash` GQA backbone with SWA `[true, false, true]` window 1025, `d = 2304`, `ff = 9216`, `nh = 24`, `nkv = 8`, `hd = 128`, `target_layers = [5, 23, 41, 48]`, `markov_rank = 256`, `block_size = 8`, sharing target `output.weight` Q5_K in VRAM)

## Plan

- **Decision served:** Verify bit-exactness (`Plain == DSpark`, 0 diffs under `TONA_DETERMINISTIC=1`) and measure end-to-end greedy decode throughput of the CUDA DSpark drafter (`k = 3` / `w = 4` and `k = 7` / `w = 8`) vs plain `n = 1` CUDA decode on RTX 4090 at both 512-token and 4,096-token real prompts (`ids4096.txt` and its 512-token prefix).
- **Size and cost:**
  - Bit-exact verification: 128 tokens at 4K context (`k = 3`, `k = 7`) and 64 tokens at 512 context (`k = 3`, `k = 7`) — catches any tap-alignment, KV-ring, `commit_hist`, or RNN-head divergence in ~25 s.
  - Interleaved A/B: 3 interleaved rounds of `PLAIN`, `DSPARK k=3`, `DSPARK k=7` generating 256 tokens each at 4K and 512 contexts (~18 runs, ~3 min total). With RTX 4090 decode spread < 1 %, 3 rounds resolve a > 5 % speedup cleanly.
- **Expectation:**
  - Bit-exact: 0 token diffs across all 4 checks, identical `tok_hash` for `k = 3` and `k = 7`.
  - Speed (`w = 4` / `k = 3`): plain decode is ~138–143 tok/s (from `research/measurements/2026-12-02-inkling-cuda-turbo-4090.md`). With `mean_accept ~ 2.4` at 4K and `~ 3.5` at 512, draft cost ~1.6–1.8 ms/step and verify cost ~13 ms/step, expected throughput is ~155–165 tok/s at 4K (+12–19 %) and ~235–250 tok/s at 512 (+65–75 %).
- **Active tooling:** `TONA_DETERMINISTIC=1`, `TONA_IK_MAX_PASS=2048`, `tona-ik-dump` (`--time`, `--dspark`, `--draft-k`, `--dspark-check`), `ctest -R "cuda_ik|cuda_dense|inkling"`, no profiler attached during timed runs.

## Test conditions

- CPU: Intel(R) Core(TM) i7-14700KF, 26 cores / 26 threads
- GPU: NVIDIA GeForce RTX 4090, 24.0 GiB VRAM, 0.0 GiB held by others before the run
- RAM: 49.1 GiB, 47.2 GiB available before the run
- OS: Ubuntu 22.04.5 LTS, kernel 6.8.0-59-generic (x86_64)
- Driver and toolkit: cuda 13.0, nvcc 13.0, NVIDIA driver 580.95.05
- TONA_* variables: none set globally (`TONA_DETERMINISTIC=1 TONA_IK_MAX_PASS=2048` per command)
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 1.2, 0.8, 1.13
- CPU use by other programs over 0.5 s: 0.2 % of all threads, swap in use 0.0 GiB
- sandbox: no
- Commit: `7ee9e9d8` (clean tree)
- Quiet check before (2026-12-02 19:13:46): ok
- Quiet check after (2026-12-02 19:17:17): ok

## Unit and GPU kernel tests

`ctest --output-on-failure -R "cuda_ik|cuda_dense|inkling"`: **12/12 passed** (37.85 s: `ref_inkling_ops`, `inkling2_loop`, `chat_inkling`, `cuda_ik_gemm`, `cuda_ik_expert_gemm`, `cuda_dense_gemm`, `cuda_ik_conv`, `cuda_ik_attn`, `cuda_ik_mix`, `cuda_ik_quant`, `cuda_ik_moe`, `cuda_ik_head`).

## Bit-exact verification (`TONA_DETERMINISTIC=1`)

| Prompt | Tokens | Mode | Token hash | Diffs vs plain |
|---|---|---|---|---|
| Real 4K | 128 | DSpark `k=3` (`w=4`) | `314e797a78c2ffd9` | **0 (OK)** |
| Real 4K | 128 | DSpark `k=7` (`w=8`) | `314e797a78c2ffd9` | **0 (OK)** |
| Real 512 | 64 | DSpark `k=3` (`w=4`) | `ce302a53ce7b933c` | **0 (OK)** |
| Real 512 | 64 | DSpark `k=7` (`w=8`) | `ce302a53ce7b933c` | **0 (OK)** |

All 256-token A/B runs also matched bit-identically across `k=3` and `k=7` (`2220e1db84e8c585` at 4K; `78e5afbcb73f8954` at 512).

## Iteration record (Rule 2: diagnosing initial regression before optimizing)

The initial implementation (`a42855e7`) was bit-exact but measured **94.86 tok/s** (`k=3`) and **78.26 tok/s** (`k=7`) at 4K context vs **138.41 tok/s** plain:

1. **Partial-accept replay (`verify` 19.5 ms/step at `k=3`, 30.3 ms/step at `k=7`):** On every partial acceptance (`m < nb`), `dspark_run` rolled back convolution histories and replayed a full 48-visit `forward(m)` pass. Fix (`7ee9e9d8`): record a narrow-pass convolution trail (`[taps - 1 + 8][channels]`) inside `k_ik_short_conv` and restore `trail[m .. m + taps - 2] -> hist` asynchronously on GPU via `IkForward::commit_hist(m)`. This eliminated the replay pass completely (`verify`: **19.5 -> 13.27 ms/step** at `k=3`; **30.3 -> 20.42 ms/step** at `k=7`).
2. **Serial global attention in drafter (`draft` 5.6 ms/step at `k=3`, 6.3 ms/step at `k=7`):** Layer 1 of the drafter has global attention (`swa = 0`), and the initial kernel launched 1 block per `(head, token)` iterating serially over 4,096 positions, plus quantized `xn_` separately for Q/K/V and gate/up. Fix (`7ee9e9d8`): Split-K `k_ik_dspark_attn_s1` + `k_ik_dspark_attn_s2` (`splits = 16` for `span >= 256`) and shared `launch_quantize_q8` + `mv_preq` across Q/K/V, gate/up, and `k_ctx`/`v_ctx`. This cut `draft` from **5.6 -> 1.81 ms/step** at `k=3` (3.1x faster) and **6.3 -> 2.84 ms/step** at `k=7` (2.2x faster).

## Interleaved A/B results (`7ee9e9d8`, 256 tokens, 3 rounds)

### Real 512-token prompt (`tok_hash 78e5afbcb73f8954`)

| Mode | R1 (tok/s) | R2 (tok/s) | R3 (tok/s) | Median (tok/s) | vs Plain | Mean accept | Draft (ms/step) | Verify (ms/step) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain (`n=1`) | 142.63 | 142.54 | 142.59 | **142.59** | 1.00x | 1.00 | — | 7.01 |
| **DSpark `k=3` (`w=4`)** | 240.43 | 244.58 | 244.40 | **244.40** | **1.71x (+71.4 %)** | 3.54 | 1.60 | 12.89 |
| DSpark `k=7` (`w=8`) | 237.46 | 238.88 | 238.90 | **238.88** | **1.68x (+67.5 %)** | 5.31 | 2.42 | 19.82 |

### Real 4,096-token prompt (`tok_hash 2220e1db84e8c585`)

| Mode | R1 (tok/s) | R2 (tok/s) | R3 (tok/s) | Median (tok/s) | vs Plain | Mean accept | Draft (ms/step) | Verify (ms/step) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain (`n=1`) | 138.79 | 138.54 | 138.61 | **138.61** | 1.00x | 1.00 | — | 7.21 |
| **DSpark `k=3` (`w=4`)** | 159.51 | 159.51 | 159.46 | **159.51** | **1.15x (+15.1 %)** | 2.41 | 1.81 | 13.27 |
| DSpark `k=7` (`w=8`) | 123.14 | 123.23 | 123.16 | **123.16** | 0.89x (-11.1 %) | 2.87 | 2.84 | 20.42 |

## Findings vs plan

- Both 512 and 4K results fall squarely inside the pre-run expectation (`w = 4` / `k = 3`: **244.40 tok/s (+71.4 %)** at 512 and **159.51 tok/s (+15.1 %)** at 4K, 0 diffs).
- `k = 3` (`w = 4`) strictly beats `k = 7` (`w = 8`) at both context lengths because each additional draft token routes to additional distinct MoE experts (`n_used = 4` of 64), pushing `verify` from 13.27 ms (`nb = 4`) to 20.42 ms (`nb = 8`). `w = 4` is the right default block width for Inkling-2-Mini on CUDA.
