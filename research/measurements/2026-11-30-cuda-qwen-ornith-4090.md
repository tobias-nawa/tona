# Qwen MoE path (Ornith 35B-A3B): wait-free router + top-k and shared expert ordering (RTX 4090, 2026-11-30)

Same VM and test conditions as `2026-11-30-cuda-bolt-persistent-4090.md` (shared cloud VM, quiet, no other load). Model
`Ornith-1.5-35B-Q4_K_M.gguf`, fetched with `tools/get_model.py` (hash checked), 100 % resident in 24 GB. Development
builds (rsync tree) on top of `4101431e`; raw data `work/results/rtx4090vm/2026-11-30-qwen/` (ignored folder).

## Plan

**Question.** Do the two wins of the Bolt path carry over to the Qwen MoE layer of `runner.cu`? (1) Router matvec and
top-k in one wait-free kernel at one token ("last block done", `kernels/router_fused.h`, same device bodies as the
separate kernels). (2) The shared expert on a side stream that starts after the router matvec, so that it streams in the
top-k phase (nsys on Bolt: DRAM is saturated only while router, shared up and latent read together).

**Differences from Bolt.** No latent projection; the top-k is one warp per token with 8 picks of 256 experts (about 5 us
against 6.7 us of the Bolt block version); the shared expert here is three matvecs (gate, up, down) and ran on the main
stream before (no fork existed).

**Scope.** `--check-widths 2..8` and `tona-check --widths 42 --ref 4 --prefill` with `TONA_DETERMINISTIC=1`; pass time
`tona-bolt-bench --ctx 4096 --prompt 128 --gen 128 --widths 1,2,4,8`, 3 interleaved rounds, variants: off, router
fusion only, shared fork early, shared fork late, both; server decode plain and MTP (code and prose, 2 rounds x 3 runs),
SHA of plain against MTP under `TONA_DETERMINISTIC=1`. About 15 minutes of GPU time.

**Expectation.** Router fusion: -2 to -3 us per layer, 40 layers, 0.1 ms of the width 1 pass (1 to 2 %), nothing above
one token. Shared fork late: the shared expert (about 2 MB per matrix at Q4_K, 15 us) leaves the critical chain:
-0.2 to -0.4 ms (2 to 5 %) at all widths. Tolerance plus or minus 1.5 points. Decision: keep at about 2 % at widths 1 to
8 or clearly positive without a loss.

## Results (Ornith 35B-A3B Q4_K_M, resident, `tona-bolt-bench --ctx 4096 --prompt 128 --gen 128`, ms per pass)

Variants, first batch (3 rounds interleaved; F = fused router + top-k kernel, fork = shared expert on a side stream,
late = the fork starts after the router matvec):

| Variant | width 1 | width 2 | width 4 | width 8 |
|---|---|---|---|---|
| off | 4.307 | 5.157 | 6.557 | 9.227 |
| F only | 4.300 (-0.2 %) | 5.157 | 6.560 | 9.227 |
| fork early (before the router) | 4.160 (-3.4 %) | 4.993 (-3.2 %) | 6.363 (-3.0 %) | 8.920 (-3.3 %) |
| fork late | 4.123 (-4.3 %) | 4.970 (-3.6 %) | 6.333 (-3.4 %) | 8.913 (-3.4 %) |
| F + fork late | 4.127 | 4.973 | 6.340 | 8.897 |

**Router fusion: dropped.** -0.2 % at width 1 (0.007 ms), inside the spread. The Qwen top-k is one warp with 8 picks
(about 5 us) and the router matvec has 32 blocks; the fusion saves one launch gap and nothing else, because the chain
that mattered in Bolt (router, 22-pick block top-k, latent matvec) is not here. The code was removed.

**Shared expert fork late: kept** (`TONA_CUDA_SH_FORK=0` turns it off; resident layers only, the offload path keeps its
own shared-expert graph). Final run, fork off against on (3 rounds, widths 1, 2, 3, 4, 8):

| Width | off | on | Change |
|---:|---|---|---:|
| 1 | 4.317 | 4.137 | -4.2 % |
| 2 | 5.150 | 4.960 | -3.7 % |
| 3 | 5.877 | 5.683 | -3.3 % |
| 4 | 6.580 | 6.360 | -3.3 % |
| 8 | 9.187 | 8.867 | -3.5 % |

Server decode (`--ctx 18000`, 2 rounds x 3 runs, 256 tokens, tok/s decode): plain code 230.2 to 230.8 -> 240.1 to 241.1
(+4.3 %), plain prose 230.7 to 230.9 -> 240.7 to 241.1 (+4.3 %), MTP code 376.8 to 392.9 -> 384.4 to 401.2 (+2.2 %), MTP
prose 280.1 to 301.8 -> 288.0 to 311.2 (+2.9 %; the MTP spread is wide, 5 %, so the MTP gain is within about 1.5 spreads
and follows the pass-time gain). Output SHA equal in every run and equal between plain and MTP (also under
`TONA_DETERMINISTIC=1`); `--check-widths 2..8`: 0 differ; `tona-check --widths 42 --ref 4`: 0 not bit-identical.

**Why it gains here and the mechanism.** Same as Bolt: the shared expert (three matvecs) used to run on the main
stream in front of the routed experts and now streams beside the experts; started after the router matvec it does not
compete with it for DRAM (early start 0.5 to 0.9 points worse). Not measured with GPU metrics on this model; the
ordering result is the evidence.

**Fresh search (2026-11-30).** Same sources as `2026-11-30-cuda-bolt-latent-fork-4090.md` (MonoMoE schedules shared
expert and routed experts in one persistent kernel; llama.cpp runs MoE layers on one stream). Not found: a measured
side-stream shared expert for a Qwen3-Next style MoE on `sm_89`.

**Decision.** Kept: shared expert on a side stream, late start. Dropped: wait-free router + top-k (no chain to shorten).
