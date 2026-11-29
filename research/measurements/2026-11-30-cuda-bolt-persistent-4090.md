# Persistent router kernel on the Bolt verify pass (RTX 4090, 2026-11-30)

Shared cloud VM (RTX 4090, `sm_89`, CUDA 13.0.88, GCC 14, host CPU without AVX-512: `-DTONA_PORTABLE_X86=ON`), same
machine class as `2026-11-30-cuda-bolt-ncu-4090.md`. Design: `research/89-cuda-persistent-kernel.md`. Raw data:
`work/results/rtx4090vm/2026-11-30-persistent/` (ignored folder). Test conditions: see the end of the file.

## Plan

**Question.** Does a fused kernel (F32 router matvec, counter barrier, sigmoid top-k, one launch per MoE layer) shorten
the verify pass, and what does the barrier cost against a graph-node gap?

**Scope.**
1. Correctness (`TONA_DETERMINISTIC=1`, switch on): `tona-check --widths 42 --ref 4`, `tona-bolt-bench --check-widths
   2..8`, SHA of plain and dflash server output on 2 prompts (code and prose).
2. Pass time, `tona-bolt-bench --prompt 2048 --gen 128 --widths 1,4,8`, switch `TONA_CUDA_ROUTER_FUSED` 0 and 1 on
   the same binary, 3 rounds interleaved (A B A B A B), the pass time of decode.
3. Only if the pass gains: server decode, plain and dflash, 3 runs each, code and prose, switch 0 and 1.

**Expectation (source: the ncu profile, router 18.8 us, top-k 9.2 us, graph gap about 1.5 us).** Per MoE layer the
fused kernel saves the top-k launch gap and ramp minus the barrier: -2 to -5 us, times 40 layers: -0.08 to -0.2 ms of
13.4 ms at width 8 (0.6 to 1.5 %) and the same absolute at width 1 (1 to 2.5 % of 7.96 ms). Tolerance: plus or minus
0.5 points. Decision rule: keep at about 2 % or more at the widths 1 and 4 to 8 without a loss elsewhere; else drop and
keep the finding.

**Active tooling.** `TONA_DETERMINISTIC=1` in the checks only. No profiler in the timing runs. Switch
`TONA_CUDA_ROUTER_FUSED` as stated. CUDA graphs on (default). Development build from the rsync tree (not a release
number) until a committed SHA is measured.

## Results (development build from the rsync tree, base commit `63dff427` plus the change)

Correctness, switch on, `TONA_DETERMINISTIC=1`:

| Check | Result |
|---|---|
| `tona-bolt-bench --check-widths 2..8` (prompt 2048, gen 64) | 0 positions differ at widths 2 to 8 |
| `tona-check --widths 42 --ref 4` | 4 passes, 18 rows, 0 not bit-identical; top-1 against the CPU reference equal in 4 of 4 steps |
| plain against dflash SHA (server) | not run: the change is dropped (below) |

Pass time (`tona-bolt-bench --prompt 2048 --ctx 4096 --gen 128`, ms per pass, 3 rounds interleaved, A = switch 0, B = switch 1,
same binary):

| Width | A (separate kernels) | B (fused router + top-k) | Change |
|---:|---|---|---:|
| 1 | 7.96, 7.96, 7.97 | 7.87, 7.88, 7.88 | -1.1 % |
| 4 | 10.34, 10.32, 10.32 | 10.35, 10.33, 10.33 | 0.0 % |
| 8 | 12.69, 12.65, 12.65 | 12.68, 12.64, 12.64 | -0.1 % |

Spread within a configuration is 0.01 ms at width 1 and 0.04 ms at width 8.

**Reading against the plan.** Width 1: -0.09 ms per pass, 2.2 us per MoE layer, inside the expected -2 to -5 us, at
the low end; 1.1 % is below the 2 % rule. Widths 4 and 8: no change, outside the expectation (-0.08 to -0.2 ms). Finding:
at widths 4 to 8 the fused kernel does not shorten the chain. Cause unverified (no counter run); candidates: the router
stage is bound by the DRAM share it gets next to the forked shared-expert matvec, and the barrier waits for the slowest
of 30 to 62 blocks. Net: a counter barrier costs about what a graph-node gap and a top-k ramp cost on this card, in line
with "Understanding GPU Megakernels" and "No Bubbles".

**Decision: dropped.** Below the 2 % rule at every width. Not extended to the latent projection and the Mamba chain:
the plan required at least 0.3 % per fused boundary at width 8 and the first boundary gave 0.1 %. The code stays on the
branch behind `TONA_CUDA_ROUTER_FUSED` (default off, bit-exact) as a record and is not meant for `feat/cuda`.

## Test conditions

Host: i7-14700KF, 49 GiB RAM, RTX 4090 24 GiB, driver 580.95.05, CUDA 13.0, no other load (load average 0.2, quiet check
ok before the runs). Shared cloud VM. Quiet check after the run was not repeated (runs of 2 min each).
