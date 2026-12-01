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
`TONA_CUDA_ROUTER_FUSED` as stated; Nsight Systems in the cause runs only. CUDA graphs on (default). Development build from the rsync tree (not a release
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

**First decision (dropped) was too early.** The four-step rule (cause measured, cost attacked, fresh search, record)
was applied next; the result is below.

## Second round: cause, wait-free kernel, extension (same VM, development builds)

**Plan.** Size: pass-time runs of 3 interleaved rounds per width (spread 0.01 to 0.1 ms, so 3 rounds decide 1 %), each
run under 10 minutes; server decode 2 rounds x 3 runs x (plain, dflash) x (code, prose) x 2 switch values, about 12
minutes. Expectation: removing the wait gives the same -1 % at width 1 and nothing at 4 and 8; adding the latent-down
matvec to the kernel at width 1 gives 5 to 10 us per layer (-0.2 to -0.4 ms, 2.5 to 5 %).

**Cause of "nothing at widths 4 and 8" (nsys, kernel durations per launch).**

| Width | separate router + top-k | fused kernel | wait cost |
|---:|---|---|---|
| 1 | 14.4 + 6.7 = 21.1 us | 20.9 us | about 0 |
| 8 | 18.7 + 7.8 = 26.5 us | 26.6 us | about 0 |

The fused kernel lasts as long as its two parts: the barrier is free, but nothing overlaps, because the top-k is a
chain of `n_used` (22) block reductions behind the router. What the fusion saves is one graph node (about 2 us at
width 1); at width 8 it did not show in the pass time. So the lever is not the barrier but the serial top-k and the
launches around it.

**Barrier removed.** "Last block done": every block writes its rows, `__threadfence`, `atomicAdd` on a per-layer
counter; the last block (which resets the counter) runs the top-k. No block waits, no residency limit, nothing to
trap. Attacks tried on the top-k itself:

| Variant | Result |
|---|---|
| top-k with one warp per token (16 candidates per lane, 5 shuffle rounds per pick), all tokens in the last block | fused kernel 28.1 us against 21.1 us separate (14 us for the top-k): pass +1.6 % at width 1, +2.2 % at width 2, loss; dropped |
| top-k as the existing block body, one token | fused kernel 20.9 us, pass -1.2 % at width 1 |
| same, two tokens in the last block | width 2: 9.08 against 8.91 ms (+1.9 %), loss; fusion only for one token |

**Extension (latent-down matvec into the same kernel, Q8_0 rows path, width 1).** The rows of the latent projection run
as extra blocks of the same grid beside the router rows (the same device body `matvec_q8_warp`); the quantize kernel
stays separate. Widths 2 and above use Tensor-Core tiles with another block shape for this matvec and stay on the base
kernels.

**Result (3 interleaved rounds, `tona-bolt-bench`, ms per pass; mode 0 = base, 1 = router + top-k, 2 = plus latent).**

| Width | mode 0 | mode 1 | mode 2 | Change of mode 2 |
|---:|---|---|---|---:|
| 1 | 7.95, 7.96, 7.96 | 7.87, 7.87, 7.86 | 7.75, 7.76, 7.76 | **-2.5 %** |
| 4 | 10.32, 10.32, 10.38 | | 10.36, 10.33, 10.31 | 0.0 % (base kernels) |
| 8 | 12.64, 12.64, 12.74 | | 12.74, 12.67, 12.64 | 0.0 % (base kernels) |

**Server decode** (`TONA_CUDA_ROUTER_FUSED` 0 against 2, 2 rounds x 3 runs, 256 tokens, tok/s, decode rate):

| Mode | plain code | plain prose | dflash code | dflash prose |
|---|---|---|---|---|
| 0 | 127.9 (127.85 to 127.97) | 127.9 to 128.0 | 319.9 to 324.7 | 178.3 to 179.6 |
| 2 | 131.2 to 131.3 | 131.2 to 131.3 | 321.8 to 324.1 | 178.8 to 179.3 |

Plain decode +2.6 % (spread 0.1), dflash unchanged within spread (verify passes run at widths 2 to 8 and drafts at
one token elsewhere). Output SHA of every run is equal across the two modes; under `TONA_DETERMINISTIC=1` plain and
dflash have the same SHA on both prompts. `tona-bolt-bench --check-widths 2..8`: 0 positions differ; `tona-check
--widths 42 --ref 4`: 0 not bit-identical (modes 1 and 2).

**Decision: kept**, `TONA_CUDA_ROUTER_FUSED=2` by default (0 turns it off). Width 1 -2.5 % (rule: about 2 %); no loss at
other widths. Not done: a faster top-k for several tokens (the lever the cause points at); the ONNX Runtime change
below replaced a serial scan with CUB and warp top-k, our chain is already block-parallel and a warp per token is
slower here.

**Fresh search (rule 8, 2026-11-30, web search; the paper book was current).** Router and top-k fusion in the
public engines: [MonoMoE, arXiv 2609.04244](https://arxiv.org/abs/2609.04244) fuses routing, top-k and both expert projections
with readiness flags and one CTA per SM (a bigger cut; our experts already stream at 88 % of copy rate);
[ROCm ATOM #725](https://github.com/ROCm/ATOM/pull/725) fused about ten small routing ops into Triton kernels
(inter-layer gap 275 to 160 us, torch-launch bound, not comparable); the vLLM fused top-k router is the baseline in
[BASE, arXiv 2609.36222](https://arxiv.org/abs/2609.36222) (11 to 18 us per layer extra routing at batch 16 on an H100).
No source fuses the F32 gating matvec, the latent projection and top-k with a last-block pattern; the pattern itself
is the CUDA SDK `threadFenceReduction` sample. Not found: a measurement of a wait-free router kernel on `sm_89`.

## Test conditions

Host: i7-14700KF, 49 GiB RAM, RTX 4090 24 GiB, driver 580.95.05, CUDA 13.0, no other load (load average 0.2, quiet check
ok before the runs). Shared cloud VM. Quiet check after the run was not repeated (runs of 2 min each).
