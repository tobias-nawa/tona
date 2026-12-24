# CUDA: narrow Inkling attention, scale and rescale once per key less, 2026-12-24

Question: the narrow attention kernel (`kernels/ik_attn.h`, one token, all positions of a global layer) took a square
root, a division and two exponentials per key and lane. Which part of that can go without changing a bit of the
result, and what does it save per global visit?

## Plan (written before the runs)

- Change: the factor 1/sqrt(head_dim) is read once per query head; the rescale factor of the running sum is 1 when the
  running maximum does not change (exp(0) is exactly 1), so no exponential is taken then. The whole warp takes the same
  branch (the logit is the same on every lane after the butterfly reduction).
- Bit rule: the output fingerprint (hash of the float bits of one visit) must equal the unchanged kernel in every
  case: int8 and int4 rows, 2,048, 16,384 and 82,391 positions, random rows and rows whose key follows the query with
  a growing length (the running maximum rises at nearly every key). Any difference stops the work.
- Speed: `bench_cuda_ik_attn.cu` on one global visit at 16,384 and 82,391 positions, best of 40 launches, two runs per
  variant. Expectation: 5% to 10% per visit (about 60 ms of 82K positions read at 426 GB/s is the floor; the kernel
  was 2.4 times above it for int8).
- Tooling: `cuda-13.5` nvcc `-O2` (default `--fmad=true`, no fast-math), no profiler.

## Results

Per global visit, ms, two runs each (RTX 5060 Ti, PCIe 4.0 x8; the machine is shared, see the conditions below):

| Variant | Change | int8 82K | int4 82K | int8 16K | int4 16K | Fingerprint equal to base |
|---|---|---|---|---|---|---|
| base | none | 1.096, 1.092 | 1.376, 1.375 | 0.260, 0.236 | 0.280, 0.270 | - |
| v1 | scale once per query head | 1.011, 1.020 | 1.254, 1.266 | 0.245, 0.250 | 0.250, 0.260 | yes (2K) |
| v2 | v1 and no exponential when the maximum stays | 0.995, 0.990 | 1.252, 1.253 | 0.236, 0.237 | 0.251, 0.251 | no, all 12 cases |
| v3 | v2 and another int8/int4 convert in `ik_kv8.h` | 1.072, 1.058 | 1.289, 1.289 | 0.258, 0.253 | 0.265, 0.262 | not tested, slower than v2 |
| v6 | v2 with explicit `fmaf` for the sum and the output | 0.999, 1.001 | 1.261, 1.254 | 0.234, 0.213 | 0.247, 0.246 | yes, all 12 cases |

v3 is dropped: its convert is 7% slower than v2 at 82K. Each binary is deterministic (base twice, v2 twice give the
same fingerprints); v2 differs from base only through the compiler: on the path where the rescale factor is the constant
1, `w.o * al + p * v` is fused as `fma(p, v, w.o)` (one rounding) instead of `fma(w.o, al, p * v)`. Writing the fusion of
the unchanged kernel as `fmaf(w.o[i], al, p * v)` (and `fmaf(w.s, al, p)`) makes the result independent of that choice:
v6 equals base in 2K, 16K and 82K, random and ramp rows, int8 and int4 (fingerprints per case in the run log).

Gain of v6 against base: 82K int8 -8.6%, int4 -8.6%; 16K int8 about -9%, int4 about -9%. Per decode token that is
8 global visits times 0.09 to 0.12 ms.

Not measured: the decode time per token of the server (no timed pair; equal server shas decide the merge), HIP and
Metal (the change is CUDA only; HIP rescales per tile of keys, Metal's `attend_group` already skips the rescale).

## Conditions

Shared rented machine, other jobs ran on the card between my tickets, so the quiet check did not pass: the pairs
alternate base and v6 in time and the two runs of each variant agree within 1% at 82K.

`python3 tools/hw_report.py` (before the last runs):

- CPU: AMD EPYC 7B13 64-Core Processor, 122 cores / 122 threads
- GPU: NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM, 13.1 GiB held by others before the run
- RAM: 396.4 GiB, 166.1 GiB available before the run
- OS: Ubuntu 22.04.5 LTS, kernel 6.8.0-59-generic (x86_64)
- Driver and toolkit: cuda 13.0, NVIDIA driver 580.196.07
- Load average (1, 5, 15 min): 58.9, 43.44, 27.96

`python3 tools/quiet_check.py`: do not measure (other programs use 30.1% of all CPU threads, load average 58.9, the GPU
is 100% busy, 13.2 GiB of 15.9 GiB VRAM held by others). The numbers are therefore comparisons within one session, not
reference rates.
