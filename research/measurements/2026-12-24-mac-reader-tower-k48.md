# Page reader tower on Metal: attention tiles of 48 keys

## Plan

- Scope: `tona-reader-metal` as in 2026-12-24-mac-reader-tower.md (same crop and page, same prompt and token limits,
  8 CPU threads), with the attention changed: key tiles of 48 instead of 32, P written as F16 over the scores, and the
  rescale of the output skipped when no row's maximum moved. 3 rounds per image, about 5 minutes in all.
- Expectation, from single development runs of the same day: texts equal in every round. Page tower 4.48 s (+-5%)
  against 4.88 s before, page request about 9.5 s (+-5%) against 9.95 s; crop tower about 0.57 s (+-10%) against
  0.60 s. Tower rows against the oracle: relative L2 6.8e-4 (worst row 1.1e-2), against 6.1e-4 (4.9e-3) with 32-key
  tiles; the HIP and CUDA towers reach 2.0e-3 (worst row 3.5e-2). The 32-key tiles with P over the scores gave the old
  rows exactly, so the change of the rows comes from the tile width (the order of the online softmax), not from the
  shared memory.
- Active tooling: none; default switches, a fresh HOME under work/tmp.

## Conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: no toolkit found
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 5.34, 7.17, 9.46
- CPU use by other programs over 0.5 s: 5.9 % of all threads
- sandbox: no
- Commit: `bd205f5ff` (dirty tree)
- Battery: 100%, on AC power

Quiet check before and after: warning both times (load average 5.34 and 7.27, other programs 5.5% of all CPU threads
before); the run went ahead with that load.

## Results

| Image | Round | Texts | CPU path request | Metal path request | Tower on the GPU | Text model on the GPU |
|---|---|---|---|---|---|---|
| crop | 1 | equal | 8.77 s | 1.37 s | 0.574 s | 0.771 s (100 calls) |
| crop | 2 | equal | 8.83 s | 1.39 s | 0.570 s | 0.799 s |
| crop | 3 | equal | 8.94 s | 1.39 s | 0.577 s | 0.788 s |
| page | 1 | equal | 67.95 s | 9.55 s | 4.472 s | 5.001 s (240 calls) |
| page | 2 | equal | 68.28 s | 9.54 s | 4.467 s | 5.000 s |
| page | 3 | equal | 69.01 s | 9.55 s | 4.474 s | 5.003 s |

Tower rows against the oracle: relative L2 6.802e-04, worst row 1.112e-02, in every round.

## Reading against the plan

All values inside the expectation. Page tower 4.47 s against 4.88 s (2026-12-24-mac-reader-tower.md), 8% less; page
request 9.55 s against 9.95 s. The tile width was not the main cost: the attention now takes about 2.6 s of the
tower (1.85 s outside it), about 2.7 TFLOPS against 4.5 TFLOPS of the GEMMs.
