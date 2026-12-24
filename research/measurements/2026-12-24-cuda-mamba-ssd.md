# CUDA: chunked Mamba-2 scan (SSD) in the Bolt prefill (2026-12-24)

Question: does the chunked form of the Mamba-2 scan (`kernels/scan/mamba_ssd.h`, `TONA_MAMBA_SSD`) make the Bolt prefill
faster on an NVIDIA card at the same likelihood, so that it can be the default as on HIP?

## Plan

- Scope: Bolt 74B-A9B on a 24 GB card, `TONA_CTX_AUTO=1`, context 262,144, a 20K-token code prompt, prefill seconds of
  the first request of a fresh start. A = serial scan (`TONA_MAMBA_SSD=0`), B = chunked scan (`TONA_MAMBA_SSD=1`), order
  A B B A A B (three starts each).
- Likelihood: mean paired difference of -log p per token over 5,127 positions, B minus A, with a 95% interval; cut
  invariance (the same prompt cut at two pass sizes gives the same bytes).
- Decision: B on by default if it is faster with the interval above zero and the likelihood interval contains zero or is
  below it; otherwise `TONA_MAMBA_SSD` stays 0 and this file is the drop record.
- Prior art: the chunked form of the scan is the structured state space duality of Mamba-2 (arXiv:2405.21060); the HIP
  kernel of this engine (`TONA_MAMBA_SSD`, default on there) is the starting point.

## Result

| Scan | Prefill, three starts | Mean |
|---|---|---|
| A, serial | 14.5, 14.4, 14.5 s | 14.47 s |
| B, chunked | 13.5, 13.6, 13.4 s | 13.50 s |

B is 6.68% faster, 95% interval [4.12, 9.24]%. Likelihood on 5,127 positions: -0.0003 nats per token, interval
[-0.0046, +0.0039]. Cut invariance: byte-equal. The answers of the two scans differ, stable within each, as expected
for another order of the sums.

Decision: on by default (`TONA_MAMBA_SSD=0` runs the serial scan), as on HIP.

## Machine and load

- Compiles did not run beside the pairs, except one B start at load average 9 to 10.
- `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` were not run; the load is stated above. Treat the
  speed as a pair on one build, not a quiet-machine figure; the common test repeats it.
- No machine names or programs are recorded.

## Limits

One model, one prompt, three starts per arm. The chunked scan changes the order of the sums, so the answers are not
bit-equal to the serial scan's; the likelihood interval is the quality statement.
