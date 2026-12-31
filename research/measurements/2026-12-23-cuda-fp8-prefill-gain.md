# Prefill gain of the FP8 attention copies, CUDA (#1636)

Question: how much faster does the wide prefill pass run with the FP8 copies of the dense attention weights (594 MiB)
than without them, so the plan can price them against context (`kCudaFp8PrefillGain` in `pass_choice.h`)?

## Plan (written before the runs)

- ABBA over four server starts, `TONA_CUDA_FP8=1` (A) against `TONA_CUDA_FP8=0` (B), one fresh prompt of about 17,000
  tokens per start (different text each time, so no prompt cache hit), one answer token. Inkling 2 Mini IQ3_S, int8 KV,
  DSpark drafter on, all experts resident, context 40,000. RTX 5060 Ti 16 GiB, rented machine.
- Expectation: a gain of a few percent (the copies serve the five attention projections of 24 layers), same output tokens
  in both arms. Two starts per arm give the sign, not a precise value; the break-even against context lies above 12 %.
- Stop: after the fourth start or at the first error.

## Result

Prefill rate at 17,594 prompt tokens, tokens per second (prefill only; the decode column of the log is meaningless with
one answer token):

| Start | Arm | Prefill |
|---|---|---|
| 1 | A, FP8 copies | 1,833 |
| 2 | B, no copies | 1,777 |
| 3 | B, no copies | 1,777 |
| 4 | A, FP8 copies | 1,852 |

Mean A 1,842.5, mean B 1,777.0: +3.7 % (pairs +3.2 % and +4.2 %). A compiled in a build on the same machine during the
runs and the load was not logged; both arms were exposed alike (ABBA).

## Decision

`kCudaFp8PrefillGain = 0.037`. The plan keeps the copies where the context is at its top without them, and elsewhere only
where `context_with >= context_without / (1 + gain)`. Not measured here: 8 to 18 % named for the RTX 4090 elsewhere.
