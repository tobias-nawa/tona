# Inkling-2-Mini IQ3_S, first CUDA forward: agreement with the CPU oracle and first rates (#49)

Plan: not written before the run (a miss against rule 2). The questions were set by the brief: (1) does the forward
agree with the oracle where it rounds the same way, (2) what are its decode and prefill rates against llama.cpp.
Expectation was not stated; the forward is a first version without graphs, with one host copy of the logits per token.

## Conditions

Rented machine, EPYC 7742, 2x RTX 5060 Ti 16 GB (`sm_120`), CUDA 13.2, driver 595. Rates on GPU 0, dumps on GPU 1.
`quiet_check.py`: ok after the runs; load average 8.9 (1 min) at the start of the rate run, 5.8 at the end (the machine
had built a binary just before). Sources: the commit that holds this file (`feat/inkling-cuda-w51`, forward 6e29df8d
plus the `--time` option and the oracle switches below). Active tooling: none for the rates; the dumps used
`TONA_REF_Q8ACT=1` and `TONA_REF_F16KV=1` (oracle rounds as the kernels do) and `TONA_REF_JITTER` (below).

## Agreement with the oracle (40 prompt tokens, last 4 logits, traces at positions 5 and 39)

| Pair | top-1 equal | mean KL | max KL |
|---|---|---|---|
| CUDA forward vs oracle, F32 activations | 100 % | 6.5e-4 | 8.5e-4 |
| Oracle with q8 activations and F16 KV vs oracle with F32 activations | 100 % | 8.0e-4 | 1.4e-3 |
| CUDA forward vs oracle with q8 and F16 KV | 100 % | 8.7e-4 | 2.1e-3 |
| Oracle with q8, F16 KV and 1e-7 relative noise on the embedding vs the same without | 100 % | 5.9e-4 | 9.4e-4 |

- The schedule check on the real model: 48 visits, 0 mismatches.
- With the oracle rounding as the kernels do (q8 per 32 for every quantized matvec input, F16 K and V), visit 0
  agrees: Qcur, Kcur, Vcur 1e-7, attn_out 1e-7 (position 5), ffn_out 9e-6. Without the q8 rounding in the oracle,
  Qcur-0 is 7e-3 off; with it 9e-8. Rcur uses a BF16 weight (float path), so it was 6e-8 either way.
- From visit 1 on the difference grows to 1e-3 (l_out-1 2.6e-3) and about 1e-2 at the end. An oracle perturbed by one
  float rounding on the embedding grows the same way (l_out-1 2.6e-3, l_out-12 1.4e-2; ffn_out-0 9.27e-6 against
  9.27e-6 of the GPU). The forward is as far from the oracle as the oracle is from itself under a one-ulp
  change: a quantization step flips at some input element, and the router changes some experts. This is a proof by
  sensitivity, not by bit equality; it does not exclude a small error that stays below this noise.
- The activation arm "F16 instead of q8" is not built: the CUDA matvec has only the int8 path for quantized weights.
  The quality cost of q8 and F16 KV is the second row (KL 8e-4 on this prompt, top-1 unchanged).

## Rates (3 rounds, interleaved with `llama-bench`, one repetition each, 512-token prompt, 128 decode tokens)

| Round | llama.cpp prefill | llama.cpp decode | Tona prefill (sequential) | Tona decode |
|---|---|---|---|---|
| 1 | 1911.3 | 77.34 | 29.70 | 29.22 |
| 2 | 1909.4 | 77.31 | 29.70 | 29.21 |
| 3 | 1909.3 | 77.33 | 29.84 | 29.35 |

Tona has no batched prefill: the prompt runs one token per step, so its prefill rate equals a decode step and is not
comparable to llama.cpp's batched prefill. Each Tona step ends with the 200,058 logits copied to the host; the rate
includes it. Decode is 0.38 of llama.cpp. Not yet analysed where the time goes (no profile on the rented containers);
the forward launches many small kernels per visit without graphs, which is the first suspect, unverified.
