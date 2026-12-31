# CUDA: Inkling KV rows in 8 bit and 4 bit, decode and prefill (2026-12-23)

Question: does the packed 4-bit KV of Inkling (`TONA_INKLING_KV=int4`) cost decode or prefill speed on an NVIDIA card
against the 8-bit rows (`int8`, the CUDA default), with the DSpark drafter as `tona setup` starts Inkling? Decision rule
(written before the run): within 3% in decode and prefill at 16K and 80K means int4 becomes the CUDA default; worse means
int8 stays the default and int4 is the choice for more context.

## Plan (written before the run)

- Scope: Inkling 2 Mini IQ3_S with the Q8_0 DSpark drafter (`--dflash`), build `bin2` (the rc.9 planner build with the
  template KV formats), `TONA_IK_PREFILL_CHUNK=1024`, `TONA_THINK_RESERVE=0`, `TONA_LOOKBACK=off`, `TONA_SEQS=1`, `--ctx 90000`,
  prompts of 16K and 80K tokens with 300 generated tokens, one warm-up request per start (discarded), normal mode.
- Order: A B B A (int8, int4, int4, int8), one server start per arm. A second ABBA only if the range of int4 over int8
  contains 0.97 in decode or prefill at either prompt length.
- Metric: decode is compared in milliseconds per pass (1000 x tokens per pass / decode tok/s), because the tokens per
  pass differ by text (1.86 to 2.49) and widen the tok/s ranges. Prefill is prompt tokens over prefill seconds.
- Each start ran with the farm stopped and a 1-minute load average below 10 before the start.
- Active tooling: only the variables above; the drafter is checked in `/status` before the first request, and the
  context of every start is checked against the longest prompt plus 300 tokens.

## Test conditions

- CPU: AMD EPYC 7B13 64-Core Processor, 122 threads; GPU: NVIDIA GeForce RTX 5060 Ti, 16 GB, PCIe 4.0 x8
- RAM: 396 GB; OS: Ubuntu 22.04.5 LTS; driver 580.196.07, CUDA 13.5, g++-14
- 1-minute load average before each start: 9.36, 2.30, 2.49, 6.87
- Quiet check: the `quiet_check` taken after the run, with the next start already running on the card, reported
  "do not measure: the GPU is 100% busy" and "14.5 GiB of 15.9 GiB VRAM held by others". Those are the next start and the
  host of the card, not a program that disturbed the four starts. Before each start the farm was stopped and the load
  waited for below 10.

## Result

| Arm | Start | Prompt tokens | Prefill tok/s (prefill) | Decode tok/s | Tokens per pass | ms per pass (decode) |
|---|---|---|---|---|---|---|
| int8 | 1 | 16,503 | 1,897 | 54.6 | 1.93 | 35.4 |
| int8 | 4 | 16,503 | 1,897 | 57.4 | 2.09 | 36.4 |
| int8 | extra | 16,503 | 1,875 | 55.5 | 1.95 | 35.1 |
| int4 | 2 | 16,503 | 1,941 | 61.4 | 2.49 | 40.6 |
| int4 | 3 | 16,503 | 1,875 | 50.6 | 1.86 | 36.8 |
| int8 | 1 | 82,400 | 1,558 | 27.2 | 1.99 | 73.2 |
| int8 | 4 | 82,400 | 1,493 | 28.6 | 2.14 | 74.8 |
| int8 | extra | 82,400 | 1,520 | 25.8 | 1.84 | 71.3 |
| int4 | 2 | 82,400 | 1,537 | 26.1 | 2.12 | 81.2 |
| int4 | 3 | 82,400 | 1,552 | 25.0 | 2.04 | 81.6 |

| Comparison, int4 against int8 | Prompt | Decode, ms per pass | Prefill, tok/s |
|---|---|---|---|
| mean of two starts per arm | 16K | +7.8% slower (38.7 against 35.9; the 40.6 start had 2.49 tokens per pass) | +0.6% |
| mean of two starts per arm | 80K | +10.0% slower (81.4 against 74.0), spread inside an arm 2% | +1.3% |

The "extra" rows are the first start of a second ABBA (int8), which ended there by request; it is not part of the means
above. It lies at 35.1 and 71.3 ms per pass, in the range of the other int8 starts (with it, the int8 mean at 80K is 73.1
ms per pass and int4 is +11.3% slower).

Prefill is equal at both lengths. Decode at 80K is 10.0% slower with int4, well outside the 3% limit and the spread
inside an arm (2%). At 16K the two int4 starts (40.6 and 36.8 ms per pass) straddle the int8 starts (35.4 and 36.4), so
16K alone does not decide.

## Decision

int8 stays the default on CUDA. int4 is the choice when more context is wanted (about 259K positions against 165K on a
16 GB card, calculated by the planner). One ABBA, decided on ms per pass; the second ABBA that the rule allows was not
finished: it ended after its first start (int8, the extra rows), because the 80K result is outside the limit by a wide
margin and both int4 starts point the same way. The 80K prefill of the extra start is 82,400 tokens over 54.2 s.

## Limits

Two starts per arm, one text per prompt length. The tokens per pass differ by text, so tok/s alone is not a fair
comparison; ms per pass removes that. Where the 10% sit (KV read, dequantization or the drafter pass) is not measured
here; a drafter-free 80K start with the per-section profile follows in this file when it has run. The same file takes
the Ministral K8V4 results when they exist.
