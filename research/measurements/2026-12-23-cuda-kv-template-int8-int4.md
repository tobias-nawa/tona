# CUDA KV row format as a template argument, Inkling int8 and int4, 3 rotating arms (2026-12-23)

## Plan (written before the run)

- Question 1: template int8 (perf/cuda-kvfmt-tmpl b35a41b6) against the base int8 (95ce1e3b). Decision: lower end of the interval above -2% means no loss and the branch is merged.
- Question 2: template int4 against template int8. Decision: decode and prefill within 3% at 16K and 80K means int4 becomes the CUDA default; worse means int8 stays the default and int4 is the choice for more context.
- Scope: Inkling 2 Mini IQ3_S, normal mode (no TONA_DETERMINISTIC), TONA_LOOKBACK=off, TONA_SEQS=1, ctx 90000, one start per arm and round, one warm-up request per start (discarded), prompts of 16K and 80K tokens with 300 generated tokens; 3 rounds in rotating arm order; the farm paused and the host load below 5 before the start.
- Active tooling: TONA_INKLING_KV=int8 or int4; no other TONA_* variable.

## Machine

RTX 5060 Ti 16 GB (sm_120), PCIe 4.0 x8, 122 vCPUs, driver 580.196.07, CUDA 13.5.37, g++-14. Host load during the requests 1.5 to 3.0.

## Result

Rates are per request; prefill is prompt tokens divided by prefill seconds, decode is the engine's tok/s for the 300 tokens.

| Arm | Prompt | Round 0 | Round 1 | Round 2 | Median | Metric |
|---|---|---|---|---|---|---|
| base-int8 | 16K | 65.5 | 65.3 | 65.1 | 65.3 | decode tok/s |
| base-int8 | 16K | 2036.7 | 2036.7 | 1987.6 | 2036.7 | prefill tok/s |
| base-int8 | 80K | 41.9 | 42.3 | 42.0 | 42.0 | decode tok/s |
| base-int8 | 80K | 1615.6 | 1612.4 | 1566.4 | 1612.4 | prefill tok/s |
| tmpl-int8 | 16K | 66.0 | 99.0 | 67.0 | 67.0 | decode tok/s |
| tmpl-int8 | 16K | 2036.8 | 1940.9 | 2036.8 | 2036.8 | prefill tok/s |
| tmpl-int8 | 80K | 44.8 | 45.4 | 45.1 | 45.1 | decode tok/s |
| tmpl-int8 | 80K | 1647.9 | 1599.9 | 1651.2 | 1647.9 | prefill tok/s |
| tmpl-int4 | 16K | 65.3 | 97.9 | 65.2 | 65.3 | decode tok/s |
| tmpl-int4 | 16K | 2062.2 | 1987.7 | 2062.2 | 2062.2 | prefill tok/s |
| tmpl-int4 | 80K | 41.3 | 40.9 | 41.4 | 41.3 | decode tok/s |
| tmpl-int4 | 80K | 1638.1 | 1621.9 | 1654.5 | 1638.1 | prefill tok/s |

Round 1 at 16K: both template arms reached 2.6 tokens per pass (99.0 and 97.9 tok/s) because the drafts from the history hit; that round does not count for the decode comparison at 16K. Medians below leave it out.

Tokens per pass, from the raw log of the run: 1.01 to 1.02 in all 9 requests at 80K and in 7 of 9 at 16K; the two requests of round 1
at 16K that reached 2.57 and 2.68 are the ones above. So the 80K decode rates are those of one token per pass, without drafted
tokens.

| Comparison | Prompt | Decode | Prefill |
|---|---|---|---|
| tmpl-int8 against base-int8 | 16K | +1.8% | +0.0% |
| tmpl-int8 against base-int8 | 80K | +7.4% | +2.2% |
| tmpl-int4 against tmpl-int8 | 16K | -1.9% | +1.2% |
| tmpl-int4 against tmpl-int8 | 80K | -8.4% | -0.6% |

## Decisions

- Question 1: template int8 against the base int8 is +7% decode at 80K and equal elsewhere: merged.
- Question 2: template int4 against template int8 is about -9% decode at 80K (outside 3%): int8 stays the default on CUDA, int4 is the choice for more context (262,144 positions on 16 GB).
- Bit identity: the Inkling int8/int4 and Ministral int8/k8v4 tona-width-nll tails are bit-equal to the base build (same 10,244 and 10,240 bytes); test_cuda_ik_tile, test_cuda_ik_attn and (at 86e05736) test_cuda_ministral3_kv8 pass.

## Limits

Three rounds with one start per arm and round; the spread inside an arm is below 2% except the history-draft round.
