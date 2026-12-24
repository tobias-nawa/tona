# Inkling 2 Mini: int8 KV cache of the global visits, measurement plan

Status: plan, nothing measured yet. Kernels of HIP are compiled, CUDA and Metal are written and uncompiled.

## Decision

The K and V of the 8 global visits are stored as int8 with one f32 scale per 32 values (`engine/models/kv_int8.h`,
the row of Ornith and Bolt). Row per position over the 8 visits: 18,432 bytes (F16: 32,768; 1.125 bytes per value).
The rings of the 16 local visits and the DSpark cache stay F16. `TONA_INKLING_KV=f16` selects F16 on every backend.
The state of the two formats differs in the model fingerprint, so a prompt-cache file of the other format is not read.

## Prior art

- KIVI (arXiv 2402.02750) and KVQuant (arXiv 2401.18079): keys need per-channel scales and values per-token scales at
  2 to 4 bit because of outlier channels in the keys. At 8 bit the literature and production engines report no loss
  that matters. Inkling has no RoPE and clips K (L2, qk_clip 22.63) and RMS-normalizes V before the write, which bounds
  the magnitudes, so one scale per 32 values of the same vector is used for both.
- No controlled int8 per-group needle study was found; a single-author llama.cpp report (Qwen3.6-27B, 262K context)
  finds q8_0 KV at the ceiling for single-hop verbatim recall. That is one model and one task, so the needle test below
  is ours.
- Ornith and Bolt in this repository already use the same row.

## Questions, sizes, expectations (per docs/contribute/measurement.md)

All runs: `TONA_DETERMINISTIC=1` unless stated, `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` before
and after, the machine quiet, F16 baseline in the same session through `TONA_INKLING_KV=f16`.

| # | Question | Size | Expectation | Pass | Drop |
|---|---|---|---|---|---|
| 1 | Does each GPU kernel give what the oracle gives? | `test_gpu_inkling_ops` (HIP), `test_cuda_ik_attn` (CUDA), `test_inkling2_metal` | write byte-identical to the host; attention within 2e-3 | all cases ok | any case off |
| 2 | Does the full forward equal the oracle with `TONA_REF_KV8=1`? | `test_gpu_inkling_forward`, 64 tokens | tokens identical | identical tokens | a token differs |
| 3 | Perplexity, code and prose | the sets of docs/backends/README.md#checks, 3 runs each | within 0.5% relative of F16 | within 0.5% | above 1% |
| 4 | The checks of docs/backends/README.md#checks | full set | as F16 | all pass | any check fails |
| 5 | Needle retrieval | 16K, 32K, 48K, 64K, 80K, then 120K and 160K; 20 needles per length, 3 depths; the corrected needle bench with an answer budget for a thinking model | no more than 1 miss more than F16 per length | equal within 1 | 2 or more misses more at one length |
| 6 | Decode speed at equal context | `scripts/ab.py`, 2K, 16K, 64K, 120K to 160K, 5 runs, spread reported, decode labeled | not slower than F16 within noise; faster at long context (less KV read) | not below F16 minus spread | more than 2% slower with no gain at long context |
| 7 | Prefill speed | same lengths, prefill labeled | equal within noise | as above | more than 2% slower |
| 8 | DSpark acceptance | same prompt set with and without int8, acceptance per position | within 1 point of F16 | within 1 point | below by 2 points |
| 9 | Context on 16 GB | start with `TONA_VRAM_GB` 16, wanted 262144, free VRAM log | about 165,000 positions where 92,901 fit in F16 | at least 160,000 | below 150,000 |
| 10 | 16 GB card with about 3 GB held by other programs | dummy allocation of 3 GB, context at least 65,536, an agent request of 13.6k tokens, free VRAM never below the reserve in a long prefill | holds | holds | any dip below the reserve |
| 11 | Drafter on and off against today | decode, same card, int8 against F16 | as 6 | as 6 | as 6 |

CUDA and Metal repeat 1, 2, 5, 6 on their hardware (NVIDIA 16 GB and 8 GB, Windows, M1 Max). Nothing of CUDA or Metal
has been compiled in the build that wrote this plan.

## Result rows

To be added to `BENCHMARKS.md` after the runs. A gain is never dropped without a drop record
(docs/contribute/measurement.md).
