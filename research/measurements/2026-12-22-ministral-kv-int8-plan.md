# Ministral 3 14B: int8 KV cache, measurement plan

Status: plan, nothing measured yet. HIP kernels are compiled. CUDA is written and passes a clang CUDA front-end check, not
nvcc. Metal is written (separate kernels in `kernels/ministral3_kv8.metal`, the shared attention shaders unchanged) and
not compiled or run: no Mac was available.

## Decision

K and V of all 40 layers are stored as int8 with one f32 scale per 32 values (`engine/models/kv_int8.h`, the row of
Inkling 2 Mini, Ornith and Bolt): 2,304 bytes per layer and position (F16: 4,096), 92,160 against 163,840 over 40 layers.
`TONA_MINISTRAL_KV=f16` selects F16. The format is part of the model fingerprint.

## Why the checks matter more here than for Inkling

Inkling keeps 16 of 24 visits in F16 rings and clips K and V before the write. Ministral 3 attends over every position in
every layer and has no clip, so a rounding error reaches every output. The default is int8 only if the checks pass.

## Prior art

Same as `2026-12-22-inkling-kv-int8-plan.md` (KIVI arXiv 2402.02750, KVQuant arXiv 2401.18079: 8 bit shows no loss that
matters; the 2 to 4 bit problems come from key outlier channels). No Ministral-specific int8 result was found.

## Steps (scripts in the hand-off, one per step, cheapest first)

| # | Question | Size | Expectation | Pass | Drop |
|---|---|---|---|---|---|
| M1 | Do the kernels write the host rounding and read it back like the F16 kernels? | `test_gpu_ministral3_kv8` | rows identical (identity RoPE) or within half a step; attention within 2e-3 | all cases ok | any case off |
| M2 | Does int8 change -log p on code and prose? | `tona-check --prefill` on two texts of about 5,500 tokens, paired, block bootstrap | mean delta below 0.01 nats, upper end of the 95% interval below 0.01 | upper end below 0.01 on both | mean at or above 0.01: default back to F16 |
| M3 | Speed at equal context | `scripts/ab.py`, 2K, 16K and 32K prompts, 6 rounds, paired | within +-2% | decode not below F16 minus the spread | more than 2% slower with no gain at 32K |

The planned context of both formats is read from the server log in M3 (one start each).
