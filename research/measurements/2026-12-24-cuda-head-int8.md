# The MTP head cache in int8 rows on CUDA (#1646)

Date: 2026-12-24

## Plan (written before the run)

- **PROOF:** the head of Ornith, the Coder, and Qwen 4 keeps its cache in the trunk's int8 row format. Tokens are equal
  under `TONA_DETERMINISTIC=1` (drafts are verified); tokens per pass differ by at most 1% against the kept build with
  an F16 head. A larger loss gets a record and a search for the cause before the change merges.
- **NOT BIGGER:** two code prompts, 2K and 20K tokens, the same decode length for both builds, 3 rounds paired in one
  session; the mini-model switch run needs equal trunk tokens, equal head picks, 0 stale.
- **STOP:** each round ends at the decode length; stop at once if the card is not free or a build starts.
- **Expectation:** tokens per pass within -1..0%. The head's K and V see the same int8 rounding the trunk's attention
  already accepts; the draft only has to match the verifier's pick, not the exact logits.
- **Builds:** A = the build before the change (int8 trunk, F16 head), B = the build with it.

## Bytes (from the layout, host test `test_cuda_kv_plan`, `test_cuda_kv_realloc`)

| Item | F16 head | int8 head |
|---|---|---|
| Bytes per cell, K plus V (Ornith, Coder, Qwen 4: 2 KV heads of 256) | 2,048 | 1,152 |
| V plane | same as K | none (K holds both) |
| Head at 262,144 cells | 512 MiB | 288 MiB |
| Growth peak (old plane next to the new one, last step) | 131,072 x 1,024 B | 131,072 x 1,152 B = 144 MiB |
| Stash planes added per conversation | 2 | 1 |
| Stash growth against a trunk-only snapshot | about 17% | about 9% |

The stash and peak figures are arithmetic from the layout; the stash share of one conversation is to be confirmed on
the card (row `stash bytes` below).

## Results (to be filled after the card run)

| Check | Result |
|---|---|
| Compile of Ornith, Coder, Qwen 4 | - |
| `backend_mini_check.py --backend cuda --only ornith,coder`, MTP switch (equal tokens, equal head picks, 0 stale) | - |
| Same with `TONA_KV_FORMAT=f16` | - |
| Tokens per pass, 2K code prompt, A / B, 3 rounds | - |
| Tokens per pass, 20K code prompt, A / B, 3 rounds | - |
| Stash bytes of one conversation, A / B | - |

### Test conditions

To be filled from `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` before and after the run.

## Prior art

- llama.cpp takes a cache type for the draft model's K and V apart from the main model (`-ctkd` and `-ctvd`; f16 by
  default, also bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1).
- vLLM's speculative config has `kv_cache_dtype` for the draft model; unset, it inherits the target's (vllm-project/vllm
  PR 32165). arXiv 2611.20565 states a 66% to 71% smaller draft cache with the target cache unchanged (the paper's own
  claim, not measured here). No published acceptance numbers for a quantized draft KV were found; the tokens per pass
  above are the evidence for this engine.
