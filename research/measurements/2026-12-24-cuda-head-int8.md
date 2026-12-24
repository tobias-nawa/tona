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
- **Builds:** A = `28f34a45` (int8 trunk, F16 head), B = `394cb4d1` (int8 head).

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

## Results

Tokens per pass: 400 decoded tokens, `TONA_DETERMINISTIC=1`, one server start per cell, one run each (no spread; the
plan asked for 3 rounds, so each difference below is one pair and not yet a measured margin). Build B = `394cb4d1`
(int8 head), build A = `28f34a45` (F16 head, int8 trunk). The later fix `fccb2f7b` changes only the restore of a
snapshot, not the decode path; this record sits on top of it.

| Model, prompt | Tokens per pass A (F16 head) | B (int8 head) | Difference | Answers |
|---|---|---|---|---|
| Ornith, 2K code prompt | 2.46 | 2.48 | +0.8% | equal |
| Ornith, 20K code prompt | 2.31 | 2.36 | +2.2% | equal |
| Qwen 4, 2K code prompt | 2.22 | 2.22 | 0.0% | equal |
| Qwen 4, 20K code prompt | 2.31 | 2.33 | +0.9% | equal |

No pair is below the plan's limit of -1%. The gains of +0.8% to +2.2% are of the size of run-to-run noise for single
runs and are not claimed as a gain. The Coder is not in this table (not measured).

| Check | Result |
|---|---|
| Compile of Ornith, Coder, Qwen 4 | compiled on the farm (`394cb4d1`) |
| MTP switch check (equal tokens, equal head picks, 0 stale) | failed on `394cb4d1` for Ornith and the Coder: the restore refused every snapshot with a head (fixed in `fccb2f7b`); passes on `d751bed6` for both, int8 and F16 rows: picks equal, 96 head passes with and without the switch, snapshot bytes equal |
| Restart with the SSD cache, real Ornith with the head, build `aa663b23`, context 16,384 | stopped after turn 2 and started again on the same folder: 8,130 of 8,130 prompt tokens reused, from the SSD in 228 ms, the same 72 tokens as without the restart, 3.43 tokens per pass |
| Stash bytes of one conversation, A / B | - |

## The same check on AMD (HIP)

RX 9060 XT, 16 GB; the head keeps F16 rows there. Before, a restored chat took every row of the head as computed, also
the rows the head had not reached. Mini models, `TONA_DETERMINISTIC=1`, two chats, 105 prompt tokens, 24 tokens after the
switch, the head up to date (lag 0) and 3 tokens behind (lag 3):

| Build | Model | Lag | Picks | Rows not computed, stayed / restored | Snapshot bytes |
|---|---|---|---|---|---|
| old restore | Ornith, Coder | 0 | equal | 0 / 0 | equal |
| old restore | Ornith, Coder | 3 | differ | 3 / 0 | differ |
| `0a83a59e` | Ornith, Coder | 0 | equal | 0 / 0 | equal |
| `0a83a59e` | Ornith, Coder | 3 | equal | 3 / 3 | equal |

Restart, real Ornith Q4_K_M, build `0a83a59e`, one chat of 8,529 prompt tokens, context 32,768, greedy: the server is
stopped after turn 1, started again on the same cache folder, and turn 2 follows. 8,529 tokens are reused, the snapshot
comes back from the SSD in 59 ms. Turn 2 gives the same text as without the restart when both arms compute the same
tokens after the restore point (83). In a first run the arm without the restart had also kept the 60 tokens of its last
answer, which the restarted one computed again as a part of the prompt; there the two texts part after 84 characters.
Decode and prefill passes are different kernels, and with the same recompute in both arms the difference is gone.

### Test conditions

Card and host details are in the farm's run record; `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` before
and after are still to be attached.

## Prior art

- llama.cpp takes a cache type for the draft model's K and V apart from the main model (`-ctkd` and `-ctvd`; f16 by
  default, also bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1).
- vLLM's speculative config has `kv_cache_dtype` for the draft model; unset, it inherits the target's (vllm-project/vllm
  PR 32165). arXiv 2611.20565 states a 66% to 71% smaller draft cache with the target cache unchanged (the paper's own
  claim, not measured here). No published acceptance numbers for a quantized draft KV were found; the tokens per pass
  above are the evidence for this engine.
