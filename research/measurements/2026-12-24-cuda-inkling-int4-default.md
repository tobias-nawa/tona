# CUDA: Inkling 2 Mini starts with int4 KV rows (2026-12-24)

Question: may CUDA start Inkling 2 Mini with the packed 4-bit KV rows (int4) instead of int8, so that the same card holds
more context, without losing speed on a short chat or quality?
Decision rule (written before the runs): the context rule counts the short chat; int4 is accepted when a short chat (2K
prompt, 200 tokens, drafter on) loses at most 10% decode speed against int8 and the likelihood of int4 against int8 shows
no block above +0.010 nats per token.

## Plan (written before the runs)

- Arms: `TONA_KV_FORMAT=int8` and `int4`, drafter on (`--dflash`, as shipped), `TONA_CTX_AUTO=1` with a request of
  262,144, one start per arm, order A B B A, build `1fce5974` (rc9-next plus the prefill yield), farm builds held for the
  last three starts.
- Measured per start: the context the engine loads, slots per layer, decode of three short chats (2K, 200 tokens), fill of
  one cold 84,350-token prompt (prefill), decode of the next 100 tokens.
- Stop: one pair for the fill and the short chat when both pairs agree within the spread.

## Results (RTX 5060 Ti 16 GB, idle card, farm held)

| KV | Context loaded | Slots per layer | Short chat decode (tok/s, mean of 6) | Fill of 84,350 tokens (s) | Decode after 84K (tok/s) |
|---|---|---|---|---|---|
| int8 | 145,793 | 124 | 69.35 (70.5 68.3 70.7 / 69.2 67.7 69.7) | 55.9, 55.9 | 26.4, 26.3 |
| int4 | 230,118 | 124 | 68.83 (67.1 69.6 70.8 / 68.0 68.8 68.7) | 56.4, 56.5 | 23.9, 24.9 |

- int4 against int8: context +57.8%; short-chat decode -0.7% (spread inside an arm about 3 tok/s: not different); fill of
  an 84K prompt +0.9% (both arms agree to 0.5 s); decode at 84K depth -7.4% (tokens per pass 1.83 against 1.66 to 1.72, part of
  it drafter acceptance on a different text).
- An earlier pair without the drafter at a farm load of 25 to 50 gave decode at 82K of 46.4 and 46.2 tok/s (int8) against
  42.5 and 42.7 (int4), -8.1%: the decode numbers do not move with load; the fill times of that pair (57 to 95 s) did, and
  are not used.
- Answers differ between the formats (hash of the 84K answer differs), as expected for different cache rounding; that is
  what the likelihood below measures.

## Quality

Likelihood of int4 against int8 by position on the AMD card, same weights and rows: `2026-12-24-inkling-int4-long-reasoning-plan.md`
(result of the long code text): 147,438 scored tokens of a 155K-token code base, all blocks between +0.001 and +0.0054
nats per token (upper end of any block +0.0082, line +0.010), no growth with position; prose of 101K tokens +0.0036 to
+0.0059. A needle test at 150K to 200K tokens decides whether the default stays; if it finds lost details,
`kKvDefaultCuda` returns to int8 before the freeze.

## Setup numbers (the same planner as the engine)

Setup plan on the head `3f4cc87e` (installer `test_kv_shown`, shown context, 16 GB card, 15,848 MiB free): int8 idle 158,483,
beside a 2,184 MiB program 94,320; with the int4 constant idle 249,045 and beside 110,808. The engine on `68cb8e4a` gave
164,597 and 96,868 with int8 (the setup stays at most 3.7% below); the int4 context of the engine on the joined head is
measured in the common test. Ministral 3 14B is unchanged (91,536 shown, 93,955 given).

## Test conditions

- CPU: AMD EPYC 7B13 64-Core Processor, 122 cores / 122 threads; GPU: NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM, PCIe 4.0 x8
- RAM: 396.4 GiB; OS: Ubuntu 22.04.5 LTS; driver 580.196.07, CUDA 13.5
- Inkling 2 Mini IQ3_S (GSQ-RCO), DSpark drafter Q8_0, `TONA_LOOKBACK=off`, `TONA_SEQS=1`
- 1-minute load average at the start of the four starts: 22.2 (first int8 start, farm still building, fell to 19 during
  it), 19.2, 5.2, 1.7; the short-chat values of the first start agree with the quiet starts within the spread
- `tools/quiet_check.py` was not run around these starts: the farm hold and the load average stood in for it
