# Images through Tona on Ornith with sequential positions, 2026-11-29 (#46)

## Plan

- Scope: `tona-server` with Ornith 1.5 35B (Q4_K_M, context 32,768) and its BF16 `mmproj`, HIP encoder with the tower streamed layer by layer
  from host memory (default), the 20-image set of `bench/vision/` (`run_tona.py`), greedy, `max_tokens` 48, one round, thinking not requested.
  The image rows take consecutive 1D positions (M-RoPE is not in the GPU kernels yet, `vision.positions` says `sequential`).
- Question: does the pipeline (decode, plan, virtual ids, encoder, embedding substitution, prefill, decode) answer the set, and how far does it
  get without M-RoPE? Decision: 20 of 20 or close keeps sequential positions as the working state while M-RoPE is built; clearly lower
  (clearly below the 20 of 20 of llama.cpp at 1,024 tokens, `2026-11-29-vision-yardstick-llamacpp.md`) makes M-RoPE the first item.
- Expectation: 18 to 20 of 20 correct. Source: llama.cpp on the same images and weights kept 20 of 20 at 1,024 tokens; the budget here is smaller (1,280 maximum, most images use 230 to 480).
- Active tooling: none. The first run of the server crashed at the first image: the dynamic MTP vocabulary indexed its table with a virtual id;
  fixed by ignoring ids outside the vocabulary there (`backend/mtp_vocab.h`).

## Result

| | value |
|---|---|
| correct | 20 / 20 (`2026-11-29-vision-tona-sequential-positions.jsonl`) |
| image tokens per request | 227 to 478, one page of 1,224 |
| request wall time (encode + prefill + 48 tokens) | 0.9 to 2.6 s, the 1,224-token page 7.5 s |

Not a speed claim: the wall time contains encoder, prefill and decode of one request each, one run, on a machine that was not quiet. The result is
inside the expectation; sequential positions do not hurt this set. Not checked: images late in a long context, several images in one prompt,
small text and 4K images (the harder set of step 5).

## Test conditions

Ryzen 9 9950X, RX 9060 XT (gfx1200), see `2026-11-29-vision-hip-encoder.md` for the report of the same day; `tools/quiet_check.py` warned (load, VRAM
held by others).
