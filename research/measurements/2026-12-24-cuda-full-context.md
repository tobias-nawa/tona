# CUDA: seven models filled to their full context on a 16 GB card (2026-12-24)

Question: does a full context load, fill, answer 40 needle questions and leave memory free on the RTX 5060 Ti 16 GB, with
the context the setup shows and the context the engine gives? The HIP counterpart is
[2026-12-24-hip-full-context.md](2026-12-24-hip-full-context.md).

## Plan (written before the run)

- Per model one server start as the setup writes it (one conversation, `TONA_CTX_AUTO=1`, the expert profile of the model,
  the drafter where the setup adds one), a document of the longest size that fits (the context the engine gives less the
  positions for the answers), `bench/needle/run.py` with 20 single and 20 multi needles and 1,024 tokens for a single
  answer, one text. A second start of the same model with `TONA_DETERMINISTIC=1` and one 64-token prompt twice.
- Expectation: shown context at 95% or more of the given one and never above it; 40 of 40 needles (the HIP run of the same
  day: 40 of 40 for Inkling and Ornith); lowest free memory above 300 MiB.
- Stop: the first error, free memory under 300 MiB, or when the 40 needles are in. No speed series; the prefill and
  decode figures are side numbers.

## Result (build `a2a6362b`)

| Model | Context shown | Context given | Shown / given | Filled (largest request) | Needles | Lowest free (MiB) | Prefill of the fill (tok/s) | Decode, long answer (tok/s) | Same answer in two starts |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| Ornith 1.5 35B A3B Q4_K_M, KV int8 (VRAM and RAM) | 262,144 | 262,144 | 1.000 | 255,513 | 40 of 40 | 398 | 537 | 33.7 | `1dd5fa9c` |
| Inkling 2 Mini IQ3_S, DSpark Q8_0, KV int8 | 139,264 | 145,793 | 0.955 | 141,987 | see below | 770 | 1,199 | 20.0 (18.0 to 25.2, 17 answers) | `61eb5e2b` |
| Inkling 2 Mini IQ3_S, DSpark Q8_0, KV int8, new needle wording, build `c94b4be1` | 139,264 | 145,793 | 0.955 | 137,417 (fill) | 40 of 40 | 770 | 1,183 | 24.3 (3 answers) | - |
| Ministral 3 14B Instruct Q4_K_M, KV k8v4 | 98,304 | 93,955 | 1.046 | 91,426 | 40 of 40 | 1,016 | 691 | 13.7 | `cb075c0c` |
| Qwen4 35B A3B Q4_K_M, MTP Q8_0, KV int8 | 262,144 | 262,144 | 1.000 | 255,479 | 40 of 40 | 740 | 750 | 59.5 | `d2e78748` |
| Coder IQ1_M, MTP Q8_0, KV int8 | 262,144 | 262,144 | 1.000 | 255,513 | 40 of 40 | 690 | 302 | 28.6 | `8629da89` |
| Bolt 74B A9B 24GB, DFlash, KV int8 | 262,144 | 262,144 | 1.000 | 254,189 | 37 of 40 | 482 | 756 | 42.5 | `7d4bed20` |
| Bienenelfe 1.1 IQ2_XS, KV NVFP4 | 262,144 | 262,144 | 1.000 | 254,157 | 31 of 40 | 852 | 765 | 30.5 | `71c6c059` |

- Context shown is what the setup prints for the model, given is the context the engine reports after the load. Every
  model shows at or below what the engine gives except Ministral: the setup showed 98,304 positions in this build and
  the engine gave 93,955 (1.046, over by 4,349). The setup shows 91,536 since the fix, below the 93,955 the engine gives.
  Inkling shows 139,264 and the engine gives 145,793 positions on the idle card.
- The fill is one request on a cold prompt cache (Inkling: 141,269 tokens in 117.8 s on the repeat start). Every later
  question reused the prefix (for example Ornith 254,738 tokens from the cache, 30 computed).
- Decode is the rate of the one long answer (216 to 654 tokens) at the full context, taken after the needles; Inkling
  gives the mean and range of its 17 answers of 100 tokens or more. It is not a speed measurement.
- Lowest free is the minimum over the whole start, read once a second. Ornith's 398 MiB is the card with the whole cache
  filled (the reserve of that build was 768 MiB); the later build `4e1d13a0` keeps 768 MiB at the same fill, see
  [2026-12-24-cuda-load-outside.md](2026-12-24-cuda-load-outside.md).
- Pinned expert RAM and slots per layer: Ornith 129 slots, 19.8 GB; Inkling 124 slots, 0.2 GB; Ministral none; Qwen4 108
  slots, 18.7 GB; Coder 26 slots, 25.5 GB; Bolt 118 slots, 17.6 GB; Bienenelfe 253 slots, 19.5 GB.
- Qwen4 with four conversations (`TONA_SEQS=4`): the setup shows 262,144 per agent, the engine loads 262,144 with 74 slots
  per layer; conversation 0 filled 261,849 tokens and conversations 1 to 3 8,014 each, every answer had its own code and
  none of the others.

### Needles

- Ornith, Ministral, Qwen4 and Coder: 40 of 40 (20 single, 20 multi), 95% interval 91.2 to 100.0%.
- Bolt: 37 of 40 (19 of 20 single, 18 of 20 multi). The identical run with `TONA_KV_FORMAT=f16` gave 37 of 40 as well
  with the same three misses, so the misses belong to the model, not to the int8 cache.
- Bienenelfe: 31 of 40 (17 of 20 single, 14 of 20 multi) at 254,217 tokens. No control with another KV format: NVFP4 is the
  cache format of this model, so a control would test another model.
- Inkling (141,255-token prompt): the first run gave 20 of 40 (single 0 of 20, multi 20 of 20) and the repeat 15 of 40
  (single 15 of 20, multi 0 of 20). In the repeat the answers were refusals on the words "access code" in the question,
  not wrong codes; the wording of the needle test is changed in the tree. The refusals of the first run were not read
  one by one. The Inkling needle count is therefore not a full-context result and is not compared with the 40 of 40 of
  the HIP run.
- Inkling with the new wording (part numbers instead of "access code"), one text, one start, Lookback off, build `c94b4be1`,
  idle card: 40 of 40 (20 of 20 single, 20 of 20 multi; no wrong, refused, cut or empty answer), 95% interval 91.2 to
  100.0%, 8 of 8 at every depth. The text was built for 137,427 tokens (the setup's 139,264 less the single answer
  limit and the question, over the share the text builder overshoots); the fill was 137,417 tokens on a cold cache in
  116.2 s, every later request read 137,398 tokens from the cache. The lowest free memory over the start was 770 MiB.
  The two earlier runs stay in the table with their numbers. They differ from this run in the wording of the question,
  which was changed on purpose, and also in the program version (`a2a6362b` against `c94b4be1`), so the run shows that
  the context holds with the new wording, not which of the two causes moved the count.

### Determinism

Each model answered the same 64-token prompt twice in a second start with `TONA_DETERMINISTIC=1`: the first answer
computed the prompt, the second read it from the cache, and both had the same answer hash (the short hash is in the table).

### Test conditions

- CPU: AMD EPYC 7B13 64-Core Processor, 122 cores / 122 threads
- GPU: NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM
- RAM: 396.4 GiB
- OS: Ubuntu 22.04.5 LTS, kernel 6.8.0-59-generic (x86_64)
- Driver and toolkit: cuda 13.0, NVIDIA driver 580.196.07
- Build `a2a6362b`, `TONA_CTX_AUTO=1`, `TONA_SEQS=1`; the memory proof of the later build `4e1d13a0` is in
  [2026-12-24-cuda-load-outside.md](2026-12-24-cuda-load-outside.md)
- `tools/hw_report.py` and `tools/quiet_check.py` were not taken at the time of these starts. Recorded per start: the load
  average before it (1.20 Ornith, 1.80 Inkling, 7.45 Ministral, 4.75 Qwen4, 8.77 Coder, 1.58 Bolt, 4.52 Bienenelfe) and
  that a build of another queue ran beside the fill and the needles in every start, so the prefill and decode figures
  are side numbers and carry no claim. The same two tools on the same machine at 2026-12-24 06:51 (farm clock), while a
  later comparison ran on the card, warned "do not measure" (GPU 100% busy, 14.7 GiB of the VRAM held by other programs);
  that is not the condition of these starts. The memory figures are differences within one start, which a constant hold of
  other programs does not change.
