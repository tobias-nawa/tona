# CUDA page reader: tower and text model on the card, memory lent by the chat model

Status: kept. One real page equals the CPU reader; the tests of tower, text model and cache loan pass on the card.

## Question

Does the document reader (tower F16, text model Q8_0) read a real page on an NVIDIA card with the same text as the CPU
reader, in memory that the engine lends between chat passes, and do the loan tests keep the chat's logits bit for bit?

## Change

- `engine/backends/cuda/models/mineru/`: tower and text model on the card, built from the named pieces of the shared
  plan (`engine/models/mineru/gpu_pieces.h`, `gpu_plan.cpp`): the plan sums the list and the build takes every piece by
  name, so a count and a placement cannot differ.
- `Backend::lend_scratch` on CUDA: expert slots (Ornith, Coder, Bolt, Bienenelfe) or the one block of the cache
  (Ministral, Inkling) is lent between passes; the live rows wait in RAM and return to the same addresses
  (`engine/core/memory/state_block.h`).
- Default on, `TONA_READER_GPU=0` keeps the CPU path (same default as AMD).

## Plan

| Item | Value |
|---|---|
| Hardware | RTX 5060 Ti 16 GB, rented machine, no other job of ours on the card |
| Model | MinerU 2.5 Pro, text Q8_0, tower F16; one page of 1000x1300 pixels, 256 tokens, 8 CPU threads |
| Pass rule | page text equal to the CPU reader's text; tower rows within 5e-3 relative L2 of the FP32 oracle; loan tests 0 rows not bit-identical |
| Stop | first failing test, or the page |

`tools/hw_report.py` and `tools/quiet_check.py` were not run: the machine is rented and runs only our jobs.

## Results

| Test | Result |
|---|---|
| Tower, synthetic, resident and streamed (1 image, 64 rows) | relative L2 3.86e-04, largest 3.21e-04 |
| Tower, synthetic, 3 images (204 rows) | relative L2 3.93e-04, largest 3.15e-04 |
| Tower, 16 small images (1024 rows) | relative L2 3.97e-04, largest 3.48e-04 |
| Tower, real file, 2 images (140 rows), resident and streamed | relative L2 1.93e-03, largest absolute 14.3 (large activations of the last layers) |
| Text model, real file, 2 sequences, 1 prompt pass and 16 steps | worst top-8 logit difference 0.647, top-1 misses 1; CPU reader against the oracle: 0.571, 1 miss |
| Cache loan, Ministral 3 mini, int8 and F16 KV, three scenarios, fill 0xA5, none, zero | 109 rows, 0 not bit-identical in every run |
| One real page, CPU reader | request 172.09 s (earlier run 248.02 s, loaded machine); load 0.06 s |
| One real page, card | texts equal; request 4.58 s (earlier run 4.66 s); load 0.63 s; tower 1.997 s in 1 call, text 2.391 s in 141 calls; prompt 1681 tokens (image 1656), 140 new |
| Tower rows against the oracle on the page | 64 rows, relative L2 2.03e-03, worst row 32 (3.5e-02) |

One page per path, one run each (the first card run and the second differ by 2%). The seconds are request totals, decode
and prefill together.

### A page during the model load

Builds aef4d96c and before: a page that arrived while Ornith loaded got the reader for an empty card, found 226 MB free
beside the loading model and was read by the CPU to its end (about 17 minutes on the busy machine). Build ea81646d, same
card and page, Ornith Q4 with a context of 16,384, one run: the port answers after 0.5 s, the page is sent at 0.6 s, the
load ends at 28.5 s, the page is done at 34.1 s, 5.6 s after the load. The reader borrowed 1,433 MB from the slots of the
last five layers for up to 16 blocks at a time; no part of the page ran on the CPU. The chat after it answered normally
in 0.3 s.

## Faults found on the way

- Tower arena short by 9,961,472 bytes (8192 patches times 608 padded columns times 2 bytes): the old byte count omitted
  the piece `work.patches`. The shared list names it; the build fell back to the CPU until then.
- The tower build took two staging slots when the list names `min(2, layers)`: a tower with fewer than two layers failed
  with "reader piece not listed". The build now takes as many as the list.
- The list of attention groups had `n / 64 + max_seqs + 1` entries on CUDA; a batch of many small images needs
  `n / 64 + n / 4 + 1`. Now the list counts that, and the tower test has a case with 16 small images.
- The Ministral loan test reported 24 of 109 rows not bit-identical (int8 and F16). The fault was in the test: after a
  prefill it compared against a reference made of single passes, and the prefill kernels write other rows than single
  passes. The reference is now the same prefill without a loan; all three scenarios show 0 differences, also with fill
  -1 (lend without writing) and fill 0.
- The synthetic text model had head size 16, which the text kernel does not have (64 and 128): the test model now has
  64, and a build with 16 stays an error.

## Not measured

- Reader pages beside a running chat, Inkling at 128K positions, and the image chat on the card (lines RP1 to RB1 of the
  common test).
- More than one page, other page kinds, and the speed of the text model against the HIP reader.
