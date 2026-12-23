# Inkling 2 Mini on HIP: expert reads from host RAM during a 20,000-token prefill (2026-12-23)

Issue: #1640

Counters added in this change: per weight layer and expert, the router picks are counted on the device (one atomic add,
no synchronization) and sorted into picks of experts in VRAM and picks of experts that the card reads from pinned host
RAM; `Backend::stats()` reports them as `expert_hits`, `gpu_direct` and `upload_bytes`, so `TONA_DECODE_DIAG=1` shows
them per request (with the time per pass), and one line per prompt chunk (time, MoE visits, distinct host experts, MB read
from host RAM). Chunk passes read each expert of a layer once, so their bytes are counted from the host's per-expert row
counts (exact); decode and verify passes are counted per pick (an upper bound for a verify pass that repeats an expert).

## Plan

- Question: how many percent of the prefill time are reads of experts from host RAM, and what could a device ring that
  copies the missing experts ahead save at the link's rate?
- Decision: a possible gain under 2% of the prefill time is a drop record; above it a design with its memory cost.
- Size: two starts of `tona-server` with the DSpark drafter on one prompt of 20,317 tokens (4 tokens out): the automatic
  context (262,144 requested, 255,486 given, 71 of 128 outer experts per layer in VRAM) and `--ctx 65536` (all experts in
  VRAM, the reference). 20 chunks of 1,024 tokens per start give the comparison per chunk; no repetition, because the
  question is a share, not a rate.
- Bit-equality of the counters: `tona-logits-dump` before and after, 200 ids, the last 8 rows, once with
  `TONA_DETERMINISTIC=1` (decode) and once with `--prefill` (chunks): both files identical.

## Test conditions

- CPU: AMD Ryzen 9 9950X; GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB; RAM 60.5 GiB; Fedora 44, kernel 7.3.4; hip 7.16
- Card rates measured by the server at start: copy inside the card 288 to 290 GB/s, host link 53 GB/s (49 GB/s in the
  second start)
- Code head `711f3c4e` (the build of the counters, rebuilt after the last edit; base `4777002a`). The queue ran the starts exclusively on the GPU, but the machine was not quiet:
  quiet check before and after "do not measure" (38% of the CPU threads used by other programs, load average 17, 1.65 GiB
  VRAM held by others, swap in use). The all-resident start had chunks of 800 to 980 ms in its middle part that the
  automatic start did not have; they are left out of the comparison below.

## Results

| Start | Experts per outer layer in VRAM | Prompt time | Chunk of 1,024 tokens (median, range) | Distinct host experts per chunk | MB from host RAM per chunk |
|---|---|---:|---|---:|---:|
| automatic context | 71 of 128 | 11.0 s | 544 ms (509 to 582) | 650 | 1,729 |
| `--ctx 65536` | 128 of 128 | 13.4 s (disturbed) | 523 to 542 ms in the quiet chunks | 0 | 0 |

In the seven chunks of the second start that the machine did not disturb, the automatic start was slower by 34 to 41 ms
per chunk (about 7% of 545 ms). Reading 1,729 MB at the measured link rate takes 33 ms (6% of the chunk). The card's direct
reads therefore run near the link rate (about 43 GB/s against 53); this is not the situation of the 4 times slower direct
reads on NVIDIA, because the HIP prefill groups the tokens by expert and reads each expert once per pass.

Decode: in the first start a 300-token request counted 173,952 picks, 5.0% of them on host experts, 8,628 reads of 2.66 MB
each (22.9 GB at most, 62.7 ms per pass while the machine was loaded).

## Counter cost (decode, always-on)

- Question: does the always-on pick counter (one atomic add per pick in the router kernel) cost decode time?
- Plan: Inkling only, 4 starts in the order A B B A (A = base `4777002a` build, B = `711f3c4e` build), 6 requests per
  start of 300 tokens at temperature 0 with six distinct prompts (a request number in the text, 1,815 prompt tokens
  each, no prefix reuse), `TONA_DECODE_DIAG` unset, the DSpark drafter on, exclusive queue, no builds during it.
  Pairs: request k of an A start against request k of the B start next to it (12 pairs, the order effect cancels
  between the two blocks). Metric: milliseconds per pass (generation time over passes), because tokens per pass differ
  with the text and tokens per second would mix that in. Keep rule: the 95% paired t interval excludes a loss above 0.5%.
- Result: A 33.78 ms per pass, B 33.39 ms per pass; B minus A -0.39 ms (-1.2%), interval [-0.79, +0.02] ms =
  [-2.3%, +0.04%]. The interval excludes a loss above 0.5%. The counters stay on in every pass. The quiet check before
  the runs said warning (load average 12, 1.65 GiB VRAM held by others), so the absolute numbers are 8% above those of the
  earlier idle start (36 ms in the first-request proof), the pairs are interleaved against that.
- Tokens per second of the same pairs: 68.3 against 66.6 (-2.5%, interval [-5.3%, +0.3%]) because the paired requests
  differ in tokens per pass (2.1 to 2.5); that metric is not used for the decision.

## Bit-equality of the committed build

`tona-logits-dump` of the base build and of the committed `711f3c4e` build, 200 ids, last 8 rows: identical with
`TONA_DETERMINISTIC=1` and identical with `--prefill`.

## Drop record: host ring for the prefill of Inkling on HIP

Not taken because the possible gain is below the 2% keep threshold (measured share, ring cost by calculation); cause:
the HIP prefill groups the tokens by expert, so each host expert is read once per pass (650 per chunk of 1,024 tokens,
1,729 MB) and the card reads it at about 43 GB/s of a 49 to 53 GB/s link, so host reads are 6% of a chunk at the link rate
and 7% measured against all experts resident; no copy scheme can remove more than that.

1. Cause measured: yes, the counters of this change (distinct host experts and bytes per pass, time per chunk).
2. Cost attacked: calculation only, not built. A ring with the NVIDIA constants (0.6 of the copy time exposed, 0.12 ms
   per extra part, parts of 7 experts, two slots of 37 MB) leaves 20 ms of copy plus 23 ms of part overhead against the
   40 ms of direct reads now: 0 to 13 ms per chunk, 0 to 2.4% of a chunk. The constants come from an RTX 5060 Ti and have
   not been measured on HIP.
3. Fresh search: not done in this change. Before the drop is final, run `tools/papers/scan.py` for expert offload
   prefetch rings and note date, topics and window here.
4. Result on record: see the first sentence of this section.

What brings the question back:

- A slower link (PCIe 3.0, or a card on x4 or x8 lanes) or fewer experts on the card (a smaller card, a larger context
  that takes VRAM, a bigger model). The host share grows with missing bytes over link rate.
- Estimate for a link of 12 GB/s, not measured: reading the same 1,729 MB takes 144 ms per chunk instead of 33 ms (4.4
  times), so the host share of a 545 ms chunk goes from 6 to 7% to about 25 to 30%. A ring that hides 40% of its copy
  would then save about 35 ms of about 650 ms (about 5%). This is the case to measure when someone with such a board
  appears: run the same prompt with `TONA_DECODE_DIAG=1` and compare the chunk time against the all-resident start.
- Tokens of the pass: shorter passes read the same experts for fewer tokens, so a prompt cut into smaller chunks
  (a chunk under 1,024 tokens) shifts the share up as well.
