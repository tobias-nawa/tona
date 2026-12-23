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
- Commit `4777002a` plus this change. The queue ran the starts exclusively on the GPU, but the machine was not quiet:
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

## Reading

- Host reads are at most 7% of the prefill time on this setup (the difference to all experts resident), 6% at the link's
  rate. No scheme can remove more than that.
- A ring that copies the missing experts of a layer ahead into two device slots hides part of the copy behind the GEMM
  of the part before it. With the share the NVIDIA ring leaves exposed (0.6 of the copy time) and 0.12 ms per extra part,
  a layer with 13 missing experts in 2 parts of 7: copy 33 ms x 0.6 = 20 ms plus 48 visits x 2 tensors x 2 parts x 0.12 ms
  = 23 ms against the 40 ms of the direct reads now: a saving of about 0 to 13 ms per chunk, 0 to 2.4% of the chunk.
  The two slots take about 2 x 7 x 2.66 MB = 37 MB per tensor pair with parts of 7 experts, 128 MB with parts of 24.
  This estimate uses constants measured on another card and has not been run on HIP.
