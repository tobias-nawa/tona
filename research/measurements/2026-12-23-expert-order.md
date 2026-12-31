# Which Inkling experts stay in VRAM: the most picked ones, from a shipped profile, 2026-12-23

Question: when a card cannot hold every routed expert, the resident set was the first n by index. The router does not
pick uniformly, so a profile that keeps the most picked experts should lower the share of picks that read host memory
over PCIe (#1636).

## Plan

- Scope: Inkling 2 Mini IQ3_S (24 layers, 128 experts, 8 picked), HIP, RX 9060 XT (`gfx1200`, 15.9 GiB), packed 4-bit
  rows, `TONA_LOOKBACK=off`, one sequence.
- Pick counts: a counter in the router kernel (`TONA_EXPERT_PROFILE_OUT`, same file format as the Mega path) over the
  answers to the prompts below; share of picks that land on the n least picked experts, averaged over the 24 layers.
- Speed: eight prompts of about 1,300 tokens, 300 tokens each, greedy, drafter on, order A B B A (same as p9s). Arms:
  request 262,144 with index order against the shipped order; automatic context (`TONA_CTX_AUTO=1`) with both.
- Expectation: the shared share of picks on the missing experts falls to a third or less at 10 and 16 missing and to
  about half at 34; ms per pass at 262,144 falls by about a third of the 6.4% the index order lost (p9s); the automatic
  context rises at the same loss.
- Tooling: other programs held 1.66 GiB of VRAM during p9o (quiet check warning), so absolute contexts and expert slots depend on it. `tools/hw_report.py` and `tools/quiet_check.py` before and after each stage; the quiet check warned in every
  stage below (1.66 GiB of VRAM held by other programs), so the card had less room than in the earlier runs: 71 of 128
  outer experts resident at 262,144 instead of 94.

## Where the prompts come from

All prompts were written for this measurement; no foreign text is in them. The profile file holds counts only (24 x 128
integers and a 129-value table), no text. Counts came from the engine's own answers, so mostly decode picks (300 to 700
tokens per answer against 10 to 60 prompt tokens).

- Train (66 prompts, 500 tokens each): prose and chat in 10 languages (English, German, French, Spanish, Chinese, Japanese,
  Russian, Portuguese, Arabic, Hindi), 11 programming languages (Python, Rust, Go, C++, TypeScript, SQL, Bash, Java,
  JavaScript, Kotlin, C, plus code explanation and bug fixing), JSON, YAML, regular expressions and tool calls, reasoning
  and math with thinking.
- Held out (20 prompts, whole languages and formats that are not in the train set): Korean, Italian, Turkish, Dutch,
  Polish, Ruby, PHP, Swift, Lua, Haskell, HTML, XML, CSV, Dockerfile, a tool call.
- Earlier counts: p9pk (4 starts: 8 short prompts, 50 KB of code, 50 KB of prose, 17 KB of German app strings; all
  prefill and decode) and p9pd (8 short prompts, 700 tokens each, mostly decode).

## Share of picks that hit the n missing experts (mean of 24 layers)

| Missing experts n of 128 | Index order (today) | Order from the train set, on train | on the held-out set | on p9pd (short prompts, decode) | Best order on the held-out set itself |
|---|---|---|---|---|---|
| 10 | 0.079 | 0.013 | 0.022 | 0.022 | 0.012 |
| 16 | 0.127 | 0.026 | 0.041 | 0.042 | 0.026 |
| 34 | 0.267 | 0.085 | 0.111 | 0.113 | 0.085 |
| 48 | 0.383 | 0.148 | 0.181 | 0.182 | 0.148 |

Index order is uniform (n / 128). The held-out share is about 30% above the train share, so the planner takes the larger
of the two: the shipped profile carries the held-out table, measured with the train-only order, and
`default_pick_order` takes the maximum per n. The shipped counts are train plus held-out (more varied text); the shipped
order is therefore at least as good as the train-only order the table was measured with. Earlier splits of whole text
kinds (learned on three of the four p9pk texts, tested on the fourth): 0.012 to 0.028 at n = 10, 0.027 to 0.053 at 16,
0.085 to 0.163 at 34. Decode alone (p9pd, 42,784 picks per layer) skews as much as prefill and the order learned on
prefill sets transfers (0.015, 0.032, 0.105 at n = 10, 16, 34 against 0.074, 0.122, 0.262 by index); rank correlation of
the per-layer order between decode and prefill counts: 0.65.

## Bits

Wide prefill with fixed settings (`TONA_DETERMINISTIC=1`, `TONA_THINK_RESERVE=0`, `TONA_INKLING_DET_STEPS=0`,
`TONA_INKLING_KV=int4`, no drafter), request 262,144 so that experts are missing (119 of 128 outer experts resident),
index order, shipped order, index order again (p9e): reply sha at 4K 342fb0fb56913d81 and at 16K 4629c800645023c6 in all
three starts. (The extras chosen at this request are chunk 1024 and FP8 copy off; the same settings gave 342fb0fb56913d81
on the earlier probe build, so the number is the old one.) Placement changes addresses only.

## Speed with experts missing (p9o, 8 prompts, drafter on)

Request 262,144 (71 of 128 outer experts resident, 255,990 positions; four starts, order A B B A, index order against
shipped order):

| Prompt | ms per pass index | ms per pass shipped | Change | Decode tok/s index | Decode tok/s shipped |
|---|---|---|---|---|---|
| 1 | 36.66 | 33.21 | -9.4% | 73.9 | 74.5 |
| 2 | 38.61 | 35.99 | -6.8% | 79.0 | 84.0 |
| 3 | 39.83 | 37.65 | -5.5% | 80.1 | 85.8 |
| 4 | 32.45 | 31.74 | -2.2% | 58.0 | 65.8 |
| 5 | 35.48 | 35.54 | +0.2% | 65.1 | 63.5 |
| 6 | 36.55 | 35.09 | -4.0% | 74.2 | 82.3 |
| 7 | 34.37 | 31.75 | -7.6% | 61.1 | 67.4 |
| 8 | 34.62 | 32.15 | -7.1% | 64.7 | 68.8 |

Mean ms per pass -5.3% (range -9.4% to +0.2%), decode tok/s +6.6%. Spread between the two starts of one arm: 0.0% to
6.1% (median 0.9%).

Automatic context (`TONA_CTX_AUTO=1`, same card state): index order planned 158,988 positions with 112 of 128 outer experts
resident; shipped order planned 230,210 positions (+44.8%) with 81 of 128, because the loss formula now sees the lower
share of picks on missing experts.

| Prompt | ms per pass index | ms per pass shipped | Change | Decode tok/s index | Decode tok/s shipped |
|---|---|---|---|---|---|
| 1 | 33.07 | 32.45 | -1.9% | 74.5 | 69.5 |
| 2 | 35.16 | 35.34 | +0.5% | 86.9 | 84.6 |
| 3 | 36.02 | 36.48 | +1.3% | 89.4 | 88.4 |
| 4 | 32.36 | 32.26 | -0.3% | 71.7 | 71.6 |
| 5 | 33.38 | 32.32 | -3.2% | 73.7 | 69.3 |
| 6 | 34.55 | 34.21 | -1.0% | 84.8 | 85.2 |
| 7 | 31.37 | 31.73 | +1.1% | 66.1 | 67.8 |
| 8 | 32.08 | 32.07 | -0.0% | 72.9 | 71.1 |

Mean ms per pass -0.4% (range -3.2% to +1.3%, inside the 0% to 2.9% spread of the index arm), decode tok/s -2.0%
(tokens per pass differ by prompt in both arms: 2.08 to 3.23). Decode, one sequence, 300 tokens per request; prefill
not measured here.

## Load time

The weights load took 1.3 to 1.5 s in every start with either order (2.7 s in the first start after a pause, 2.2 s in
the first of p9e): copying single experts instead of one block costs nothing measurable.

## What the CUDA backend does with it

1. In the Inkling weight loader, build the order with `backend::default_pick_order(key, backend::inkling_mini_profile(),
   log)` (key: layers, experts, type and shape of the first expert tensor, see `expert_key.h` in the HIP backend).
2. Where `n` experts of a layer go to VRAM, copy the experts of `hot_first[0..n)` into the device block in that order and
   fill the per-expert pointer table (device block for those, host block for the rest in index order); addresses only.
3. Give the planner `budget.cold_share = order.cold_share` (`VramBudget`, `vram_plan.h`); nothing else changes there.
4. Check bits with one wide-prefill reply sha at a request that leaves experts missing, index order
   (`TONA_EXPERT_PROFILE=none`) against shipped order; the routing math is the same, so the HIP counts apply to the same
   model file. A CUDA counter is only needed to build a profile for another quantization.
5. Measure ms per pass and decode tok/s, index against shipped, as in the p9o table above.

## Planned automatic context per card (calculated, not run)

Planner `plan_default_context` with the unit-test geometry of `test_kv_plan.cpp` (IQ3_S: 1.5 GB dense, 9.5 GB experts, 0.75
GB buffers, 0.55 GB drafter, 0.5 GB held by the desktop, 1.0 GB reserve, 169 MiB runtime, int4 rows, wanted 262,144).
Experts missing at the smallest offered context count first; the loss budget (2.9% of decode, 0.49 per unit of pick share)
buys positions with the next coldest experts.

| Card | Index order (uniform picks): context, expert slots | Shipped order: context, expert slots |
|---|---|---|
| 8 GB | 120,442, 30 | 116,845, 31 |
| 12 GB | 120,442, 84 | 149,680, 80 |
| 15 GB | 154,787, 120 | 254,385, 106 |
| 16 GB | 252,444, 120 | 262,144, 119 |
| 20 GB | 262,144, 128 | 262,144, 128 |
| 24 GB | 262,144, 128 | 262,144, 128 |

On the 8 GB card most experts are missing already at the smallest context, and the next ones are hotter than the first
missing ones, so the shipped order buys 3% fewer positions there than uniform picks would.

## Load time and the 65,536 case

With a context request of 65,536 (every expert resident, the plan reads no missing expert) the shipped order changes
nothing (p9f, four starts: index, shipped, index, shipped; wide prefill with fixed settings): the reply shas are 910096aad280b059
at 4K and 57eef9f83b66f0fa at 16K in all four, and the weights load took 1.2 to 1.4 s in each.

## CUDA: bits and speed with experts missing (RTX 5060 Ti 16 GB)

Plan (written before the run): Inkling 2 Mini IQ3_S on CUDA, request 262,144 so that experts are missing, index order
(`TONA_EXPERT_PROFILE=none`) against the shipped order. Expectation: identical replies in the deterministic runs,
decode faster with the shipped order because the picks that stay on the card are the more frequent ones. Rented
machine (EPYC 7B13, 122 threads, PCIe 4.0 x8, driver 580.196.07, CUDA 13.0); a held-VRAM program keeps 4 GiB of the card
so that 92 expert slots per layer fit with int4 KV and 84 with int8 KV. `tools/hw_report.py` and
`tools/quiet_check.py` of that machine (run after the arms, while a server was still resident, so the quiet check
warned "do not measure: 14.75 of 15.93 GiB VRAM held by others", which is our own hold plus that server): 396 GiB RAM,
179 GiB available, load average 13.5, no TONA_* variables set.

Bits (`TONA_DETERMINISTIC=1`, `TONA_THINK_RESERVE=0`, `TONA_INKLING_DET_STEPS=0`, no drafter, 48 tokens, one start per
arm; none = index order, shipped = shipped order):

| KV | Slots per layer | Prompt tokens | Reply sha (none and shipped) |
|---|---|---|---|
| int4 | 92 of 128 | 6,755 | 68c2e5e8118d5dc8 |
| int4 | 92 of 128 | 27,558 | 0a5e43b4cc326171 |
| int8 | 84 of 128 | 6,755 | 307110cdd826821b |

All three pairs are equal; the third arm was not needed. The 27,558-token prompt was run with int4 only (a prefill with
host experts takes 1,107 s).

Speed (int8 KV, 84 of 128 slots, drafter on, 8 prompts, 300 tokens, four starts in the order A B B A, A index order and
B shipped order, HOLD set on the machine so that no build ran):

| Arm | Decode tok/s mean |
|---|---|
| index order, start 1 | 25.19 |
| shipped order, start 2 | 33.07 |
| shipped order, start 3 | 33.12 |
| index order, start 4 | 25.38 |

Decode 25.28 to 33.10 tok/s (+31.0%, per prompt +21.4% to +35.4%), ms per pass -24.3%. The spread between the two starts
of one arm is under 1%. Tokens per pass are equal (1.75 in both). Replies are equal in 6 of 8 prompts; prompts 3 and 4
each differ in one start of the shipped arm while the other start equals the index order, so the difference is the
non-deterministic mode of the drafted decode and not the order (the deterministic bits above are equal with int4 and
int8).

Decode only: a prefill with host experts reads them through the mapped pointers of the grouped GEMM at about 25 to 40
tok/s against about 1,900 tok/s with every expert on the card, in both orders. Transfer rates on this machine
(`pcie_bench`, one run each): pinned `cudaMemcpy` 8.8 GB/s, 400 `cudaMemcpyAsync` of one 2.8 MB expert 8.4 GB/s, mapped
linear reads 10.0 GB/s from 4 blocks up (3.5 GB/s with one block).
