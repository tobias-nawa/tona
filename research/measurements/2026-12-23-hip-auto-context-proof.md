# HIP automatic context: predicted loss against measured decode time (2026-12-23)

Question: does the automatic context of Inkling 2 Mini on a 16 GB Radeon cost at most 2.9 % of decode speed against a
start with (nearly) all experts resident? Limit: 2.9 % plus the spread between starts. The plan is the exact rule of
`engine/models/inkling/vram_plan.h` (price per layer and visit, `host_read_price.h`), with the card's own rates measured at
the start.

## Plan

- Proof: the predicted loss is 2.90 % against all resident by design (the rule bisects to its limit), so no run size
  separates the prediction from the limit. The formula is proved instead: predicted difference to the reference arm
  against measured ms per pass, with the spread of repeated starts.
- Not bigger: arms A B C D (reference, auto, auto, reference), 8 prompts of 1,600 to 1,800 tokens, 300 tokens each,
  greedy, drafter on, one sequence. Fewer prompts would leave the spread of 1.2 % unresolved.
- Stop: after the fourth start; no earlier stop rule in this driver.

## Conditions

Output of `tools/hw_report.py` before the run: Ryzen 9 9950X, Radeon RX 9060 XT (gfx1200, 15.9 GiB, 1.1 GiB held by
others before the run, 13 % busy), 60.5 GiB RAM with 41.4 GiB available, Fedora 44, kernel 7.3.4, hip 7.16, load average
19.6 / 17.3 / 21.8, 19.6 % of all CPU threads used by others, 7.7 GiB swap in use. Commit 471b6beb, clean tree.
`tools/quiet_check.py` before: warning (19.8 % CPU by others, load average 18.5, 1.1 GiB VRAM held by others, swapping 2
pages per second); after: warning (14.2 % CPU by others, 1.1 GiB VRAM held by others). The machine was not quiet.

## Starts

| Arm | Request | Experts per outer layer in VRAM | In host RAM | Positions given (planned) | Predicted loss against all resident |
|---|---|---|---|---|---|
| A reference | 180,000 | 124 of 128 | 0.18 GB | 173,736 (180,000) | 0.24 % |
| B auto | 262,144 | 92 of 128 | 1.25 GB | 248,374 (254,754) | 2.90 % |
| C auto | 262,144 | 92 of 128 | 1.24 GB | 248,227 (254,531) | 2.90 % |
| D reference | 180,000 | 124 of 128 | 0.18 GB | 173,735 (180,000) | 0.24 % |

Rates measured at the start (best of 4, 128 MiB): card memory 289.7 to 291.3 GB/s (copy inside the card, bytes read plus
written), pinned host to card 54.1 to 54.4 GB/s. The reference arm is not fully resident because 1.1 GiB are held by
others; the predicted difference is therefore (1 - 0.0024) / (1 - 0.0290) - 1 = +2.7 %.

## Result (ms per pass, from the server log: seconds per request divided by passes)

| Prompts | Reference (A, D) | Auto (B, C) | Auto against reference | Spread A against D | Spread B against C |
|---|---|---|---|---|---|
| 2 to 8 | 32.66 | 33.26 | +1.84 % (per-prompt mean +1.81 %, sd 1.17, standard error 0.44) | 1.2 % | -0.5 % |
| 1 to 8 | 32.65 | 34.31 | +5.1 % | 1.6 % | 6.4 % |

Tokens per pass: 2.60 (A), 2.56 (B), 2.57 (C), 2.58 (D). Tokens per second: 79.2 (reference), 75.5 (auto).

The first request of start B took 50.8 ms per pass against 32.5 in C and 31.8 to 33.3 in the reference arms: one slow
first request in one start. It is not in the other three starts. If it recurs in another start it becomes a finding.

## Reading

Measured +1.8 % (0.4 standard error, spread 1.2 %) against predicted +2.7 %: inside the limit of 2.9 % plus the spread,
and the formula is not below the measurement. The same formula gave 6.05 % predicted against 6.2 % measured for 12.6 %
of the expert bytes missing in index order (research/measurements/2026-12-23-hip-vram-accounting.md).

Plan against given: planned 13,900 MiB for weights, buffers and caches, the engine holds 13,788 MiB (reference 13,789),
so the fit lowered the context by 6,380 positions (87 MiB) in arm B.
