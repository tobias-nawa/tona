# What the HIP planners did not count, and what a full card costs Inkling, 2026-12-23

Question: why does a 16 GB AMD card lose 15 to 23 percent at a context of 131,072 and more, with the same experts resident
and the same bytes planned (#1636)?

## Plan

- Scope: Inkling 2 Mini IQ3_S with the DSpark drafter, packed 4-bit rows (10,240 B per position plus 4,096 B for the
  drafter), one sequence, `TONA_LOOKBACK=off`, one fixed 16K prompt (16,480 tokens), per start one prefill request and
  five repeats of 300 tokens (decode). Card: RX 9060 XT (`gfx1200`, 15.9 GiB). Contexts 65,536 to 262,144.
- Expectation before the runs: speed falls only when the card has no room left; the 2 MiB steps of the driver and the
  desktop's share explain the gap between the plan and the card.
- Tooling active: a per-second reader of the used VRAM and GTT (system memory held by the card), the clocks and the
  power of the card; the machine was not quiet (other programs held 0.8 to 1.1 GiB of VRAM, load average 10 to 13), so the
  values carry that noise. `tools/hw_report.py` and `tools/quiet_check.py` ran before each stage; the early stages (context
  curve, ballast) logged a quiet warning (CPU use of other programs, load average); the window of the 262,144 against
  180,000 runs (`p9k`, quiet check `ok` at 13:45:32) and of the eight-prompt runs had none.

## Speed against the context (planner of the time, memory read from `hipMemGetInfo`)

Median of five repeats, one start per context unless noted. Decode is the per-pass time of the 16K prompt with the
drafter (decode tokens per second times tokens per pass, labeled ms per pass); prefill is tokens per second of the first
request.

| Context | Used VRAM after load (MiB of 16,304) | GTT growth (MiB) | ms per pass (decode) | Decode tok/s | Prefill tok/s |
|---|---|---|---|---|---|
| 65,536 | 15,310 | 0 | 33.4 | 60.4 | 2,227 |
| 81,920 | 15,534 | 0 | 33.6 | 60.3 | 2,227 |
| 98,304 | 15,758 | 0 | 33.6 | 60.3 | 2,227 |
| 114,688 | 15,982 | 0 | 33.5 | 60.4 | 2,227 |
| 131,072 | 16,058 | 190 | 40.9 | 49.8 | 1,772 |
| 147,456 | 16,053 | 340 | 41.8 | 49.6 | 1,894 |

Three starts per context at the larger steps (mean): 168,960 prefill 1,714 tok/s (-23.0 % against 65,536), decode
50.5 tok/s (-15.7 %); 262,144 prefill 1,760 (-21.0 %), decode 50.7 (-15.4 %). At 131,072 and above the GPU clock falls
from about 3,400 to 2,650 MHz and the power from 142 to 93 W: the GPU waits for memory.

Every section of the verify pass grows at 262,144 against 65,536 (attention 4.22 to 5.82 ms, expert gate/up 6.20 to
7.65, QKV matvec 3.43 to 4.40, total 31.7 to 39.5 ms), including matvecs on weights that do not depend on the context.

## Ballast proof

A second process held device memory while the engine ran at 65,536 with the same plan and 128 expert slots, until the
card's used memory equaled the 131,072 case (16,056 MiB): 60.6 ms per pass (+81 %), decode 33.8 tok/s, prefill 1,212
tok/s, GTT +1,090 MiB, GPU clock 1,677 MHz, 56 W. The same allocation size without the ballast ran at 33.4 ms. The cause
is a full card with engine buffers in system memory, not the size of the KV allocation.

Prefill extras at 65,536 (one start each): FP8 core copy off: decode unchanged (34.1 ms), prefill -2.6 %; prompt chunk
1024 instead of 2048: decode unchanged (34.0 ms), prefill -2.6 %; both off: prefill -5.1 %.

## What `hipMemGetInfo` counts

| State | `hipMemGetInfo` free (MiB) | amdgpu used (MiB) |
|---|---|---|
| Fresh process, desktop holds 1,123 MiB | 16,236 of 16,304 | 1,123 |
| This process holds 4 GiB | 11,994 | 5,389 |
| This process holds 12 GiB | 3,994 | 13,389 |

`hipMemGetInfo` counts only the calling process (plus 68 MiB). The Inkling, Ministral 3 and Granite planners read it,
so the desktop's share never entered their plans. After the change, `vram_info_sysfs()` (`platform/vram_sysfs.cpp`)
takes the smaller of the amdgpu figure of the card (matched by PCI address) and the `hipMemGetInfo` figure.

## Where the 723 MiB between the requested bytes and the card went

At context 65,536, 1,077 `hipMalloc` calls requested 13,734 MiB (the engine's own sum, 14.40 GB, matches). The card's
used memory grew by 14,457 MiB during the load.

| Part | MiB |
|---|---|
| Rounding of the 360 buffers of 2 MiB and more to the 2 MiB step the driver allocates in (each buffer also carries 64 padding bytes, so exact multiples move to the next step) | about 517 (calculated from the logged sizes) |
| Code objects, queues and runtime pools (remainder, not itemized) | about 206 |
| Total | 723 |

The first arena (slices of blocks of 1/512 of the card for buffers under half a block) took used memory at 65,536 from
15,310 to 15,109 MiB (-201 MiB, the buffers of 16 MiB and more stay separate allocations) and moved the loss step to
between 131,072 (34.4 ms per pass, GTT flat) and 147,456. The desktop's 1,123 MiB, not in the plan, is a separate and
larger part of why the card ended full.

## Planner against the engine (drafter charged per planned position)

Request 262,144, one sequence, 16 GB card, engine startup log: int8 rows with drafter 179,721 positions (planner
179,386; before 165,157), F16 rows with drafter 101,106 (planner 100,905; before 92,901), without drafter 231,183 (int8)
and 130,040 (F16), unchanged.

## Acceptance runs (queued)

| Check | Result |
|---|---|
| Inkling at request 262,144: free VRAM by amdgpu after the load at least the reserve | -: not measured |
| Inkling at 262,144 and 65,536: ms per pass about 34, GTT flat | -: not measured |
| Ministral 3: free VRAM by amdgpu after the load | -: not measured |
| Granite: free VRAM by amdgpu after the load | -: not measured |
| Bits (2,965 values) with the arena | -: not measured |
| Speed with the arena, three starts | -: not measured |

## Calculated: what the plan gives with the desktop counted

Planner harness with the real `plan_vram`, desktop 1,123 MiB, reserve 1,024 MiB, all values calculated (no card run).
Chunk 1024 buffers 1,203 MB, chunk 256 buffers 433 MB, extra for chunk 2048 1,102 MB, FP8 core copy 312 MB.

| Card | Context planned, all experts resident | Context planned today (experts may go to host RAM) | Expert slots (average of 128) | Context with chunk buffers 1024 to 256 |
|---|---|---|---|---|
| 12 GB | -: no | 183,992 | 60 | 202,788 (66 slots) |
| 16 GB | 184,384 | 262,144 | 111 | 262,144 (122 slots); all resident 238,095 |
| 24 GB | 760,164 | 262,144 | 128 | 262,144 |

Giving the chunk 2048 buffers and the FP8 copy to the KV rows on demand (1,414 MB, 98,600 positions): a chat under
163,500 positions on 16 GB keeps both (prefill +5.1 % over the plain plan); on 12 GB under 85,400; on 24 GB always.
Chunk 256 prefill cost: -: not measured.

## Record: lending the chunk 2048 buffers and the FP8 copy to the KV rows on demand (not built)

Idea: start with both in place, release them when a chat grows past what fits beside them, and let the KV rows grow
into the room. Arithmetic (16 GB card, calculated): the two take 1,102 + 312 = 1,414 MB = 98,600 positions of 14,336 B.
The maximum context stays what the plan gives, because the room is only lent; short chats keep the prefill gain
(+2.6 % each, measured, +5.1 % together) while they are shorter than the maximum minus 98,600 positions: below 163,500
on 16 GB, below 85,400 on 12 GB, always on 24 GB (the buffers fit beside the cache there). It does not bring a 16 GB card
from 184,384 positions (all experts resident) to 262,144. It needs a chunk switch whose bit equality is not proven (the
cut-invariance check differs in the free-running mode), buffers that can be released (today they sit in the arena blocks
of the weights and the forward pass), and a cache that grows in pieces. Decision: not built for this release.

## Proposal, calculated: the default context as a formula over the card size

Measured loss per missing expert slot (older HIP measurement, `2026-12-03-inkling-offload-hip.md`, decode, drafter, 8,192
tokens): 106 of 128 slots resident -13.5 % (17 % of the experts missing: 0.79 per unit of the missing share), 63 of 128
-29 % (51 % missing: 0.57). The acceptance run at 262,144 against 180,000 (planned queue) replaces it.

Rule: the context is the largest that costs a short chat at most `tau` more decode time than the context at which every
expert still fits (or than the floor, when not even that fits), where `tau` is a stated share (2.9 % accepted) and
`kappa` the loss per unit of the missing share of the experts:

    c0 = (usable - dense - fixed - drafter fixed - experts) / row     (all experts resident; row = main + drafter bytes)
    context = min(wanted, max(floor, c0) + (tau / kappa) * experts / row)

The expert bytes beyond `max(floor, c0)` positions that go to host RAM are at most `tau / kappa` of all experts. The
formula is continuous in the card size and monotone. A context set by hand wins, and the setup states the expected loss.
Calculated for desktop 1,123 MiB, reserve 1,024 MiB, floor 65,536, wanted 262,144, tau 2.9 %, kappa 0.79 (0.57):

| Card | Context | Experts in VRAM | Decode loss against all experts resident (kappa 0.79) | Plan today: context, slots |
|---|---|---|---|---|
| 8 GB | 89,616 (97,643) | 24.5 % | -: forced by the card | -: not calculated |
| 12 GB | 89,616 (97,643) | 69.4 % | -: forced by the card, 2.9 % of it for context beyond the floor | 183,992, 60 of 128 |
| 15 GB | 133,785 (141,812) | 96.4 % | 2.9 % | -: not calculated |
| 16 GB | 208,464 (216,491) | 96.4 % | 2.9 % | 262,144, 111 of 128 |
| 20 GB | 262,144 | 100 % | 0 | 262,144 |
| 24 GB | 262,144 | 100 % | 0 | 262,144 |

## Idea after this release (not built)

Outer experts give up their slots as a chat grows, so that a short chat never pays for the large context. It needs a
cache that grows in pieces for Inkling (the Mega backend has one: `core/memory/kv_pool.h`, `mega_kv_dyn.cpp`) and the
release of expert slots between passes (`Backend::kv_reserve(positions)` is the call that asks for the room).

## Default context built (`plan_default_context`), calculated with the real planner

Desktop 1,123 MiB counted, reserve 1,024 MiB, int4 rows with the drafter, wanted 262,144, tau 2.9 %, kappa 0.79.
Context is `max(65,536, context with all experts resident) + tau / kappa * experts / row`; a value set by hand keeps the
old path. At 8 and 12 GB all experts do not fit even at the floor, so the term that sets 89.9K is the floor of 65,536 plus
2.9 % / 0.79 of the 9.52 GB of experts (24,385 positions); the experts then take the rest (28 and 84 slots).

| Card | Today: context, slots | Auto: context, slots | Decode loss of the context beyond the floor or the all-resident point (kappa 0.79) |
|---|---|---|---|
| 8 GB | 88,324, 28 | 89,921, 28 | 2.9 % (the card forces the rest) |
| 12 GB | 192,644, 62 | 89,921, 84 | today about 0.79 x 46 % missing = 36 %; auto 2.9 % over the floor |
| 15 GB | 262,144, 95 | 134,104, 122 | today about 21 %; auto 2.9 % |
| 16 GB | 262,144, 111 | 208,783, 122 | today about 11 %; auto 2.9 % |
| 20 GB | 262,144, 128 | 262,144, 128 | 0 |
| 24 GB | 262,144, 128 | 262,144, 128 | 0 |

The loss column is calculated with kappa from the older measurement, not measured at these cards.

## Against the last release (rc.8, F16 rows, drafter charged at the asked context, free memory from `hipMemGetInfo`)

Same planner harness with the rc.8 inputs (row 32,768 B, drafter 469 MB plus 4,096 B per asked position, card minus
68 MiB, reserve 1,024 MiB); the 16 GB value matches the measured 92,901 positions of rc.8 to 0.2 %. Calculated.

| Card | rc.8 context, slots | Auto now, int4 rows | Today before the rule |
|---|---|---|---|
| 8 GB | 65,536, 18 | 89,921, 28 | 88,324, 28 |
| 12 GB | 65,536, 72 | 89,921, 84 | 192,644, 62 |
| 15 GB | 84,905, 110 | 134,104, 122 | 262,144, 95 |
| 16 GB | 93,073, 122 | 208,783, 122 | 262,144, 111 |

No card is below its rc.8 value, and the slot count is above it on every card.

## Measured: 262,144 against 180,000 (3 rounds, one start each per round, same build, window with no other jobs)

16K prompt, 300 tokens, five repeats per start, drafter on, packed 4-bit rows. Plan at request 262,144: core 128 of 128
and outer experts partly in host RAM; at 180,000 every expert resident.

| Request | Context given | Expert slots per layer | Decode tok/s (3 rounds) | ms per pass | Prefill tok/s | GTT max (MiB) |
|---|---|---|---|---|---|---|
| 180,000 | 174,273 | 127 | 63.9, 63.9, 63.9 | 34.1 | 2,113 to 2,140 | 1,278 |
| 262,144 | 253,000 to 256,000 | 110 | 58.8, 59.0, 58.4 | 35.3 | 2,086 | 2,400 (host-resident experts are pinned system memory) |

Decode with 110 of 128 slots: -8.0 % tok/s (spread under 1 %), +3.4 % ms per pass (the coordinator's reading of the
server logs, repeats 2 to 6: 35.56 against 34.27 ms, +3.8 %; 58.5 against 63.9 tok/s); prefill -1.3 %. The earlier
expectation (6 to 10 % at 111 slots, 0.6 % per slot) was wrong on both counts: the 16K prompt loses 0.11 % per missing
slot. Accepted tokens per pass were 2.08 against 2.18 on this prompt; the replies of the two arms differ (the replies of the two arms also differ; the experts left in host
RAM are read by the GPU over PCIe).

## Is the lower tokens per pass real? Eight prompts, order A B B A

Eight different prompts (code and prose, 1,300 tokens each, first 5,000 bytes of repo files), 300 tokens, greedy, arms at
180,000 (128 of 128 slots) and 262,144 (outer layers 94 of 128, 1.20 GB of 9.52 GB of expert bytes in host RAM), two starts per
arm.

| Prompt | Tokens per pass 180,000 / 262,144 | Decode tok/s 180,000 / 262,144 | Change |
|---|---|---|---|
| 1 | 2.17 / 2.25 | 69.0 / 67.0 | -2.9 % |
| 2 | 3.09 / 3.07 | 91.1 / 83.9 | -7.9 % |
| 3 | 3.22 / 3.23 | 92.4 / 86.3 | -6.6 % |
| 4 | 2.17 / 2.23 | 70.3 / 68.2 | -3.0 % |
| 5 | 2.41 / 2.34 | 75.5 / 69.2 | -8.3 % |
| 6 | 2.90 / 2.90 | 86.6 / 81.3 | -6.1 % |
| 7 | 2.16 / 2.14 | 69.3 / 65.6 | -5.3 % |
| 8 | 2.30 / 2.21 | 73.9 / 67.0 | -9.3 % |

Mean tokens per pass 2.55 against 2.55: the drop to 2.08 on the 16K prompt was the prompt, not the experts in host RAM. The
loss is in time per pass: median 31.74 against 33.66 ms (+6.0 %), mean decode -6.2 % for 12.6 % of the expert bytes
missing, so kappa = 0.49 per unit of the missing share of expert bytes (short chat; the 16K prompt gives 0.30 because
attention takes a larger part of the pass). `kLossPerMissingShare` is 0.49.

Rule calculated with kappa 0.49 (desktop counted, int4 rows with drafter, floor 65,536, tau 2.9 %):

| Card | Context | Expert slots | rc.8 context, slots |
|---|---|---|---|
| 8 GB | 104,851 | 25 | 65,536, 18 |
| 12 GB | 104,851 | 81 | 65,536, 72 |
| 15 GB | 149,034 | 119 | 84,905, 110 |
| 16 GB | 223,713 | 119 | 93,073, 122 |
| 20 GB | 262,144 | 128 | -: not measured |
| 24 GB | 262,144 | 128 | -: not measured |

One repeat of the 262,144 start of round 1 took 44.6 ms per pass (13:46:11): the per-second reader shows the GPU clock at 1,521 to 1,539 MHz and 49 to 50 W for three seconds (13:46:06 to 13:46:08; usual 3,400 MHz and 135 W) with the GPU busy, used VRAM and GTT unchanged: a clock drop, cause not found.

Ministral 3 at request 262,144 on the 16 GB card (int8 rows, no experts): 75,284 positions given, 880 MiB free after the
load against a reserve of 1,024 MiB (the cache is not sized after the load yet on this model). Granite: -: not measured
(no model file on this machine).

Startup at request 65,536 on the 16 GB card: 65,536 positions given in full, 128 slots, 1,186 MiB free after the load
(the plan reads the card after the runtime's first launch, 169 MiB). Startup at request 262,144: 253,434 to 256,417
positions given (plan 262,144; the fit lowers by 5,727 positions, 78 MiB), 988 to 997 MiB free after the load.

## Bits on aca11bea, Ministral after the runtime probe

Bits (`tona-check`, deterministic, packed 4-bit rows, first 2,965 nll values, 8K prompt tokens): equal between the earlier
build and aca11bea (sha d3fe9b898009e661). The server replies at 4K and 16K of the same prompts differ from the replies of
the morning (sha 956c990267f8feea against 910096aad280b059 at 4K), on the old and on the new binary alike, with every
expert resident, with and without the prefill FP8 copy and the 2048 chunk; the new build equals the older build now. The
change since the morning is outside the engine code (not found).

Ministral 3 (int8 rows, request 262,144, 16 GB card): the runtime probe runs before the planner reads the card; with
1,696 MiB held by other programs at the start the engine gave 65,127 positions and 1,049 MiB stayed free after the load
(reserve 1,024 MiB). Before the probe it gave 75,284 positions with 973 MiB held by others and 880 MiB free after the load
(144 MiB short of the reserve). rc.8 stored the cache as F16 (163,840 B per position, int8 rows came after rc.8), planned on
`hipMemGetInfo` and did not count the others' memory or the runtime: with today's 1,696 MiB held it would have planned
about 48,100 positions (calculated from the same free memory) and left the card over-full; 65,127 is more context than
rc.8 gave on this card. K8V4 (71,680 B per position) is not the default on HIP yet.
Granite: -: not measured (not in the model catalog).

## Where the time of a missing slot goes (section times, short prompt, `TONA_INKLING_PROF=1`)

The experts in host RAM are not computed on the CPU: the GPU kernels read them from mapped host memory over PCIe. Two
starts per arm with the same short prompt; the card had less free memory than in the earlier runs, so the "all resident"
arm held 105 and the auto arm 112 outer slots per layer (7 slots apart). Per call in a verify pass, ms: expert gate/up 7.26
and 8.15 (112 slots) against 8.25 and 7.93 (105); expert down 5.47 and 6.02 against 6.27 and 6.07; every other section
(attention 2.55 to 2.59, QKV 3.57 to 3.73, expert group 0.39 to 0.40, router 0.71 to 0.75) equal within 3 %. The added time
sits in the two expert matvec sections, where the kernel waits for the PCIe reads. Overlap with the attention of a long
prompt was not measured (no 16K arm with sections). Idea, not built: the resident experts are the first `n` by index; choosing
them by how often the router picks them (a profile of the model or counters of the first requests) lowers the picks that
go over PCIe.
