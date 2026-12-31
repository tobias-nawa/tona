# Pinned RAM budget: one rule for every model and both cards, 2026-12-24

Rule (`core/memory/host_leave.h`, `host_pin_budget`): the pinned experts and the cold KV cells take at most
`min(free RAM - max(R, 4.5 GB), TONA_RAM_GB - own)`. R (the reserve of the priority) stays free for other programs, and
Tona's total stays under the cap, because `own` is what Tona holds besides the pinned experts: 0.5 GB slack, 1 GB stash,
and the page cache floor beside the pins (3 GB for all experts pinned, 1.5 GB for a partial pin;
[2026-10-27-ram-limit.md](2026-10-27-ram-limit.md), [2026-11-15-expert-tiers.md](2026-11-15-expert-tiers.md)). The cap is
the smaller of the setting and the `memory.max` of the process's cgroup. With a cap the free side counts the machine
(MemAvailable), because the cgroup room of the service already is the cap.

## Plan

Question: how much RAM does each class pin before and after the rule, and does Tona stay under the cap after a
20K-token prompt? Decision: whether the rule ships in rc9 (a class that pins less than before, or a resident memory above
the cap, blocks it).

Scope: the computed table below (planner formulas, no run) and one start on the NVIDIA machine with `TONA_RAM_GB=19`
(Ornith or Qwen 4), a 20K-token prompt, and the resident memory read from `/proc/<pid>/status` (anonymous plus shared).
One start is enough for the second question: the table is deterministic, and the start checks one thing, the
resident memory against the cap.

Expectation: planned pinned 16.0 GB in pieces (cap 19 - 3.0) or 14.5 GB all or none (cap 19 - 4.5); resident memory
after the prompt below 19 GB. Tolerance: planned value within 0.1 GB; resident memory below the cap with 0.5 GB room or
more. Active tooling: `TONA_VRAM_LOG=1`, the line "cuda host tier: pinned X of Y GB of the experts in RAM".

## Computed table (pinned GB for the experts)

Assumptions: the installer's share as the cap (system 4 GB, programs' share 45 / 33 / 13 % of the rest for work /
balanced / tona, at least 8 GB for Tona), free RAM = machine RAM - 5 GB, a model larger than the budget. Before: all
models `min(free, cap) - max(4.5, R)`. After: all or none (all experts pinned) and in pieces (Ornith, Qwen 4, Bolt,
Kolibri).

| Priority | RAM | Cap | R | Before | After, all or none | After, in pieces |
|---|---|---|---|---|---|---|
| work | 16 GB | 8 | 3.2 | 3.5 | 3.5 | 5.0 |
| work | 32 GB | 15 | 6.4 | 8.6 | 10.5 | 12.0 |
| work | 64 GB | 33 | 10.0 | 23.0 | 28.5 | 30.0 |
| balanced | 16 GB | 8 | 3.2 | 3.5 | 3.5 | 5.0 |
| balanced | 32 GB | 19 | 6.4 | 12.6 | 14.5 | 16.0 |
| balanced | 64 GB | 40 | 8.0 | 32.0 | 35.5 | 37.0 |
| tona | 16 GB | 10 | 3.2 | 5.5 | 5.5 | 6.5 |
| tona | 32 GB | 24 | 6.0 | 18.0 | 19.5 | 21.0 |
| tona | 64 GB | 52 | 6.0 | 46.0 | 47.5 | 49.0 |

No class pins less than before. Inkling's host room uses the cap side `cap - 4.5 GB` (before `cap - R`): the same or more
where R is above 4.5 GB, 1.3 GB less on a 16 GB machine, where Inkling is not offered.

## Proof start on the card

Build d751bed6, Ornith Q4_K_M read from the disk, `TONA_RAM_GB=19 TONA_VRAM_LOG=1`, the expert profile of the
installation (`TONA_EXPERT_PROFILE=toolchain/profiles/ornith-1.5-35b-a3b.bin`), context 24,576, one prompt of 18,906
tokens. Machine (`tools/hw_report.py`): EPYC 7B13 with 122 threads, 396 GiB RAM, RTX 5060 Ti with 15.9 GiB, driver
580.196.07, Linux. `tools/quiet_check.py`: ok at the start on the card (a build had used 5.8% of the threads three
minutes before); no speed is claimed here.

| Item | Expected | Measured |
|---|---|---|
| Planned pinned GB | 16.0 (pieces) | 15.9 of 19.5 GB |
| Resident memory after the prompt, peak of RssAnon and RssShmem | below 19 GB | 16.3 GB (15.19 GiB) |

The pinned experts appear in `/proc/<pid>/status` as RssShmem (14.93 GiB after the prompt), not in VmLck or VmPin.
RssFile was 3.91 GiB, the page cache of the model file, which the kernel takes back when memory is short; with it the
process shows 19.1 GiB.

Two earlier starts say nothing about the rule: without an expert profile a part is never pinned (all or none, 0.0 GB
here), and with the model file on a memory disk its pages count as RssShmem.

## Decision

The rule ships: no class pins less than before, and the memory Tona holds stays 2.7 GB under the cap.
