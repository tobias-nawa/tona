# Planned against given memory, CUDA Inkling 2 Mini (#1636, #1642)

Question: does the plan of the engine (and the setup, which plans with the same functions) match what the card gives after
loading, idle and with memory held by another program, and does the context of the setup match the engine's?

## Plan (written before the runs)

- Starts on one 16 GB NVIDIA card (RTX 5060 Ti, 15.9 GiB) of a rented machine, `TONA_CUDA_ALLOC_CHECK=1`, int8 KV rows,
  no prompt unless stated. Planned = the positions the engine's plan printed ("the plan saw N MiB free and P positions"),
  given = the positions after loading ("KV cache G positions").
- Expectation: given at least 98% of planned in both states (idle, held); the setup's number at most the engine's and at
  least 97% of it.
- Stop: after the load line of each start, or at the first error. The 4K-token prompt of the 8 GiB held starts is one
  request per start (4,130 prompt tokens, 24 answer tokens).

## Result

Planned against given (the stage logs are in the commit messages of 77d4263a, 5f7fb682 and 3e3b1678):

| State | Binary | Pass | Planned | Given | Given / planned |
|---|---|---|---|---|---|
| idle, drafter on | farm working copy (before 5f7fb682) | 1,024 | 139,851 | 138,625 | 99.1% |
| idle, drafter on | 9a18fa30 | 1,024 | 139,851 | 138,625 | 99.1% |
| 4 GiB held, drafter on, ring 3 parts | farm working copy (before 5f7fb682) | 512 | 93,677 | 90,677 | 96.8% |
| 8 GiB held, no drafter, ring off | 9a18fa30 | 1,024 | 65,536 | 65,536 | 100% |
| 8 GiB held, no drafter, ring on, 8 parts | 9a18fa30 | 1,024 | 65,536 | 63,436 | 96.8% |

The first binary was not built from a commit: it was the farm working copy synced file by file at the plan terms of
77d4263a, before the ring rounding term (5f7fb682) and without `TONA_IK_GRAPH_PROBE`; no tree hash was kept. The second
is the tree of 9a18fa30 (every file of `engine/`, `installer/` and the CMake files compared with git). The held start of
the first binary (96.8%) is before the term for the local rings (80 MiB rounding at pass 512); that term is in the
second binary but no 4 GiB held start has been repeated on it.

What the missing 3.2% of the ring-on start at 8 GiB held is: the graphs took 244 MiB (216 MiB with the ring off, plan
200), because the wide graphs carry two nodes per ring unit (480 units, 4 wide graphs, 28 MiB). That term is in the plan
since 29980023; it is not measured yet, the next start with the ring on checks that given equals planned. The idle
start's 1.2K positions are 27 MiB: the stage log shows state +17, weights and buffers +36 (of which 24 are the rounding
of 2 MiB buffers), graphs +8 and snapshots +3 over the plan, less what the plan kept spare.

### Ring parts at 8 GiB held, 4,130-token prompt

| Ring | Parts | Ring bytes | Positions given | Prefill of the prompt |
|---|---|---|---|---|
| off | - | 0 | 65,536 | 24.5 s |
| on | 8 (formula) | 2 x 34.8 MiB | 63,436 | 5.1 s |

Reported from an earlier start by another session on 8 GiB held, drafter off: ring off 61,616 positions and 23.5 s, ring
on with 2 parts (2 x 139.2 MiB) 44,094 positions and 5.5 s. The choice of parts by formula (one more part is taken while
its relative gain in cache exceeds its relative cost in pass time) takes the ring from 278 to 70 MiB and the cost in
context from 28% to 3.2% (1.7% once the graph term is in), with the same prefill time. Other sessions' numbers at 4 GiB
held, also beside other load: int8 113,100 positions without and 103,315 with the ring (2 parts), 106,387 with 3 parts,
int4 203,568 without and 185,955 with.

All times above were taken beside other load: the machine ran builds of other sessions, and the quiet check before the
starts says "warning" (load average 23.7 over one minute, other programs 14.1% of the threads). The times show the size
of the effect (a factor of about 5), not a reference value; the quiet block replaces them.

### Setup against engine

Both plan through the same functions (`plan_ik_vram`, the shared fixed-buffer terms); the setup takes the memory free
and the drafter from its settings, the engine from the card.

| Card | Engine planned | Setup before | Setup now |
|---|---|---|---|
| 15,711 MiB free, drafter, pass 1,024 | 139,851 | 170,916 | 139,840 |
| 7,386 MiB free, no drafter, pass 1,024 | 65,536 | not run | 65,536 |

The setup before 2c948dfa counted only the main model's cache row, the engine charges the drafter's row per position as
well (22% more context shown with the drafter on). `test_kv_shown` holds both rows (at most the engine's number, at
least 97% of it). The cards between 6 and 12 GB free have no engine start yet; the setup's table there is not checked.

### Graph update between widths (TONA_IK_GRAPH_PROBE, dropped)

One executable graph was offered the capture of every other width, to see whether the 188 to 244 MiB of graph memory
could be shared. `cudaGraphExecUpdate` accepts the same graph (1,323 nodes, 1 to 2 ms) and refuses every other: width 1
with logits (1,328 nodes), widths 2 to 8 with logits (1,328 nodes each) and the wide graphs (1,723 to 2,731 nodes) all
answer "update not performed, topology changed" (result 2) after 11 to 190 us. Widths do not share a topology, so graphs
cannot be shared by update. Dropped (no saving possible); `TONA_IK_PROF` still prints the node count.

## Test conditions

Taken on the farm before the 8 GiB held starts (22:54) and after them (23:22); the second is the quiet block of another
session starting:

```
- CPU: AMD EPYC 7B13 64-Core Processor, 122 cores / 122 threads
- GPU: NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM
- RAM: 396.4 GiB; OS: Ubuntu 22.04.5 LTS, kernel 6.8.0-59-generic (x86_64)
- Driver and toolkit: cuda 13.0, NVIDIA driver 580.196.07
- TONA_* variables: none set in the shell (the starts set the ones named above)
- before: load average 23.72, 41.56, 34.17; quiet check: warning, other programs use 14.1% of all CPU threads
- after: load average 2.33, 12.42, 25.87; quiet check: do not measure, the GPU is 100% busy (the next session's block)
```

## Decision

- The plan counts the ring's graph nodes (`kRingGraphBytesPerUnit`); a start with the ring on at 8 GiB held confirms that
  given equals planned.
- The ring's parts follow from the exchange of cache against pass time; the 2-part ring that cost 28% context at 8 GiB
  held is gone.
- No graph sharing between widths.
