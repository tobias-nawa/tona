# Several conversations for Inkling and Ministral: a pool of virtual KV per slot (design B) not taken (#1638)

Date: 2026-12-24

Decision: not built. Two conversations share one KV buffer in two regions (`core/memory/kv_regions.h`); a switch moves no
KV rows. Design B (each slot reserves virtual address space for the full context, 2 MiB chunks commit as it grows, one
budget caps the sum) adds nothing the regions do not have, and costs memory and a CUDA arena that does not exist. This is
a design drop by arithmetic and one measurement, not a drop of a measured gain.

## What was measured

Ministral 3 14B Q4_K_M on an RX 9060 XT 16 GB, single-slot park and resume as the engine does it today (K8V4 cache, two
chats of about 18K tokens, 63 park/resume pairs):

| Step | Median | Range | Data | Rate |
|---|---:|---:|---:|---:|
| Park (device to host) | 213 ms | 184 to 360 ms | 1.30 GB (about 72 KB per position) | 6.1 GB/s |
| Resume (host to device) | 129 ms | 97 to 336 ms | 1.30 GB | 10 GB/s |
| One switch (park and resume) | about 350 ms | | | |

A switch is 17% of a 2 s turn, 7% of a 5 s turn and 3.5% of a 10 s turn. With two regions the KV stays where it is and
the switch for Ministral costs nothing but the calls.

## What design B would still add after regions

Arithmetic, K8V4 row of 72 KB per position, usable memory as the installer plans it (card less reserve and desktop).

| Card | Ministral context with one chat | B: committed minimum for a second slot | Regions: alignment loss |
|---|---:|---:|---:|
| 8 GB | does not load | n/a | n/a |
| 12 GB | about 15K positions | 160 MB (1,024 positions, 7% of the context) | at most 63 rows (4.5 MB) |
| 16 GB | about 41K | 160 MB (2.5%) | at most 63 rows |
| 24 GB | about 93K | 160 MB (1.1%) | at most 63 rows |

- Capacity: both designs cap the sum of the two chats at the same budget. When one chat needs the rows the other holds,
  both free them the same way (the server parks the victim). B adds no capacity.
- Copies: B needs none. The regions move a lone owner down with a device-to-device copy: a 20K-position chat is 1.4 GB,
  read and write 2.8 GB at about 320 GB/s of the card, about 9 ms, once per change of owner.
- Graphs: B keeps pointers fixed. The regions instantiate one decode graph per region start (once, at the first pass).
- Cost of B: a chunk of 2 MiB per plane array and slot; Ministral has 80 plane arrays, so 160 MB per slot, taken from a
  context that is 15K positions on 12 GB. CUDA has no `cuMem*` arena in the tree; HIP has `KvVmmArena`, but the layout
  `[layer][pos]` needs one mapping per layer array.
- Inkling: the global KV and the DSpark KV take the same regions. The state of the local rings (0.34 to 0.5 GB) is the
  part B does not remove either; it moves through the host at about 11 GB/s out and 6.7 GB/s in (measured, `research/measurements/2026-11-01-stash-hang.md`), so about 80 to 120 ms per switch.

## Plan of the drop, step by step

1. Cause: the memory a second chat needs is the rows it holds, not their placement; B changes the placement only.
2. Cost attacked: B's committed minimum cannot go below one chunk per plane array.
3. Fresh search: not run for this record. The known alternative is PagedAttention block tables (vLLM), which need an
   attention kernel that follows a table per position, a change in every attention kernel of both backends.
4. Drop record: not taken because the regions give B's capacity at less memory; cause: placement is not the limit;
   tried: the regions on the mini model, bit-identical in four scenarios on both KV formats.
