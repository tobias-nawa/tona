# Metal backend (Apple silicon)

Supported backend (`engine/backends/metal/`, `-DTONA_BACKEND_METAL=ON`) for Apple silicon on macOS 15+ (continuous
fit from 16 GB+ unified memory). Runs all seven supported models: Coder, Ornith 1.5, Qwen4 35B-A3B (+ MTP), Nemotron 3.5 Bolt (including
LiLiCorr drafter and zero-blit shared buffers), Inkling 2 Mini (+ DSpark), Ministral 3 14B Instruct, and Bienenelfe 1.1.
Linked statically into macOS programs and selected through the registry ([backends/README.md](README.md#selection)).
Marks: [V] read, [S] search result only, [M] measured by us. Build, checks and safety rules:
`engine/backends/metal/AGENTS.md`.

Classes: [mac-chips.md](../hardware/mac-chips.md), [mac-16-24gb.md](../hardware/mac-16-24gb.md),
[mac-32gb.md](../hardware/mac-32gb.md), [mac-64gb-and-larger.md](../hardware/mac-64gb-and-larger.md).

## Where the work is

| Item | File |
|---|---|
| Architecture proposal, decisions D1 to D8, order M0 to M4 | `research/40-mac-backend-proposal.md` |
| M0 reconciliation: resident pass 25 to 32 ms, decode estimates revised | `research/41-mac-reconciliation.md` |
| Papers on MoE with unified memory and SSD | `research/38-moe-on-mac.md` |
| Engines on Mac, watchdog and forward progress (section 4) | `research/39-mac-engines-2026-11.md` |
| Measurements | `research/measurements/2026-11-11-mac-{bandwidth,dispatch,event,timeout,overlap,ssd,expertk,densek}.md` |

## What the Mac work already settled

| Finding | Value | Mark |
|---|---|---|
| GPU read bandwidth, M1 Max | 334 GB/s, 82% of the peak 409.6 | [M] |
| Dependent dispatch | 1.7 to 2.0 us; command buffer round trip 170 us, pipelined 23 us | [M] |
| CPU signal to a waiting GPU (`MTLSharedEvent`) | 55 us median, p99 about 230 us | [M] |
| Event wait limit | 4.5 s completes, 5 s aborts (`kIOGPUCommandBufferCallbackErrorTimeout`); one timeout leaves the queue usable | [M] |
| GPU clock after idle | 3.3 times slower for about 16 ms after an idle of 30 ms or more; no loss below 10 ms | [M] |
| GPU slowdown while the SSD reads | 11 to 15% of the read window | [M] |
| Expert kernels, untuned, 48 layers x 10 experts | 10.2 ms (29% of the bound) | [M] |
| Megakernel | not used: Metal gives no forward-progress guarantee between threadgroups; one paper measured a fused MoE block 1.8 times slower than separate dispatches on an M4 Pro (arXiv 2610.31479) | [S] |

Design of the proposal (check the state of each decision before relying on it): own MSL kernels, one command buffer per
pass, no spinning kernels, per-layer `MTLSharedEvent` wait with a 100 ms cap and a 1 s split of command buffers; static
linking instead of `libtona_metal.dylib` through `dlopen` (D6).

## What a contributor does here

- Mac owners with another chip or memory size: run the "first steps" of your class file and compare to the M1 Max numbers.
- Do not start a second Mac backend; contribute to the existing one through its issue.
- Selection: `engine/core/registry.h` (`--backend NAME|auto`, `TONA_BACKEND`); the planned `dlopen` interface is in
  [backends/README.md](README.md#selection).

## Arena and memory switches

When a model exceeds `MTLDevice.recommendedMaxWorkingSetSize` (26.8 GB on M1 Max 32 GB), Metal uses the expert arena
(`arena.h`): top experts by `TONA_EXPERT_PROFILE` (`--profile`) stay resident within the budget (`TONA_RAM_GB` caps
it; `TONA_METAL_ARENA_GB=n` sets the budget, `0` disables) in blocks of up to 32 MB, while misses stream from SSD at
layer stops.

- **Governor and fill steps (`TONA_METAL_ARENA_GOVERN`, on by default; `=0` or `TONA_DETERMINISTIC=1` disables):** Frees
  blocks under memory pressure (`engine/core/memory/ram_governor.h`) only between passes (`Arena::PassScope`) using
  reserve-derived thresholds (`RamGovernorConfig::from_reserve`). Startup fill uses growth steps (`backend::fill_step`)
  after dropping expert file page cache (`msync(MS_INVALIDATE)`) so inactive pages of other apps are not compressed
  (`research/measurements/2026-11-16-mac-arena-fill-steps.md`). `TONA_METAL_ARENA_PURGEABLE` (volatile purgeable pin
  blocks on compression, sampled every 50 ms) follows the governor by default (`=0` disables).
- **Opt-in experiments (`research/53-mac-purgeable-arena.md`, `research/54-mac-constants.md`):**
  `TONA_METAL_ARENA_BLOCK_MB=n` (default 32), `TONA_METAL_ARENA_CHURN=n` (frees and re-reads a quarter of the arena
  every `n` passes for bit-identity testing), `TONA_METAL_ARENA_CEILING=1` (test up to working set),
  `TONA_METAL_ARENA_LOG=n` (log counters every `n` stops). Removed after failing runs: `TONA_METAL_ARENA_HOLD_Q` and
  `TONA_METAL_ARENA_REACT` (last in commit `b9640fe`).
- **Keepalive and profiling:** `TONA_METAL_KEEPALIVE_MS` and `TONA_METAL_KEEPALIVE_S` (`keepalive.h`) keep the GPU
  clocked between passes. `TONA_EXPERT_PROFILE_OUT` records routed expert counts at exit or on `SIGINT`/`SIGTERM`
  (own counts beat mapped Coder router profiles on held-out prompts: 85.2% vs 75.6% in the top 104 of 164,
  `research/measurements/2026-11-16-mac-dmt-profile.md`).
- **Attention and KV switches:** `TONA_METAL_ATTN_LAZY=1` (default on, `BK=4` blocked softmax with `fast::exp2`),
  `TONA_METAL_KV_FP16` (IEEE FP16 `half4` KV cache, default on for every model; `=0` keeps f32 in `qwen35moe`,
  `nemotron_h` and `qwen4exp`; verify bit-identity with `tests/test_metal_fp16_audit.mm`). Ornith and Bolt keep int8 planes on that path
  (`kv_q8.h`, one f32 scale per 32 values, 78% more context in the same memory, 1.8% slower decode at 4K and 8.7% at
  64K, the threadgroup dequantizes a tile of cells once for all its Q heads (`attend_group_q8.metal`); `research/measurements/2026-12-24-mac-ornith-kv8.md`); `TONA_KV_FORMAT=f16` brings F16 back. Ministral's int8 rows and Inkling's int8 and int4 visits share that tile
  (`kernels/kv_tile.metal`): decode +3.7% and +2.7% at 4K, +23% and +15% at 64K
  (`research/measurements/2026-12-24-mac-kv-tile.md`). Qwen4 (`qwen4exp`) also
  keeps only the last `idx_block + BMAX` raw indexer keys per QSA layer in a ring (as HIP does); the MTP head's layer
  keeps all of them. A prompt-cache file written with the other KV format is not read: the KV row size is part of its
  fingerprint.
- **Page reader (`models/mineru/`, `TONA_READER_GPU=0` turns it off):** the MinerU tower and text model run on the
  GPU on a device of their own, in memory taken only from what is free when the reader loads (`reader.mm`: the
  working set minus what all programs hold and the desktop's reserve), else the CPU reads. The tower takes F32 rows
  through the prefill GEMMs and the attention of each image on the 8x8 matrix units (`kernels/mineru_tower.metal`),
  one command buffer per layer; resident or streamed as the plan decides; `TONA_READER_TOWER_GPU=0` keeps it on the
  CPU. Text prompt passes take the GEMMs, decode passes the chat models' mat-vecs. Check: `tona-reader-metal`
  compares one page with the CPU path (`research/measurements/2026-12-24-mac-reader-tower.md`).
- **Conversations (`TONA_SEQS`):** Ornith and Bolt make a further conversation's storage on its first use and give
  it back when the server parks it (`core/memory/slot_life.h`); its K and V grow in steps from 16,384 positions
  (`slot_kv.h`) and every step is checked against the working set before it is made, because an allocation over
  it does not fail but slows every pass. The setup and the auto context plan one conversation at the full context and
  every further one at its first step, chosen by the shared rule (`core/memory/second_chat.h`: 16,384 cells,
  else 8,192, else none and the chats take turns, while a lone chat keeps 90% of its context; Ornith on 32 GB: 8,192). A stash carries the MTP head's rows, its computed entries and the target's
  saved h in `HostSnap::dring` (`mtp_stash.h`, Ornith and the Coder), so a conversation switched back to drafts on
  without computing the head again; Bolt's DFlash ring and Inkling's DSpark state were in the stash already. Tests:
  `tests/test_slots_metal.cpp`, `tests/test_mtp_stash_metal.cpp`.
