# Mac: where a model gets slow below the GPU working set, 2026-12-24

Question: at its planned 32 GB context (180,224) Ornith decoded 6 tok/s instead of about 55. Where does the speed
break, is it the RAM or the GPU's working set, and which margin keeps every Mac model below the line without giving
away more context than needed?

## Plan (written before the runs)

- Scope: one start per context, 160 answer tokens on a fixed prompt (prefill and decode from the server log), the
  device's allocated bytes (`currentAllocatedSize`, logged by the backend after the load and after a full chunk), the
  system's free, inactive and purgeable, wired and compressed memory and swap before and after, and the GPU memory of
  all programs (IOAccelerator `PerformanceStatistics`: "In use system memory", "Alloc system memory"; totals only).
  Ornith at 65,536, 122,880, 151,552, 165,888 and 180,224; Ministral 3 at 65,536, 175,435 and 183,801; Ornith at
  180,224 once with `TONA_METAL_PIN_OWN=1` and once with `TONA_METAL_PIN=rset`. About 3 min per start.
- Expectation: if the RAM were the limit, the free memory before the load would fall short of the allocation; if the
  working set (26.80 GB here) is the limit, decode breaks where our allocation plus the other programs' GPU memory
  reaches it, with free RAM to spare.
- Tooling: no profiler; the opt-in pin switches only in their two starts; no other TONA_* variable.

## Results

### 1. The line

The working set is `recommendedMaxWorkingSetSize` = 26,800,603,136 B; other programs held 0.49 GB "In use system
memory" with an idle desktop (0.37 to 0.57 GB over the day's readings; "Alloc system memory" 1.92 GB).

| Model, context | Ours (GB) | Ours + others 0.49 GB | Decode tok/s | Prefill tok/s |
|---|---:|---:|---:|---:|
| Ornith 65,536 | 24.15 | 24.64 | 54.8 | 544.7 |
| Ornith 122,880 | 25.45 | 25.94 | 52.9 | 532.3 |
| Ornith 151,552 | 26.10 | 26.59 | 53.4 | 522 |
| Ornith 165,888 | 26.42 | 26.91 | 21.8 | 510.9 |
| Ornith 180,224 | 26.75 | 27.24 | 6.0 | 207.3 |
| Ministral 175,435 | 25.64 | 26.13 | 27.2 | 167.3 |
| Ministral 183,801 | 26.45 | 26.94 | 27.3 | 150.7 (warm) |

Every Ornith start below the line decodes at 53 to 55 tok/s, every start above it at 6 to 22. Free, inactive and
purgeable memory before the loads was 26 to 27 GB, so the RAM was not short. Ministral's decode holds across the
line (27.2 to 27.5 tok/s); its prefill at 183,801 (126.4 in the first start of a series) was a cold start: warm it is
149.7 to 154.8 at 178,710 and 150.7 at 183,801, the same within the load of that hour.

### 2. Holding the buffers resident does not move the line

Ornith 180,224, 160 tokens: `TONA_METAL_PIN_OWN=1` fails the first prompt with "Insufficient Memory
(kIOGPUCommandBufferCallbackErrorOutOfMemory)"; `TONA_METAL_PIN=rset` gives prefill 489.6 tok/s (plain 207.3) and
decode 8.6 tok/s (plain 6.0), swap +0.12 GB, free memory never below 16.6 GB. Apple describes the working set as "an
approximation of how much memory, in bytes, this GPU device can allocate without affecting its runtime performance"
([recommendedMaxWorkingSetSize](https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize));
`requestResidency()` "may postpone some of the necessary steps to make allocations resident in scenarios where other
apps have competing memory needs"
([MTLResidencySet](https://developer.apple.com/documentation/metal/mtlresidencyset),
[residency sets](https://developer.apple.com/documentation/metal/simplifying-gpu-resource-management-with-residency-sets)).
What happens above the line is not documented; these starts show it: out of memory with the pin, slow without.

### 3. Decision and the new plans

Decision: every Metal model plans against one room, `min(working set, RAM - RAM reserve) - max(others in use, 0.49 GB)
- policy floor / 4` (`engine/core/memory/unified_pool.h`). The setup reads "In use system memory" before anything of
ours is loaded, the engine at its load; 0.49 GB, the idle desktop measured here, is the lower bound. The quarter of the
floor (256 MiB balanced) covers the smallest gap measured between a fast start and the line (26.80 - 26.59 = 0.21 GB).
A context set by hand is honored, with one log line above the line ("Ministral 3 holds 0.49 GB more ... A context of
178490 would fit", read at 183,801).

Proof at the new plans (load of the hour: other programs 16 to 23% of the CPU threads, quiet check warned):

| Start | Ours (GB) | Decode tok/s | Prefill tok/s |
|---|---:|---:|---:|
| Ornith 143,360, first start of the series | 25.91 | 58.3 | 204.3 (cold) |
| Ornith 122,880, control, first start | 25.45 | 55.6 | 208.0 (cold) |
| Ornith 143,360, second start | 25.91 | 56.9 | 510.9 |
| Ministral 178,710, warm | 25.96 | 27.3 / 27.5 | 149.7 / 154.8 |

Setup contexts (positions, one agent, balanced; the offer's 78% working set, an idle desktop), old (`e6d5e095`)
against new:

| Mac | Inkling | Ministral | Ornith | Bolt | Bienenelfe iq2_xs | Qwen4 | Recommended |
|---|---|---|---|---|---|---|---|
| 16 GB | 0 / 0 | 34,568 / 37,844 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | Ministral / Ministral |
| 18 GB | 74,174 / 0 | 55,023 / 58,299 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | Inkling / Ministral |
| 24 GB | 262,144 / 262,144 | 106,000 / 109,276 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | Inkling / Inkling |
| 32 GB | 262,144 / 262,144 | 175,435 / 178,710 | 180,224 / 143,360 | 262,144 / 262,144 | 262,144 / 262,144 | 183,296 / 152,576 | Inkling / Inkling |
| 64 GB | 262,144 everywhere | | | | | | Inkling / Inkling |

Ministral gains a little everywhere (its old plan kept the whole 1 GiB floor, the new one 0.49 GB plus 256 MiB).
Inkling leaves the 18 GB Mac: its 74,174 positions were the room the line takes. With other programs at 2 GB,
Ministral plans 4,899 (16 GB), 42,612 (18), 93,588 (24) and 163,023 (32) positions
(`installer/tests/test_recommend_fits.cpp`).

Open point: the engine has no automatic context mode on Metal (`TONA_CTX_AUTO` reaches neither `tona-server` nor a
backend), so a start whose others hold more than at setup time warns but does not lower its context. Lowering it
needs the flag passed through and a formula of each model's peak before it allocates (Ministral has one,
`models/ministral3/vram_geometry.h`; Ornith, Bolt, Kolibri and Inkling count after their allocation).

## Test conditions

### Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: no toolkit found
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 3.73, 4.52, 4.96
- CPU use by other programs over 0.5 s: 20.1 % of all threads
- sandbox: no
- Commit: `786904da6` 

Quiet check before the proof starts: do not measure (other programs 20.9 to 23.2% of the CPU threads); after:
warning (16.1 to 19.2%). The machine was not quieted further; the speeds are thresholds against the line, not A/B
numbers.
