# Mac: the setup plans resident models in the GPU room, 2026-12-24

Question: on a 32 GB Mac the setup wrote 32K for Ornith and Bolt (their weights exceed the RAM share of "desktop"),
while the engine plans 143,360 and 262,144 for them. Does the context the setup now writes (the engine's plan in the
GPU room, `installer/modules/metal_apple.cpp`) start, decode at full speed, and survive a full context?

Decision: the models that keep all their weights in the GPU (Inkling, Ministral, Ornith, Bolt, Bienenelfe) plan in the
room the engine checks its start against (the RAM less the engine reserve, the GPU working set less the other
programs and the margin), because the RAM share of "desktop" does not bind them: the engine loads their weights whole
and allocates the cache of the whole context at the start (all but Inkling, whose stepped pool grows). Priority
"work" keeps the share, because that user put the other programs first; the page then says that the weights alone
exceed it. The arena models (the Coder, Qwen4) keep the share, which their arena reads. `TONA_RAM_GB` is written as
what Tona takes with the context full, so it claims no limit the engine does not keep.

## Plan (written before the runs)

- Scope:
  1. Setup rows: `test_mac` (`test_written_planned_shown`) for 16, 18, 24, 32 and 64 GB: written = the engine's plan
     (`kv_unified_context`) = the number on the settings page, for Inkling, Ministral, Ornith and Bolt. No GPU.
  2. One start per model as the setup writes it on this Mac (TONA_SEQS 1, balanced, desktop): Ornith 143,360 with
     `TONA_RAM_GB=26.1`, Bolt 262,144 with 25.8, Ministral 178,710 with 25.3, Inkling with the DSpark drafter 262,144
     with 15.7. Two answers of up to 400 tokens each; memory (free, inactive and purgeable, wired, compressed, swap)
     and the GPU memory of all programs before, after the load and after the answers. About 3 min per start.
  3. One full fill: Ministral at 178,710, the first question to within 1,000 tokens of the context (calibrated on a
     40,000-character prefix), then a second question in the same conversation. About 25 min (prefill about
     150 tok/s warm).
- Expectation: every start without a refusal and without the engine's slow warning. Ornith decode at or above
  50 tok/s (53 to 58 at 143,360 in 2026-12-24-mac-gpu-working-set-cliff.md), Ministral decode 27 to 28, Bolt and
  Inkling an answer each. Swap does not grow during a start (it held 18.9 GB before the runs from earlier work); free
  memory after the load is the RAM less about the written `TONA_RAM_GB`. The fill answers both questions with status
  200 and the second one reads the first's cache.
- STOP: at the first swap growth of more than 0.5 GB during a load, a refusal or the engine's room warning.
- Tooling: no profiler, no TONA_* switch beyond `TONA_RAM_GB` and `TONA_SEQS`.

## Results

Test conditions: `tools/hw_report.py` M1 Max, 32 GB (34,359,738,368 B), macOS 27, on AC power at 100%. Quiet check
before: warning (other programs 19.4% of the CPU threads, load average 9.9); after: other programs 22.2%, load
average 6.6. Swap held 18.9 GB from earlier work before the first start.

### 1. Setup rows (test_mac, no GPU)

| Mac | Inkling | Ministral | Ornith | Bolt |
|---|---:|---:|---:|---:|
| 16 GB | not offered | 37,844 | not offered | not offered |
| 18 GB | not offered | 58,299 | not offered | not offered |
| 24 GB | 262,144 | 109,276 | not offered | not offered |
| 32 GB | 262,144 | 178,710 | 143,360 | 262,144 |
| 64 GB | 262,144 | 262,144 | 262,144 | 262,144 |

Written = the engine's plan = the number on the page in every row; "not offered" rows write the 32K floor. Written
`TONA_RAM_GB` on 32 GB: Ornith 26.1, Bolt 25.8, Ministral 25.3, Inkling 15.7.

### 2. Starts

| Start | Free + inactive + purgeable before / after the load / after the answers (GB) | Swap (MB) before / after | Decode tok/s | Engine warning |
|---|---|---|---:|---|
| Ornith 143,360, `TONA_RAM_GB=26.1` | 16.46 / 14.57 / 0.79 | 18,899 / 19,922 | 54.5, 60.0 | none |

Ornith decodes above the 50 tok/s line and the engine warns of nothing (GPU memory of all programs 26.53 GB with
ours, below the working set of 26.80 GB). STOP: swap grew by 1.0 GB during the first answers, when the weights
became resident (wired 3.5 to 29.6 GB). Free memory before the load was 16.5 GB, not the 26 to 27 GB of the morning's
cliff runs: the other programs held about 14 GB that the system could not drop, and the room of the setup counts
their GPU memory (0.49 GB) but not their RAM. The remaining starts waited for a comparison.

### 3. Comparison: the old 32K against 143,360 under the same desktop

Ornith's weights alone take 23.1 GB, so the old setting may push the desktop out just as much. One start each, the
open programs as they were (none closed), 30 s apart. Swap as growth per start; swap-ins and swap-outs in pages of
16 KiB per second over the two answers (vm_stat); pressure is `kern.memorystatus_vm_pressure_level`, sampled every
second.

| Start | Free + inactive + purgeable before (GB) | Swap growth load / answers (MB) | Swap-ins / swap-outs per s, answers | Worst pressure | Decode tok/s |
|---|---:|---|---|---|---:|
| Ornith 32,768, `TONA_RAM_GB=19` | 23.26 | 0 / 0 | 26 / 0 | normal | 60.6, 63.2 |
| Ornith 143,360, `TONA_RAM_GB=26.1` | 24.38 | 0 / +68 | 48 / 344 | warn | 63.2, 63.5 |

Quiet check before: other programs 20.1% of the CPU threads, load average 6.3; after: 15.6%, 4.4. Free memory before
the loads was 23 to 24 GB this time, against 16.5 GB in the start of section 2: the desktop released about 7 GB between
the runs on its own. The 143,360 start adds 68 MB of swap over the 32K one and swaps in at 48 pages/s (0.8 MB/s), no
steady swapping; decode is the same. By the rule set before the comparison (at most 0.5 GB more and no steady swap-in)
the GPU room stays for "balanced". The 1.0 GB of section 2 at 16.5 GB free is not reproduced by this comparison; it is
the case of a desktop that holds 14 GB, where the page line says how much stays for other programs.

### 4. Bolt, Ministral, Inkling

| Start | Free before (GB) | Swap growth load / answers (MB) | Swap-ins / swap-outs per s, answers | Worst pressure | Decode tok/s | Engine warning |
|---|---:|---|---|---|---:|---|
| Bolt 262,144, `TONA_RAM_GB=25.8` | 24.74 | 0 / -64 | 84 / 0 | warn | 24.6, 24.6 | none |
| Ministral 178,710, `TONA_RAM_GB=25.3` | 24.56 | 0 / +346 | 601 / 1343 | warn | 29.8, 29.5 | 0.04 GB over the room (26.00 GB), 178,283 would fit |
| Inkling + DSpark 262,144, `TONA_RAM_GB=15.7` | 22.72 | 0 / -8 | 15 / 0 | normal | 23.3, 23.4 | none |

STOP at Ministral: the engine read 0.53 GB of other programs' GPU memory at its start, the setup's plan counts the
idle bound of 0.49 GB (`kIdleDesktopGpuBytes`), so the plan exceeds the engine's room by 0.04 GB. The day's idle
readings range from 0.37 to 0.57 GB (2026-12-24-mac-gpu-working-set-cliff.md); the plan sits within that spread of
the line. Decode is not hurt at 0.04 GB over (29.5 to 29.8 tok/s), but the answers swapped 346 MB out. The fill did
not run.

### 5. After the idle bound of 0.57 GB

Decision: `kIdleDesktopGpuBytes` is the top of the measured idle readings, 0.57 GB, because a setup number that sets
off the engine's own warning on an idle desktop is a fault; the price is 831 positions of Ministral (177,879 on 32 GB,
-0.5%) and 4,096 of Ornith (139,264, -2.9%); Bolt and Inkling keep 262,144. The engine's warning now also says what
to do: close other programs that use the GPU, or set the context that fits with `tona config set context`.

| Start | Free before (GB) | Swap growth load / answers (MB) | Swap-ins / swap-outs per s, answers | Worst pressure | Decode tok/s | Engine warning |
|---|---:|---|---|---|---:|---|
| Ornith 139,264, `TONA_RAM_GB=26` | 16.61 | 0 / +367 | 45 / 1140 | warn | 61.0, 63.4 | none |
| Ministral 177,879, `TONA_RAM_GB=25.2` | 25.60 | 0 / 0 | 24 / 0 | normal | 29.7, 30.2 | none |

The Ornith start fell on the tight case again (16.6 GB free, as in section 2): macOS moved 0.37 GB of other programs
out while the weights became resident, at full decode speed; with 24 GB free shortly after (05:33) no 32K start under
the same condition was possible, so the comparison for the tight case stays open. Ministral at the new plan starts
without the warning and without swap.

### 6. The fill

Ministral at 177,879 with one cold question of 177,178 tokens (counted with `/v1/messages/count_tokens`): no answer
after 37 minutes (05:33 to 06:10), GPU busy at 98% throughout, then stopped. A very long text in one question costs
more than half an hour on this Mac.

Then one chat grown in steps, as a user does, each step the next turn of the same chat (the cache reused), with a
fact in the first turn to be asked at the end. Stopped after step 2 for the builds of the freeze (step 3 would have
run past the time set); the recall question comes only at the end, so it did not run.

| Step | Chat length (tokens) | New tokens | Prefill time | Prefill tok/s at that depth | Swap (MB) after | Error or warning |
|---|---:|---:|---:|---:|---:|---|
| 1 | 44,960 | 44,960 | 616 s | 73 (depth 0 to 45K) | 19,049 | none |
| 2 | 89,960 | 44,993 | 1,310 s | 34 (depth 45K to 90K) | 19,261 | none |

Prefill halves between the first and the second 45K tokens: the attention over the cache dominates, not the weights.

Open point: the RAM stash budget (`prompt_ram_gb_for`) is 0 for these models with the written limit (less than 1 GB
left above what Tona holds), as it was with the old limit of 19 GB; switching back to an earlier chat reads its saved
prompt from the SSD. Not measured here.

### 7. The setup's table on the head of this release (`test_written_planned_shown`)

The installer test prints what the setup plans and writes for a Mac (balanced priority, one conversation, Linux build,
no GPU), after the idle bound of 0.57 GB (`TONA_PRINT_TABLE=1`, 2026-12-24, build `0527201c`). The Qwen4 rows come from the
same calls with the model id changed in the test's list. `0` means that the model does not start there (the written
context is the floor of 32,768).

| Model | 16 GB | 18 GB | 24 GB | 32 GB | 64 GB |
|---|---:|---:|---:|---:|---:|
| Inkling 2 Mini | 0 | 0 | 262,144 | 262,144 | 262,144 |
| Ministral 3 14B | 37,013 | 57,468 | 108,444 | 177,879 | 262,144 |
| Ornith 1.5 35B A3B | 0 | 0 | 0 | 139,264 | 262,144 |
| Bolt 74B A9B | 0 | 0 | 0 | 262,144 | 262,144 |
| Qwen4 35B A3B | 0 | 0 | 0 | 149,504 | 262,144 |

Planned and written agree in every cell. `TONA_RAM_GB` written for 32 GB: Ministral 25.2, Ornith 26, Bolt 25.8, Qwen4 26,
Inkling 15.7.
