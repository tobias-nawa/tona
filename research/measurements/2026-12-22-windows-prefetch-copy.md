# Windows HIP: why the expert prefetch copy waits for a kernel yield (#1316)

## Plan

- **Question**: Why does the asynchronous expert prefetch copy (`hipMemcpyAsync` on its own stream) finish on Windows HIP only when the polling Mega kernel yields (about 200 ms per `Mega::prefetch_settle()`), and can it finish without that? If yes, does the prefetch raise decode compared with the default of [2026-12-16-windows-pin-stall.md](2026-12-16-windows-pin-stall.md) (prefetch off: decode 27.8 then 37.4 tok/s, prefill 294 to 302 tok/s on Ornith Q4_K_M)? The only good outcomes are a measured gain or a documented reason to keep it off.
- **Prior art** (checked on the ROCm 7.2.1 sources of `ROCm/clr`, tag `rocm-7.2.1`, `rocclr/device/pal`):
  - Windows HIP runs on the PAL backend with `AMD_DIRECT_DISPATCH=false` (`rocclr/utils/flags.hpp`): every stream has a worker thread (`HostQueue::loop`) that records commands into a PAL command buffer and submits it to WDDM on a flush, not per command. `VirtualGPU::Queue::flush` (`palvirtual.cpp`) submits; `GPU_FLUSH_ON_EXECUTION` (default false) would wait on the fence after every submit.
  - Each stream (`VirtualGPU`) owns a compute queue and an SDMA queue. When a compute command buffer is submitted under HIP, `Queue::flush` calls `WaitForIdleSdma()` ("Force CPU sync if there are pending operations on SDMA, until OS fences will be added", `palvirtual.cpp`, `rocm-7.2.1`). That is a CPU-side wait, but only for the SDMA work of the same stream.
  - Hardware queues are shared: `GPU_MAX_HW_QUEUES` (default 4, "extra streams reuse queues round-robin") and `DEBUG_CLR_AQL_BARRIER_OPT` (newer than 7.2.1). A stream that shares a compute queue with the polling Mega kernel runs behind it in WDDM.
  - `PAL_DISABLE_SDMA` (default false) and `GPU_BLIT_ENGINE_TYPE` (0 default, 3 = kernel blit) select the copy path; with SDMA off, copies run as blit kernels on the compute queue. Blit kernels take CUs; a persistent kernel that fills the GPU can starve them. Copies up to `GPU_FORCE_BLIT_COPY_SIZE` (16 KB) always use blit kernels; expert slots are larger.
  - `HSA_ENABLE_SDMA` belongs to the ROCr (Linux) path and does nothing on PAL.
  - Open issue [ROCm/rocm-systems#17667](https://github.com/ROCm/rocm-systems/issues/17667) (opened 2026-12-07, state open, Windows, gfx1201): concurrent `hipGraphLaunch` and `hipMemcpyAsync` on a second stream give `hipErrorLaunchFailure` and a bugcheck in `amdkmdag.sys`; it confirms the per-stream worker thread and the compute versus SDMA split, but not our stall.
  - NVIDIA forum report of the same family on WDDM (copy/copy overlap lost after Windows 11): [forum thread](https://forums.developer.nvidia.com/t/concurrent-memory-transfers-broken-after-upgrading-from-windows-10-to-windows-11/333298). No ROCm issue with our symptom (copy waits for a running kernel) was found.
- **Hypotheses, ranked** (H1 and H3 are cheap to rule out first):
  1. H1, queue sharing: the prefetch stream shares a hardware compute queue with the Mega kernel (`GPU_MAX_HW_QUEUES` 4; null stream, prefetch stream, two spacer streams, prefill copy stream), so the copy sits behind the kernel in one queue. Test: `GPU_MAX_HW_QUEUES=16`, `TONA_QUEUE_SPACERS=0`.
  2. H2, blit kernel starved: on this virtualized card there is no usable SDMA engine or the copy takes the blit path, and the blit kernel gets no CU while the Mega kernel owns them. Test: probe with a kernel that leaves CUs free (one block) versus a full grid; `PAL_DISABLE_SDMA=1` and `GPU_BLIT_ENGINE_TYPE=3` must move the result if SDMA was in use.
  3. H3, batched submission: the copy command stays in the user-mode command buffer until a wait flushes it, and the wait flushes only behind the kernel. Test: `hipStreamQuery` right after the copy (`TONA_PREFETCH_FLUSH=1`), polling waits (`TONA_PREFETCH_WAIT=1` or `2`).
  4. H4, OS event with a coarse wake-up: the wait returns late although the copy is done. Test: polling wait versus event wait in the probe, copy time measured by polling `hipEventQuery`.
  5. H5, CPU write through a mapped or large-BAR pointer avoids the queue: needs device memory that the CPU can map; not tried unless the probe shows that the queue is the cause and no switch fixes it (expert slots are plain device allocations today).
- **Experiment order** (VM time only for building and measuring):
  1. Build `copy_probe.hip` (scratch, not in the repo; spin kernel stops itself after 300 ms, far below the 2 s watchdog; copy of 2 MiB from pinned memory on a second stream) and the engine with `TONA_PREFETCH_WAIT`, `TONA_PREFETCH_FLUSH`, `TONA_PREFETCH_STATS`.
  2. Probe matrix: wait kind (event sync, event query, stream query, flush then sync) x grid (full, half, one block) x kernel stream (null, non-blocking) x environment (`PAL_DISABLE_SDMA`, `GPU_MAX_HW_QUEUES`, `GPU_BLIT_ENGINE_TYPE`, `GPU_FLUSH_ON_EXECUTION`). Result per cell: time until the copy completes while the kernel runs (about 25 ms means overlap, about 300 ms means blocked).
  3. If a cell fixes it (it did not, see Results): engine with `TONA_PREFETCH=8` plus that switch, `tona-hip-bench` 1 run, then 3 runs of the best variant. Same generated ids hash required (`d3b0861e3c1d17c4`).
  4. Whatever the result, then `ctest -L unit` of main on Windows HIP and a server run of Inkling 2 Mini.
- **Workload**: `tona-hip-bench` on `Ornith-1.5-35B-Q4_K_M.gguf`, 511-token prompt, 2 warm prefill rounds, 128-token decode, 3 repeats, `--ctx 2048`, `TONA_DETERMINISTIC=1`, default CPU experts, about 3 minutes per run.
- **Expectation with tolerance**: if H1 or H3 holds, settle waits drop below 5 ms and decode with prefetch is within +-10% of the no-prefetch default or better; if H2 holds, no switch helps and the prefetch stays off.
- **Active tooling**: `TONA_DETERMINISTIC=1`, ROCm 7.2.1, driver 32.0.31019.6049, `gfx1101` Release build.

### Test conditions

- CPU: AMD EPYC 9V64 32-Core Processor, 6 cores / 12 threads
- GPU: AMD Radeon PRO V710 MxGPU, 12.7 GiB VRAM, `gfx1101`
- RAM: 64.0 GiB
- OS: Windows 11, kernel 10.0.26200 (AMD64)
- Driver and toolkit: ROCm 7.2.1 core SDK (`amdhip64_7.dll` 7.2.60201, `Direct Dispatch: 0`), driver 32.0.31019.6049
- TONA_* variables: `TONA_DETERMINISTIC=1`, plus the variable named per row
- Quiet check: single-user VM, one job at a time (no build during a timed run); `tools/quiet_check.py` and `tools/hw_report.py` are Linux tools and were not run.
- Build: `main` at `42479e27` plus the counters of this change (`TONA_PREFETCH_STATS`), single-arch `gfx1101` Release

## Results

### Probe: does any work start while a polling kernel runs?

A scratch probe (not in the repo) starts a spin kernel that stops itself after 100 device-clock ms (one block or a full grid, bounded far below the 2 s watchdog), waits until the kernel reports that it started, then submits a 2 MiB host-to-device copy of pinned memory (`hipHostMalloc`, mapped) on a second non-blocking stream and records when the copy is complete. Without a running kernel the HIP log shows the same copy submitted in 0.14 ms and the stream idle right after.

- The completion of a kernel is seen late: a kernel that spins for 50, 100, 200, 400 and 500 device-clock ms is complete after about 105, 205, 410, 616 and 715 ms of wall time (the device clock itself is exact, 100005 kHz measured against the host clock, see below). So `TONA_MEGA_YIELD_MS=100` is a yield that the host sees after about 205 ms, one yield and not two as the 2026-12-16 file assumed.
- In every variant the copy completes only when the kernel ends (about 165 to 180 ms after the submit, kernel end at about 180 to 200 ms), also with a kernel of one block that leaves 26 of 27 CUs idle.

| Variant | Copy completes while the kernel runs? |
|---|---|
| `hipEventSynchronize`, `hipEventQuery` polling, `hipStreamQuery` right after the copy then wait | no, no, no |
| `hipStreamQuery` polling | no result: the loop did not end in 20 s (not understood; the engine does not use it) |
| spin kernel of one block, half and full grid | no |
| spin kernel on the null stream or on a non-blocking stream | no |
| copy of 1 KiB (blit kernel path), 16 KiB, 2 MiB | no |
| copy by our own kernel (16 blocks reading the pinned buffer) on the second stream, one-block and full-grid spin kernel | no |
| `PAL_DISABLE_SDMA=1`, `GPU_BLIT_ENGINE_TYPE=3` | no |
| `GPU_MAX_HW_QUEUES=1` and `=16` | no |
| `GPU_FLUSH_ON_EXECUTION=1`, `DEBUG_CLR_AQL_BARRIER_OPT=0`, `ROC_ACTIVE_WAIT_TIMEOUT=100000`, `GPU_FORCE_BLIT_COPY_SIZE=65536` | no |
| `AMD_DIRECT_DISPATCH=1` | the probe did not end in 20 s |

Hypotheses: H3 (batched, never submitted) is ruled out by the query and the flush variants; H4 (coarse OS wake-up) by the polling variant; H1 (shared hardware queue) by `GPU_MAX_HW_QUEUES`, the second-stream variants and the copy kernel on idle CUs; H2 (blit kernel starved of CUs) by the one-block kernel and by the copy kernel. What holds: on this card and driver, no other work of the process starts while a kernel runs, whatever the stream, queue count, engine or CU load. The layer is not identified (WDDM scheduling of one engine node, the SR-IOV virtual function, or the driver); it cannot be changed from user mode with the switches above. H5 (CPU write into device memory) was not tried: the slots are plain device allocations and no switch makes them CPU-visible.

### Engine: `tona-hip-bench`, Ornith Q4_K_M

Workload as in the plan, 2 decode repeats per run, prefill of 3 rounds; generated ids hash `d3b0861e3c1d17c4` in every run. Prefetch statistics are the new `TONA_PREFETCH_STATS` line.

| Variant | Prefill (3 rounds) | Decode repeat 0 / 1 | Settle waits (over 50 ms, mean) |
|---|---|---|---|
| default, prefetch off (today) | 271 / 302 / 302 | 27.84 / 38.08 | - |
| `TONA_PREFETCH=8` | 263 / 266 / 267 | 1.38 / 1.52 | 6673 (839, 25.8 ms) |
| `TONA_PREFETCH=8`, polling `hipEventQuery` wait, `hipStreamQuery` flush after the copies | 267 / 266 / 267 | 1.32 / 1.56 | 6673 (852, 26.2 ms) |
| `TONA_PREFETCH=8`, `TONA_MEGA_YIELD_MS=10` (about 20 ms of wall time) | 264 / 266 / 267 | 9.67 / 10.67 | 6673 (0, 3.1 ms) |

- The engine behaves as the probe: with the prefetch on, a copy completes at the next kernel yield. A shorter yield bounds the stall (mean wait 3.1 ms) but costs more in kernel restarts than the prefetch can bring, and decode stays at a quarter of the default. The prefetch also lowers prefill by 12% (302 to 266 tok/s) through its extra queues.
- The prefetch cannot beat the default on this card: the copy would have to overlap with the running kernel, and nothing does. The default (off) decodes 27.8 then 38.1 tok/s and prefills 302 tok/s, the same as on 2026-12-16 (27.8 then 37.4, 294 to 302).

### `TONA_KV_VMM` on Windows (coordinator question)

Reason in git history: `ee45c282` set the default to 0 on Windows because `hipMemAddressReserve` ranges overlapped `hipMalloc` weight buffers on ROCm 7.2.1 WDDM and corrupted a router weight as the KV cells grew ([2026-12-02-win-rdna3-v710.md](2026-12-02-win-rdna3-v710.md)).

| Setting | Result |
|---|---|
| `TONA_KV_VMM=0` (default) | loads; prefill 296 / 304 / 303 tok/s; decode 28.52 / 38.14 tok/s; same ids hash; weights and buffers 2.60 GB |
| `TONA_KV_VMM=1` | does not run: `KV VMM: reserved 69 GB VA arena (0 MiB chunk granule)`, then `error: gpu::Mega: KV VMM commit of 589824 bytes failed (invalid argument)`; no tokens |

`hipMemGetAllocationGranularity` returns a granule of 0 MiB on this runtime and the first commit fails, so the default stays 0 on Windows.

### While the machine was up: unit tests and Inkling 2 Mini on Windows HIP

- `ctest -L unit` (256 tests; tree = `main` at `42479e27` plus the two counters of this change; single-arch `gfx1101`, `ninja -k 0 all`): 237 passed, 19 did not. Not run (18): `client_app_cli` and `client_save` do not compile (`test_client_app_cli.cpp:29` and `test_client_save.cpp:59` stop on `-Werror,-Wunused-function`: `touch_file`, `put_model_file`); `tona-hip-expert-check` does not compile (`tona_expert_check.hip:133` uses `setenv`, which Windows does not have); the executables of `cpu_experts`, `cpu_experts_avx2`, `gemm_dot`, `exp`, `audio_ops`, `parakeet_mini`, `cohere_mini`, `nemotron_diar_mini` and `audio_gguf_validation` fail to link (only the `test_exp` link error was read: undefined `__cpu_model` and `__cpu_indicator_init` from `gemm_dot_avx512.cpp`, compiler-rt builtins missing in this hand-made configuration); the causes for `mineru_load`, `mineru_oracle`, `backend_registry`, `audio_service`, `routes_audio`, `routes_ocr`, `ocr_real_pages` and `tona_v1` were not read. Failed (1): `client_update_notice` (6 expectations on the error text, `test_client_update_notice.cpp:148`). None of these touch the files of this change; they are open for a separate issue. All GPU unit tests that were built passed.
- Inkling 2 Mini IQ3_S (`tona-server --ctx 140000`, no drafter, 12.7 GiB card, nothing else on the GPU): `inkling offload: core 128/128, outer 74/128 experts/layer in VRAM (8.54 GB total), 1.88 GB in host RAM`; planned context 77796 of 140000 requested (KV int8 2.55 GB in VRAM, VRAM 12.25 GB, 100 expert slots per layer, 1.9 GB pinned); loaded in 7.0 s; one request of 29 prompt tokens (0.7 s) and 200 tokens decoded at 25.5 and 25.6 tok/s (decode, one sequence, no drafter). The answers are plain code text.

## Drop record: two transfers that need no second submission

The probe shows that nothing of the process starts while a kernel runs, which rules out every copy with a submission of its own. Two paths without one were weighed and not built.

- **A, the running kernel copies.** A few workgroups of the persistent kernel read the experts of layer l + 1 from pinned host memory and write them into the slots, driven by the mailbox. The mechanism exists: `op_expert_copy` (`kernels/ops/mega_op_wait.h`) copies `n_miss` experts from the pinned refill buffer into slots, and the planner already lets the kernel read pinned experts in place (`P.gd`, "read by the GPU over PCIe" in the bench line). A would use the first with the pinned experts as the source.
- **B, the CPU writes into graphics memory** through a large BAR, with store order and a flush before the slot is published. It needs a host pointer to device memory, which neither the allocation flags used here nor the HIP calls of this runtime are known to give on Windows (not tried, see the probe below).

Upper bound, from the runs above (decode, `TONA_PREFETCH=8` against off):

| Repeat | Misses per token, off | Misses per token, prefetch on | Removed | Upper bound |
|---|---|---|---|---|
| 0 (cold) | 44.6 (5713 of 128 tokens) | 9.2 (1182) | 35.4 (79%) | about 1.2 ms of 35.9 ms per token, 3.4% |
| 1 (steady) | 3.7 (468) | 3.4 (440) | 0.3 | about 0.01 ms, 0.04% |

- Measured: the miss counts (the hits and misses of the `generated ids hash` lines), the token times, the prefetch of 15037 experts in the whole run (`TONA_PREFETCH_STATS`).
- Estimated: 46 us saved per removed miss (average of the planner's CPU and GPU-direct prices minus 12 us for a hit; the CPU part overlaps with GPU work, so the real gain is lower) and 3.4 MB per expert (71 MB read over PCIe per token divided by 20.8 experts, from the bench line). With these, a prefetch of about 59 experts per token moves about 200 MB per token against about 55 MB for the GPU-direct reads it replaces: about three times the PCIe traffic, which competes with the reads of the running layer.
- On Linux the same prefetch gains 2.5% on the Coder (with `TONA_FILL=2` in both arms) ([2026-10-24-misses.md](2026-10-24-misses.md), 64.6 against 63.0 tok/s).
- Drop reason: nothing in steady decode, below 3.4% in cold decode before the added PCIe traffic; A and B share this bound.
- Look again if a driver or card lets a copy overlap a running kernel (run the probe below), or if a model has many misses in steady decode.

Probe, to rebuild it: a HIP program that starts a kernel which spins on `wall_clock64()` for a fixed count of ticks (and stops earlier when a host flag asks it to; 100 ticks of milliseconds is about 200 ms of wall time on the V710), waits through a host-coherent flag until the kernel has started, then submits the copy (a `hipMemcpyAsync` of 2 MiB from `hipHostMalloc` mapped memory on a second non-blocking stream, or a 16-block copy kernel) and records with `hipEventQuery` when the copy completes against when the kernel ends. Variants: one block, half and full grid; null or non-blocking stream for the spin kernel; the environment variables of the table. For A, the same kernel with workgroups 1.. waiting for a host flag and then copying a pinned buffer to device memory with a release fence and a system-scope counter, checked byte for byte afterwards. For B, print `isLargeBar` and the managed-memory attributes of `hipDeviceProp_t`, allocate with `hipMalloc` and `hipExtMallocWithFlags` (fine-grained, uncached, contiguous), read `hipPointerGetAttributes().hostPointer`, and write through it only inside `__try`. Neither A nor B was run.

### Stream priorities (2026-12-24, Radeon PRO V710, same driver)

Untried variant of the probe: the spin kernel (200 ms, one block) on a stream of the lowest priority (1), the 2 MiB copy
on a stream of the highest priority (-1), against the same pair on two ordinary non-blocking streams. Three trials each.

| Variant | Copy done after the submit (ms) | Kernel total (ms) | Copy completes while the kernel runs? |
|---|---|---|---|
| ordinary non-blocking streams | 368, 378, 363 | 398 to 404 | no, 0 of 3 |
| low-priority kernel stream, high-priority copy stream | 369, 378, 374 | 399 to 406 | no, 0 of 3 |

Stream priority changes nothing: the copy still completes only when the kernel has ended. The drop stays.

## Decision

Keep the expert prefetch off on Windows HIP (the default of #1315). It cannot overlap with the polling kernel on the Radeon PRO V710 under driver 32.0.31019.6049, and with the yield shortened it still loses 70% of the decode. The comment in `setup_cpu_mode()` names the measured cause. `TONA_PREFETCH` stays as an override. Other Windows GPUs (RX 7700/7800 XT, RX 9060 XT, RX 9070, native instead of virtual functions) were not measured; the probe can be run on them to see whether a copy overlaps there (the same spin-kernel and copy test, no engine needed).

Linux code paths are unchanged apart from two counters in `prefetch_settle()` that are read only with `TONA_PREFETCH_STATS`.

## Tick rate of wall_clock64: exact; run time limit of a kernel with a copy pending: between 500 and 550 ms

An earlier reading of the probe (a 100 ms spin complete after 200 ms) suggested that the device clock runs at half the reported rate, which would double every time limit counted in `wall_clock64` ticks. That was wrong. `platform/wall_clock_rate.cpp` measures the tick rate against the host's steady clock (three kernels of 20 reported ms, the host sees the start and end flags through mapped memory, median): reported 100000 kHz, measured 100005 and 100004 kHz in two runs. The ticks are exact; what is late is the signal that the kernel is complete. The measurement stays in the engine as a guard (it changes the rate only if it differs from the reported one by more than 5% and by less than a factor of 5, and logs that once); `TONA_WALL_CLOCK_LOG=1` prints the numbers.

Kernel run limit (probe, one block, `copy_probe 0 2 2048 <spin> 0 1`, nothing else on the GPU):

| Spin (device ms) | Completion seen after (wall ms) | Tries | Result |
|---|---|---|---|
| 200 | 410 | 3 | complete |
| 400 | 616 | 3 | complete |
| 450 | 666 | 2 | complete |
| 500 | 715 | 2 | complete |
| 550 | 2099 | 1 | killed after 2 s, device time 0 |
| 600 | 2100, 2107, 11052 | 3 | killed after 2 s (third try 11 s) |
| 800, 1000 | not run: the display driver was gone | | HIP error 100 after the resets |

The completion is seen at the spin time plus about the same again up to 200 ms, then plus about 215 ms. In this probe a kernel that runs 550 ms or longer is not completed at all and the driver resets the GPU after the 2 s of the watchdog (system event: the display driver `amduw23g`, id 3081). After three resets the GPU device was in an error state (device manager code 22) and no process could open it (HIP error 100); `az vm restart` brought it back.

Counter-evidence from the engine: the diagnostic build (`-DTONA_WAIT_DIAG=ON`) with `TONA_TEST_FREEZE_MS=1000 TONA_TEST_FREEZE_ALL=1` keeps the Mega kernel busy for 1,000 ms without a yield, with the default pass budget and with `TONA_MEGA_BUDGET_MS=150`. Neither run produced a driver event or a reset; both ended with `error: gpu::Mega: no message from router 21 at position 83, no step recorded` (exit 2). The probe killed the GPU with a second-stream copy pending behind the running kernel; the engine run had none pending. So the 500 ms is a limit of a kernel with other queued work of the process behind it, not shown for a lone kernel (not tested further to avoid another reset). The engine's pass budget (1,500 ms plus 300 ms grace), `HOST_WAIT_MS` (1,000 ms) and `TONA_MEGA_TIMEOUT_MS` (1,000 ms) are above 500 ms; only the host waits yield (every 100 ms). With the prefetch off (the Windows default) no copy is pending behind the Mega kernel on the compute queue, which is consistent with no reset in the whole session; the prefill copy stream was not tested with a long kernel.

## Plan for a Windows AMD session (V710, gfx1101)

Measured so far on this card: one model with speed runs (Ornith Q4_K_M, 511-token prompt, context 2048, no drafter), one Inkling 2 Mini request, the unit tests. Rule for every item: baseline first on the same code, three runs with spread, same ids hash where `TONA_DETERMINISTIC=1`, prefill and decode named apart, no build or download during a timed run, `quiet_check` before and after. Keep a gain that holds in 3 runs (also small ones); otherwise write a drop record. "Native" marks what also says something about a native RDNA4 card; "V710" marks what only concerns this virtual one.

| # | Item | Minutes | How | Pass or drop | Says something about |
|---|---|---|---|---|---|
| 1 | Tick rate and watchdog margin | 15 | Start a server with the new code on Ornith and read the `wall clock:` line; forced abort with the existing test switches (`TONA_TEST_FREEZE_MS`, `TONA_TEST_FREEZE_ALL`, `TONA_TEST_FREEZE_GEN`) and a pass budget below the driver limit | Measured rate within 5% of 2x or of 1x; the clean abort comes before the driver reset | V710 (native: confirms the rate rule) |
| 2 | Baselines of the five models with their default drafters (Ornith, Inkling 2 Mini, Qwen4, Bienenelfe, Bolt) | 60 | `scripts/ab.py` short prompt; 16K and 64K where the context fits the card; decode, prefill separately | Table of tok/s with spread; ids hash identical across runs | both |
| 3 | Yield length alone | 20 | `TONA_MEGA_YIELD_MS` 50, 100 (default), 200, 400 with prefetch off, on Ornith and Inkling | Keep a value that is faster in 3 runs without a desktop stall | V710 (WDDM yield) |
| 4 | Loop unroll in `matvec_wide.h:71` | 20 | The `#pragma unroll 2` is off on `_WIN32` and on `TONA_HIP_RDNA3`; the commit that added the `_WIN32` test (`ee45c282`) gives no reason. Build with the test removed for `_WIN32` only, compare decode and prefill | Keep if faster in 3 runs and tokens identical, else record why it stays off | native RDNA3, V710 |
| 5 | Memory with KV VMM off, long prompts | 20 | 64K prompt on each model, VRAM from the server log, context planned | Context and speed per model against the 12.7 GiB card | V710 |
| 6 | CPU expert threads on this CPU | 20 | Thread count of the CPU expert pool (the planner value against 2 smaller and 1 larger; the switch is found in `engine/cpu/team_pool.cpp` before the run) on Inkling | A value that is faster in 3 runs | V710 host CPU |
| 7 | Launch and flush cost per pass | 15 | Per-pass time from the stats at short outputs against the pass count; `hipStreamQuery(nullptr)` flush on and off (`mega_launch.cpp`) | Gain in 3 runs | V710 (WDDM) |
| 8 | Real agent session against the server | 25 | Replay of recorded requests; delete the bodies (private paths) from the VM afterwards | No abort, no stall, stable speed over the session | both |
| 9 | Newer driver and HIP runtime, only with 45 minutes left | 45 | Record the old versions and the way back first; repeat the copy probe and `TONA_KV_VMM=1` | Copy overlaps or KV VMM loads: look at prefetch and VMM again | V710 and driver |

Order by value per minute: 1, 2, 3, 5, 4, 6, 7, 8, 9. Downloads start first and no timed run overlaps them.
