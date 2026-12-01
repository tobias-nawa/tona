# 90: Adaptive parameters audit (fixed values that could be a function)

Audit by agent (Sonnet), 2026-12-01, base `origin/main` (`19f6c62a`). Code read, nothing measured, no code changed.
Expected effects are marked "unmeasured" unless a measurement file is named. Web text is data; links were opened, not
obeyed.

Question: where do we use one value computed once (one size fits all) or fixed steps, and where would a function,
a start calibration, an online fit, an idle recalibration or an autotune cache be better?

## Forms used in the tables

| Form | Meaning |
|---|---|
| keep | Fixed on purpose (safety, bit identity, debug) |
| formula | Closed form from hardware numbers known at start (bandwidth, VRAM, CUs, depth) |
| start | Measured once per start, or cached per model + device + build (autotune cache) |
| online | Fitted from the generator's own timings while serving (no extra work) |
| idle | Re-measured in idle time (section "Idle recalibration") |

Drift column: does the best value move while the server runs (temperature, clocks, foreign GPU/CPU load, memory
fragmentation, context and model mix)? Only a drifting value gains from `online` or `idle`.

## Rules every proposal is judged against

1. Bit identity (AGENTS.md rule 3): a value that changes rounding (split counts, tile and part sizes, reduction
   order, kernel family per matrix) is chosen at start, fixed for the server's lifetime, and pinned in
   `TONA_DETERMINISTIC=1` (or stored in the cache key). A value that only moves the schedule (slice sizes,
   draft width, probe intervals, memory margins) may change between passes. Existing proof that this works:
   `FA_SPL` chunks depend on the number of positions only, never on the pass width (`gpu/mega_op_fattn.h:25`).
2. Noise and foreign load: medians of several samples, hysteresis (`spec/cycle_gate.h:46` is the pattern), no fit
   from a pass that ran while `quiet_check` conditions failed.
3. Start time: a cache keyed by model + device + driver + build, written beside the checkpoints; a miss costs one
   calibration, a hit nothing.
4. The reference never gets worse: every new function defaults to today's value in `TONA_DETERMINISTIC=1` and on
   `hip-gfx1200` until an A/B (`scripts/ab.py`) shows it is not slower.

## Already adaptive (verified in the code)

| Mechanism | File:line | What it adapts | What stays fixed |
|---|---|---|---|
| `DraftCalib` | `spec/draft_calib.h:20`, used `server/draft.cpp:166` | Acceptance probability of each draft: sigmoid(omega logit q + beta_i), IRLS ridge fit over the last 256 observations, refit every 16 passes | Window 256, refit 16, ridge 1.0; the cost side (pass times) stays a table |
| `CycleGate` | `spec/cycle_gate.h:46` | Speculative vs plain cycle from measured tokens/ms, with hysteresis (0.98 / 1.05) and probes | `kWarm 6`, probe every 48 / 16 cycles, EMA 0.1 |
| `Generator::allocate` | `server/draft.cpp:222` | Greedy share of drafts across conversations by expected rate | Uses the fixed table `t_xpass_` |
| `CpuCost` / `TONA_CPU_ADAPT` | `backend/cpu_cost.h:19` | Cost of a CPU expert follows measured time, **upwards only** (`ratio_ >= 1`, `us() = base * max(1, ratio/2)`) | Base 60 us (measured on the 9600X; the reference CPU is now the 9950X); never goes below base |
| `kv_stepped` | `backend/kv_dynamic.h:19`, `gpu/mega_kv_dyn.cpp:205` | KV grows geometrically from 16K cells to max | Start 16K, factor 2; fine as is (growth is memory-only, no numerics) |
| RAM and VRAM governors | `backend/ram_governor.h`, `backend/vram_governor.h` | Release/grow by measured free memory with calm timers, doubling after repeats; first sample rebases the reserve | Thresholds are formulas of one reserve R (good), R itself is fixed (below) |
| Metal arena governor | `backend/metal/arena_govern.mm:162` | Calibrates the kernel-memory offset online after the first passes (at most 3 GB) | Window 10 s |
| `vm_threads` + stall guard | `backend/runtime_env.h:48`, `cpu/stall_guard.h:43` | Reduces expert threads after it measured a stall | 5/8 rule from one host |
| Chunk and group choice of the layered prefill | `gpu/prefill_entry.cpp:155` | Largest chunk and group that fit the borrowed slots | Start sizes 6144 / 32768 |

## Candidate tables

### Server / generator (shared, all backends)

| Parameter | File:line | Today | Best value depends on | Proposed | Prior art | Effect | Drift | Risk | Prio |
|---|---|---|---|---|---|---|---|---|---|
| Pass-time tables `t_pass_`, `t_mpass_`, `t_xpass_`, `t_drf_`, `t_step_`, `t_fill_` (width choice, `allocate`) | `server/generator.h:304`, backends fill via `PassCosts` (`backend/backend.h:127`) | One table per backend, measured at one depth, "fixed per backend so the width depends on the request alone" | Depth (attention), expert-cache hit rate, clocks, foreign load, other conversations | online: EMA of (width, depth bucket) -> ms from every real pass, prior = table; `idle`: batch sweep widths 1..8 | Cascade arXiv 2506.20675 (utility measured in short test phases, periodic decisions); SpecDec++ arXiv 2405.19715 (threshold policy); repo `CycleGate` already measures cycle rates | Unmeasured. Evidence of need: Metal table is for 512 tokens context (`backend/metal/backend.mm:52`), Mac costs differ 3x from the reference; CUDA tables are scaled by 1/bandwidth, not measured per card (`cuda/plan.h:202`, `cuda/nh_plan.h:239`) | Yes (depth, cache state, load) | Width changes tokens only if widths are not bit-identical; keep widths bit-identical (already required) and freeze in deterministic mode | P1 |
| `DRAFT_N` max 7 (3 deterministic), `N_SMALL` 3, `s.full` switch | `server/generator_env.h:14,19`, `server/draft.cpp:193` | Fixed; large block only after a fully accepted pass | Acceptance of the current text, drafter cost | formula: block size from the calibrated `p_i` and the cost table (the width loop at `draft.cpp:206` already does the cut; the upper size is the fixed part) | Cascade (K tested then set), SpecDec++ | Small: the cut by expected rate already removes waste; saving is the drafter work for unused drafts (8.8 vs 5.3 ms block, `draft.cpp:189` comment) | Yes (text type) | Low | P3 |
| Probe every 32nd pass at full width | `server/draft.cpp:206`, `:64` | Fixed interval | Variance of the calibration, how stale `beta` is | online: probe rate from the uncertainty of the fit (e.g. standard error of `beta_i` above a threshold) instead of a clock | Bandit-style exploration; Cascade periodic test phases | Unmeasured; small | Yes | Low | P3 |
| `CycleGate` constants | `spec/cycle_gate.h:46` | warm 6 / 3, probe 48 / 16, burst 4, hysteresis 0.98 / 1.05 | Noise of the two rates | keep (hysteresis is the noise control); probe interval could follow rate difference | Cascade | Unmeasured; gate costs 7 % decode at 2K on hip-gfx1200 when on (`backend/backend.h:132`) | Yes | Low | P3 |
| `pf_slice_` 4096 tokens, prefill yield 1000 ms | `server/generator.h:342`, `server/engine.cpp:314` | Slice by token count; yield window by time | Prefill speed at the current depth. Mac prefill falls 360 -> 120 tok/s from 15K to 64K (Mac session figure, unverified here): a slice is 11 s at 15K and 34 s at 64K, so decode of other conversations stalls 3x longer | formula/online: slice = time budget (e.g. 1 s .. 3 s) x measured prefill rate at this depth (EMA of previous slices); chunk stays a multiple of the kernel chunk | Sarathi-Serve arXiv 2403.02310 (stall-free chunked prefill, budget bounded by decode latency); Medha arXiv 2409.17264 (adaptive chunking from decode latency targets) | Unmeasured; bounds the stall of other agents. Single-conversation speed unchanged (slices only apply when `yield_` or `abort_` is set, `server/prefill.cpp:40`) | Yes (depth) | Low: schedule only, tokens identical | P1 |
| `pf_min_` 32 (prompts above go through prefill) | `server/generator.h:341` | Fixed | Ratio forward-pass time to prefill time per token (backend, depth) | formula: pf_min = fixed prefill setup / (t_pass(4)/4 - t_prefill_per_token), from the table or online | llama.cpp ubatch logic is fixed; none known | Unmeasured; CUDA uses 64 (`cuda/backend.cu:95`), a sign that the best value differs per backend | Mild | Low | P3 |
| Checkpoint break-even 1024 tokens (tail), 2048 (fork), tail <= 8192 | `server/prefill.cpp:136` | "1024 lost tokens (~0.8 s), stash 60-180 ms" hard-coded from the reference | Prefill rate (Mac 3x lower, depth-dependent), stash cost (measured every time), SSD speed | formula: make a checkpoint when lost_tokens / prefill_rate > k x measured_stash_ms; both inputs are already timed (`info.disk_ms`, prefill ms) | FrontierReplay arXiv 2611.26020 (exact prefix checkpoints for hybrid models); repo research/78-compaction.md | Unmeasured; on a slower prefill (Mac, CPU) the same threshold wastes stashes or misses cheap ones | Yes | Low | P2 |
| Stash slots 16, RAM 12 GB, disk 16 GB | `server/generator.h:336`, `backend/budget.h:62` | Fixed / clamp(min(left, limit/4), 1, 12) | Conversation sizes (KV bytes per token x length), free RAM | formula: slots = budget / mean stash size; a size-aware eviction (cost = bytes / recompute time saved) instead of plain LRU | llama.cpp slot save/restore PRs (papers-watch.tsv #29738); vLLM prefix-cache eviction | Unmeasured | Yes | Low | P3 |
| Preempt quantum 5000 ms, elastic grow calm 30 s | `backend/priority.h:41` | Three fixed profiles (work/balanced/tona) | User priority (a setting, not a hardware number) | keep as policy; the `calm` already doubles on repeats | | | | | keep |
| `TONA_SUFFIX_MIN` 8 | `server/generator.h:339` | Fixed | Text type; cost of a rejected history draft | online: per-conversation success rate of history drafts decides use | Prompt-lookup / suffix decoding papers (repo research) | Unmeasured | Yes | Low | P3 |

### AMD reference (`engine/gpu`)

| Parameter | File:line | Today | Best value depends on | Proposed | Prior art | Effect | Drift | Risk | Prio |
|---|---|---|---|---|---|---|---|---|---|
| `FA_SPL` / `kFattnSplits` 64, `FA_CH_MIN` 64 | `gpu/mega_op_fattn.h:28`, `gpu/arch/qwen35moe/kernel_set.h:11` | Fixed splits of the KV; chunk = ceil(cells/64) rounded | CUs (RDNA4: 32), batch x heads (waves), context length, partial buffer size | start: pick splits so `batch x kv_heads x splits` fills the CUs in whole waves (FlashAttention rule: smallest split whose wave efficiency >= 85 % of the best); numerics change, so fixed per server and in the cache key | FlashAttention `num_splits_heuristic` (flash_api.cpp: skip if blocks >= 0.8 SMs, efficiency waves/ceil(waves), smallest split within 85 % of best, max 128); FlashDecoding (Together blog, 2023); FlashInfer arXiv 2501.01005 (scheduler splits only long KV, fixed workspace for CUDA graphs) | Unmeasured. Issue #136 lists it. At short context 64 splits x tiny chunks may add reduction cost; at 256K chunks are 4096 positions | Not at run time | Changes rounding: must stay fixed, `reference never gets worse` -> A/B at 2K / 16K / 128K first | P2 |
| `TONA_MEGA_LANES_EXP` 8 | `gpu/mega_upload.cpp:90` | 8 lanes per row for expert groups ("3.55 -> 3.31 ms") | Row width, expert type, wave size, memory clock | start autotune cache (per model + device): try lanes 4/8/16 on the real tasks once | Triton `autotune` (cache keyed by shape, device, kernel); cuBLASLt algorithm search | Unmeasured beyond the one-time measurement in the comment; likely 0 on the reference (already tuned), gain on other AMD chips | Weakly | Lanes change reduction order: fixed per start and cache key | P3 |
| `TONA_MEGA_LANES_MAX` 32, `TONA_MEGA_TSPLIT` 64, `TONA_WIDE_ROWS` 4096, `TONA_PF_SPLIT_ROWS` 2048 | `gpu/mega_upload.cpp:91,191`, `gpu/mega_build_ops.cpp:47`, `gpu/prefill_split.h:17` | Kernel-switch thresholds in rows | CUs (waves available: the comment says "320 x 10240: 20 of 512") | formula: threshold from CUs: use the wide path when rows / rows_per_wave >= k x CUs | FlashAttention wave-efficiency rule | Unmeasured; matters for other RDNA sizes, not for gfx1200 | No | Numerics: per matrix, never per width (as today) | P3 |
| `TONA_PREFILL_CHUNK` 2048, `TONA_PF_LCHUNK` 6144, `TONA_PF_GROUP` 32768 | `gpu/mega_build_slots.cpp:36,38`, `gpu/prefill_entry.cpp:159` | Fixed starts; plan then halves to fit | VRAM left, model dims, GEMM efficiency curve (rows per tile), depth | start: chunk from a measured GEMM efficiency knee (time per token vs rows) and the free VRAM; the fit loop at `prefill_entry.cpp:165` already adapts downward | llama.cpp `-ub` default 512 fixed; vLLM `max_num_batched_tokens` fixed per model | Unmeasured; chunk changes rounding of prefill only if kernels are not chunk-invariant (check) | No | Medium | P2 |
| `TONA_VRAM_RESERVE_MB` 1024 (work 2048, tona 768) | `backend/priority.h:46`, `backend/vram_governor.h:14` | Fixed per priority | Desktop's actual use (compositor, browser), display on/off, resolution | online + idle: reserve = max(floor, peak foreign VRAM seen over a window + headroom) with hysteresis; governor thresholds follow R already | llama.cpp `--fit-target` default 1024 MiB (fixed, per device list) | Unmeasured. Larger reserve costs expert slots (speed), smaller risks the desktop (`gpu-hang-kills-desktop`: no tests without reserve) | Yes | High (desktop safety): only grow the reserve automatically, never shrink below the configured floor | P2 |
| `TONA_GTT_MARGIN_MB` 1024 | `gpu/gtt.cpp:32`, `gpu/gtt_budget.h:17` | Fixed | Sum of later allocations (stash, MTP rows), known at start | formula: margin = sum of planned later allocations + 256 MB | | Unmeasured; up to ~0.5 GB more pinned experts | No | Low | P3 |
| `TONA_VRAM_ELASTIC_MB` 1536, `TONA_VRAM_STEP_SLOTS` 4, governor `step_bytes` 400 MB, `calm_s` 30 / `calm_max_s` 600 | `gpu/mega_build_slots.cpp:102,105`, `backend/vram_governor.h:15` | Fixed | Size of one layer's slot, granule, how often the foreign load oscillates | formula: step = k x granule x layers; calm from observed oscillation period (the doubling rule is the start of it) | | Unmeasured (the file says "not measured on a loaded card yet") | Yes | Medium | P3 |
| `c_cpu_us_` base 60 us, `c_gd_us_` | `gpu/mega_build_bufs.cpp:280`, `backend/cpu_cost.h:19` | Base from 9600X at 6 threads; adaptive only upwards | CPU model, thread count, SIMD path | start: measure one expert FFN per thread count at start (a 20 ms probe), base = measured; online keeps the rise logic and also allows falling below base | | Unmeasured. Evidence: base is from a different CPU than the reference now has; floor at 1.0 means a faster CPU is never recognised, so the planner sends too many misses to the GPU | Yes (load) | Plan changes numbers? Expert placement is bit-identical per the file header; `TONA_CPU_ADAPT` already off in deterministic mode | P1 |
| `TONA_MEGA_YIELD_MS` 100, `FREEZE_US` 2000, `WAIT_CAP_MS` 5000, `BUDGET_MS` 1500 | `gpu/mega_build_bufs.cpp:160`, `gpu/mega_launch.cpp:82` | Waits pause the kernel after 100 ms | GPU safety (reset takes the desktop) | keep (safety); only the yield could be longer when idle, but gain is tiny | | | | | keep |
| `TONA_TIERS_*`: `MIN_PARTIAL_PIN_FRACTION` 0.7, `VRAM_SEED_WEIGHT` 0.2, `TIERED_CACHE_MIN_GB` 1.5, `CACHE_MIN_GB` 3.0 | `backend/expert_tiers.h:18,22`, `backend/budget.h:42,46` | Fixed from sweeps (3.0/1.5/0.5 GB) | RAM size, SSD speed, hit-rate curve of the model | formula from the measured hit-rate curve (`expert_tiers`) and SSD speed; today three sweep points | llama.cpp #29887 (merged expert cache), hit-rate figures in papers.md | Sweep showed 2-7 % decode between floors (`research/measurements/2026-11-15-expert-tiers.md`) | Mild | Medium (swap risk on Mac) | P3 |
| `vm_threads` 5/8 | `backend/runtime_env.h:48` | One host | Steal rate of the host | online: already reacts after a stall; make the reduction proportional to measured steal | | Evidence only from one VM | Yes | Low | P3 |
| Stall/yield safety constants | `backend/stall.h:19`, `cpu/stall_guard.h:43` | Fixed | Safety | keep | | | | | keep |

### CUDA (`engine/backend/cuda`)

| Parameter | File:line | Today | Best value depends on | Proposed | Prior art | Effect | Drift | Risk | Prio |
|---|---|---|---|---|---|---|---|---|---|
| `kAttnSplits` | `cuda/kernels/attn.h:15` (128 on main; `cuda/AGENTS.md:83` still says 64) | Fixed | SM count, batch, heads, context | Being made calibrated on `perf/cuda-attn-splits` by another worker: not duplicated. Same wave-efficiency rule as the AMD row | FlashAttention `num_splits_heuristic` | Other worker | No | Fix AGENTS.md text when it lands | listed |
| `cuda_pass_costs_*` | `cuda/plan.h:199`, `cuda/nh_plan.h:225` | Tables measured on one card (5060 Ti, 3090 Ti), other cards scaled by 448 / bandwidth, clamp 0.45..2 | Real bandwidth is not the only input: compute, L2, SM count | start: measure widths 1..8 once per device (about 1-2 s), cache per model + device; then `online` | See server table | Unmeasured; the 1/bandwidth scaling is a guess for any third card | Yes | Low (schedule only) | P1 (same item as server pass-cost fit) |
| `choose_prefill_chunk`: 2048 if usable VRAM >= 12 GB else 512 | `cuda/plan.h:160` | Two steps | VRAM left after weights, model dims | formula: chunk = largest multiple of 128 whose pool fits `usable - fixed`, cap by GEMM knee | | Unmeasured; a 11.9 GB card gets 512 (4x smaller), one step is a cliff | No | Medium: numerics only if prefill is not chunk-invariant | P2 |
| `kVramReserveBytes` 768 MB / 1024 MB with display | `cuda/plan.h:17,104` | Two fixed values from one failure (cuBLASLt lazy load at 512 MB) | CUDA graph count, cuBLASLt kernels loaded, display | start: measure graph + cuBLASLt footprint after warm-up (`cudaMemGetInfo` delta), reserve = footprint + margin | | Unmeasured | Mild | Safety: floor stays | P3 |
| `kHostHeadroom` 4.5 GB | `cuda/plan.h:228` | Fixed | RAM size, other processes | formula: fraction of RAM with a floor | llama.cpp `--fit-target` | Unmeasured | Yes | Medium | P3 |
| `TONA_CUDA_PREFILL_MIN` 64, `FILL_K` 2, `MTP_DYN` 8192, `kWindow` 1024, `kLtExpertCanonM` 512 | `cuda/backend.cu:95`, `cuda/offload.cu:44`, `cuda/mtp.cu:97`, `cuda/nh_draft.h:24`, `cuda/cublaslt.h:31` | Fixed | Offload link speed, model | start autotune cache for `FILL_K` and `PREFILL_MIN` (cheap sweeps); others keep | cuBLASLt heuristics; Triton autotune | Unmeasured | Weakly | `kLtExpertCanonM` decides which GEMM algorithm: numerics, fixed per server | P3 |
| Wait `TONA_CUDA_WAIT_MS` 100 | `cuda/plan.h:21` | Fixed | Watchdog presence | keep (safety) | | | | | keep |

### Metal (`engine/backend/metal`)

| Parameter | File:line | Today | Best value depends on | Proposed | Prior art | Effect | Drift | Risk | Prio |
|---|---|---|---|---|---|---|---|---|---|
| `PassCosts` tables (7 variants) | `metal/backend.mm:60` | One depth (512 tokens), one chip (M1 Max), 7 tables for kernel variants | Depth (attention), chip, memory pressure, thermal state | start: t(N, K, depth) calibrated at start, being built on `mac/depth-cost` (not touched here); then `online` EMA correction per (width, depth bucket); `idle`: re-sweep when thermal state changes | See server table; Cascade | Unmeasured. Verified: all tables are at 512 tokens context; every extra token adds ~16 ms here vs ~6 on the reference, so width choice is sensitive | Yes (thermal, depth) | Low | P1 |
| Kernel switch `nb >= 4 && rows >= 2048` (`use_mma`), `rows < 2048` K-split | `metal/pass.mm:247,228` | Fixed | Chip (GPU cores, simdgroup matrix throughput), quant type, row count | start autotune cache: time the two kernels per (type, rows) class once; the K-split rule already depends on the matrix only, never on `nb` (bit identity); `use_mma` depends on `nb`, so both kernels must stay bit-equal (check, test exists?) | Triton autotune; MLX / llama.cpp Metal kernel selection by shape and device family (`mul_mv_ext` chunks) | Unmeasured; Mac M2..M5 have different matrix units | No | Medium: numerics if kernels differ | P2 |
| `GEMMQ_T128_MIN` 96 | not found on `origin/main` (likely only on a Mac branch) | Reported fixed | Chip | Same autotune cache as above | | Unverified | | | P2 (with the row above) |
| `ATTN_PART` 128, `ATTN_PARTS` 32 | `metal/kernels/params.h:21` | Fixed; max cells 4096 | Cells per query (top-k list length), cores | start: parts so that `heads x parts` fills the GPU cores in whole waves; sum order changes: fixed per server | FlashDecoding, FlashAttention heuristic | Unmeasured. Comment: 24 threadgroups serial over 2051 cells took 26 of 66 ms (`pass_layers.mm:130`): the fix was the split, the count 128 was chosen once | No | Numerics fixed per server; needs `ATTN_MAX_CELLS` >= top-k | P2 |
| `ATTN_SLICE` 512 tokens per dispatch | `metal/pass.h:47` | Fixed; keeps command buffers < 0.5 s | Time per token at the depth of the chunk, chip | online: slice = 0.25 s / measured s per token of the previous slice, bounded; safety: shrink immediately when a buffer exceeds 0.4 s | Sarathi-Serve (time bound), Metal watchdog rule in `metal/AGENTS.md` | Unmeasured; larger slices at shallow depth save dispatch gaps (0.1-0.3 s idle after long buffers is the reason for the limit) | Yes | Low: slicing is bit-identical | P2 |
| `TONA_PREFILL_CHUNK` 2048 (cap 4096) | `metal/backend.mm:39` | "190 tok/s vs 135 at 512, 0.9 GB more scratch" | Free memory, depth, chip | start: chunk from free memory and a short throughput probe; Mac prefill drops with depth (360 -> 120 tok/s from 15K to 64K per Mac session) so a larger chunk at depth may amortize, unmeasured | | Unmeasured | Yes (depth) | Memory pressure on 16 GB Macs | P2 |
| `GTT`-like margins on Mac: `RAM_SLACK_GB` 0.5, `TIERED_CACHE_MIN_GB` 1.5, arena reserve | `backend/budget.h:42,46`, `metal/arena_govern.mm:94` | Fixed; the arena governor already calibrates kernel memory online | Total RAM, compressor behaviour | idle: extend the online calibration of the arena governor to the floor itself | | Unmeasured | Yes | High on small Macs (swap): grow-only | P3 |
| `MTP_PART` 512, `MV_BMAX` 4, `kKeepaliveMs` 500, `WINDOW_S` 10 | `metal/pass.h:100,20`, `metal/device.mm:98`, `metal/arena.h:232` | Fixed | Chip, power state | `MTP_PART` as `ATTN_PART`; keepalive: idle recalibration of the interval (shorter than the GPU's clock-down time); rest keep | Mac session figures | Unmeasured | Yes (power) | Low | P3 |
| `STOP_LIMIT_S` 10, watchdog 5 s / 0.5 s buffer rule | `metal/stop_wait.h:25`, `metal/AGENTS.md` | Fixed | OS | keep (safety) | | | | | keep |

### CPU backend and CPU kernels (`engine/cpu`)

| Parameter | File:line | Today | Best value depends on | Proposed | Prior art | Effect | Drift | Risk | Prio |
|---|---|---|---|---|---|---|---|---|---|
| `kChunk` 16 rows per work chunk | `cpu/experts_internal.h:15` | Fixed | Threads, row length, L2 | start: choose from threads and rows (`rows / (threads x 4)` clamp); work distribution only, bit-identical | OpenMP dynamic schedule chunk heuristics | Unmeasured; load balance at 24 threads with few rows | Weakly | Low (summation order per row unchanged) | P3 |
| `expert_threads()` (physical cores) | `cpu/experts_dispatch.cpp:79`, `backend/runtime_env.h:48` | Full count, reduced after stall | Foreign CPU load, SMT, CCDs | idle + online: thread count from measured expert speed per count when machine is quiet; hysteresis; combine with `adaptive-spin` branch work (`feat/adaptive-spin`, not touched) | | Unmeasured | Yes | Schedule only | P3 |
| Stall guard `kSlowMs` 5, `kWindowMs` 250, `kStealFloor` 1 % | `cpu/stall_guard.h:43` | Fixed | Safety | keep | | | | | keep |

### Installer (`installer/`)

| Parameter | File:line | Today | Best value depends on | Proposed | Prior art | Effect | Drift | Risk | Prio |
|---|---|---|---|---|---|---|---|---|---|
| Prefill rate: anchor x CU ratio | `installer/core/speed.cpp:59` | One anchor rate at one depth, scaled by GPU units only; no depth term | Depth (Mac falls 3x from 15K to 64K), memory bandwidth for the dense part | formula: prefill s/token = a + b x depth with two or three anchors per backend (Bolt already has 3.5K / 16K / 64K decode anchors 20.9 / 18.3 / 12.9 per Mac session); interpolate in depth | | Unmeasured; the decode side already adds KV traffic per position (`seconds_per_pass`, `kv_bytes_per_pos`), prefill does not | No | Low | P1 |
| Decode anchor at one depth (`context_tokens`) | `installer/core/speed.cpp:54`, `installer/modules/*.cpp` | One decode rate at one depth, scaled by the byte model | Depth | Already a function through `kv_bytes_per_pos`; verify the KV term against the 3-anchor Bolt data (does the byte model reproduce 20.9 / 18.3 / 12.9?) | | Unmeasured check | No | Low | P2 |
| `hit_rate` curve | `installer/core/speed.cpp:18` | Piecewise linear through 0 / 0.85 / 0.94 / 1 at 0, 1/3, 2/3, 1 (one external issue) | Model routing skew | formula from our own measured per-model hit curves (the engine records expert profiles) | llama.cpp #29887 | Unmeasured | No | Low | P3 |
| `kSameClass` 0.15, `kOtherClass` 0.30, `kPerUnknown` 0.15, `kMaxWidth` 0.6, `kPrefillExtra` 0.10 | `installer/core/speed.cpp:11` | Fixed widths of the range | Spread of measured vs estimated | start: widths from the residuals of the estimate against all measurements in `BENCHMARKS.md` (fit once offline, store the numbers) | | Unmeasured | No | Low | P3 |
| `decode_factor` / `prefill_factor` (UNPINNED) | `installer/modules/hip_gfx1200.cpp:217` | Fixed factors | Measured engine behaviour | keep (they are the measured behaviour); re-derive with the table above | | | | | keep |

## Idle recalibration

Proposal: a background job runs only when `Engine` has no request, no queued warm-up and the machine is quiet
(`quiet_check` conditions, GPU free, no desktop activity as the existing governors measure it). It re-measures a small
number of values and updates them under hysteresis. Prior art: Cascade (arXiv 2506.20675) measures utility in short
test phases and decides periodically because utility has iteration-level locality; Triton and cuBLASLt keep an
autotune cache and re-tune on a shape or device change; `CycleGate` and `CpuCost` here already probe the unused
mode now and then. We found no engine that re-tunes in idle time; this part is our own design.

Constraints:

- Abort on any request, warm-up, desktop activity or foreign load; a probe is at most 100 ms of GPU work and never
  holds a blocking HIP call while the megakernel waits (GPU safety rule in AGENTS.md).
- A value that changes numerics (split counts, parts, lanes, kernel family) is **never** changed by idle
  recalibration while a conversation is live; it may be re-selected only when no conversation holds state, and it is
  frozen in `TONA_DETERMINISTIC=1`. Everything in the "schedule only" class may change between passes.
- Update only when the new value beats the old by a margin on at least two consecutive idle rounds (hysteresis), and
  write it to the autotune cache with the driver, clock and build in the key.
- Log every change (value, old, new, reason) so a regression is traceable to a recalibration.

Which candidates drift and so gain from idle recalibration:

| Candidate | Drifts with | Idle recalibration useful | Why / why not |
|---|---|---|---|
| Pass-time tables (all backends) | Clocks, thermal state, foreign load, depth, cache state | Yes (best fit) | A width sweep 1..8 costs about 8 passes; no numerics involved |
| `CpuCost` base | CPU load, frequency, thread count | Yes | One expert-FFN probe, schedule only |
| Prefill rate per depth (for slices, checkpoints, `pf_min_`) | Depth, clocks | Yes | One synthetic chunk at a few depths; or free from real slices (online) |
| `ATTN_SLICE` / slice budget | Thermal state, chip | Yes, online is enough | Real slices give the timing for free |
| VRAM reserve | Desktop's memory use | Online (peak foreign use) rather than idle | Needs the desktop's own load, not a probe |
| Expert thread count | Foreign CPU load | Yes | Quiet-machine sweep of 3 counts |
| Metal keepalive interval | Power state | Yes | Measure the clock-down delay once per power state |
| Kernel switches, lanes, splits, parts | Device, driver (not run time) | No: start + cache only | Numerics; the result does not drift within a session; re-tune on a driver change (cache key) |
| Installer anchors | Nothing | No | Offline |
| Safety constants (yield, watchdog, stall) | | No | Must stay fixed |

## Starting points from the Mac session: verified?

| Claim | Result |
|---|---|
| Metal `PassCosts` tables at one depth | Verified: `metal/backend.mm:52-67`, 512 tokens context, M1 Max, Coder DM variants |
| Kernel switch `nb >= 4 && rows >= 2048` | Verified: `metal/pass.mm:247`; `rows < 2048` K-split at `:228` (matrix-only, bit-identical across widths by design) |
| `GEMMQ_T128_MIN = 96` | Not on `origin/main` (grep over `engine/backend/metal`); unverified |
| `ATTN_PART = 128` | Verified: `metal/kernels/params.h:21`; `ATTN_PARTS = 32` caps cells at 4096 |
| Prefill slice 4096 / chunk 2048 by token count | Verified: `server/generator.h:342` (slice, shared by all backends), `metal/backend.mm:39` (chunk, default 2048). The 360 -> 120 tok/s figures are the Mac session's, not re-checked |
| `N_SMALL`, `DRAFT_N` 7, probe every 32 | Verified: `server/generator_env.h:14,19`, `server/draft.cpp:206`. `DRAFT_N` is 3 in deterministic mode |
| Installer anchors at one depth | Verified for decode (`context_tokens`), prefill has no depth term; Bolt's three anchors not checked here |
| `GTT_MARGIN` 1024 MB, 1.5 GB floor | Verified: `gpu/gtt.cpp:32`, `backend/budget.h:46` (floor is `TIERED_CACHE_MIN_GB`) |
| #136 list (FA_SPL 64, LANES_EXP 8, RESERVE 1024, PREFILL_CHUNK 2048, PF_LCHUNK 6144) | All verified above. "nemotron cost table": `gpu/arch/nemotron_h/program.cpp:61` (`dflash_drf = 11.5`), CUDA tables in `cuda/nh_plan.h:225` |

## Ranked top list

1. **One pass-cost model for all backends: start calibration t(N, depth) plus online fit.** Replaces the per-backend
   tables (`generator.h:304`, Metal 7 tables, CUDA bandwidth scaling). Issue: "perf(server): fit pass costs per width and depth at start and online".
   Idle width sweep as recalibration. P1; builds on `mac/depth-cost`.
2. **Prefill slice by time budget at the measured prefill rate and depth.** Issue: "perf(server): size prefill slices
   by time, not token count (long-context stall of other agents)". P1, schedule only.
3. **`CpuCost` base measured at start and allowed to fall below base.** Issue: "fix(backend): calibrate the CPU expert
   cost at start (base is from the 9600X, floor at 1.0)". P1.
4. **Installer prefill estimate with a depth term, check the decode byte model against the three Bolt anchors.**
   Issue: "feat(installer): depth-dependent prefill estimate". P1.
5. **Autotune cache for numerics-relevant kernel parameters** (AMD `FA_SPL`, lanes, thresholds; Metal `ATTN_PART`,
   `use_mma` switch, `GEMMQ_T128_MIN`; CUDA splits via the other worker), keyed by model + device + driver + build,
   frozen per server. Issue: "perf(backend): autotune cache for split counts and kernel switches". P2; each entry
   needs its A/B and its bit-identity check.
6. **Checkpoint break-even from measured prefill rate and stash cost** (`prefill.cpp:136`). Issue:
   "perf(server): decide intermediate checkpoints by measured rates". P2.
7. **Prefill chunk from free memory and the GEMM efficiency knee** (CUDA 12 GB step, Metal 2048, AMD 2048/6144).
   Issue: "perf(backend): derive the prefill chunk from memory and a throughput probe". P2.
8. **Metal `ATTN_SLICE` from measured buffer time (safety-bounded).** Issue: "perf(metal): size attention slices by
   buffer time". P2.
9. **VRAM reserve that grows with measured foreign use (grow-only), governor steps as formulas.** Issue:
   "feat(backend): adaptive VRAM reserve from observed desktop use". P2, desktop safety first.
10. **Idle recalibration framework** (idle detector, abort rules, hysteresis, cache writes, log) used by 1, 3 and the
    thread count. Issue: "feat(server): idle recalibration of schedule-only parameters". P2; build after 1 and 3 so it
    has users.

Not proposed: the safety and debug constants marked keep (watchdog, yield, stall, grace and timeout values, test
switches), the preemption profiles (user policy), and `kv_stepped` (already a function; growth is memory only).

## Sources

- FlashAttention `num_splits_heuristic`: Dao-AILab/flash-attention `csrc/flash_attn/flash_api.cpp` (read; merged code).
- Sarathi-Serve, [arXiv 2403.02310](https://arxiv.org/abs/2403.02310) (abstract: chunked prefills, stall-free schedules; budget method not in the abstract, not read further).
- Medha, [arXiv 2409.17264](https://arxiv.org/abs/2409.17264) (mentions adaptive chunking; mechanism not read).
- SpecDec++, [arXiv 2405.19715](https://arxiv.org/abs/2405.19715) (threshold stop on predicted acceptance).
- TETRIS, [arXiv 2502.15197](https://arxiv.org/abs/2502.15197) (batch draft selection).
- Cascade, [arXiv 2506.20675](https://arxiv.org/abs/2506.20675) (utility measured in test phases, periodic decisions, MoE).
- FlashInfer, [arXiv 2501.01005](https://arxiv.org/abs/2501.01005) (load-balanced scheduler, CUDA-graph-compatible).
- llama.cpp `--fit` / `--fit-target` (default margin 1024 MiB, per-device list): llama.cpp `tools/fit-params` README and discussion 18049.
- vLLM: chunk size is indirect through `max_num_batched_tokens` (fixed per deployment); no adaptive-chunk PR found.
- Repo: `research/papers.md` (FrontierReplay, expert cache entries), `research/papers-watch.tsv`.
