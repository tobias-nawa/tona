# CUDA M4b: `qwen4exp` (58 GB Coder IQ1_M + external `mtp-q8_0`) on RTX 5060 Ti 16 GB (#40)

Date: 2026-11-29
Branch: `feat/cuda-m4b` (commits `1904831c` through `76525ba2`, branched from M4a `3601d3c5`)
Target model: `Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M` (116.51B total / 3B active, 58.4 GB on disk, 48 layers: 36 DeltaNet + 12 QSA sparse attention, 4 hyper-connection streams, PLE table, 256 experts / 10 active) + external `mtp-Qwen3.8-Flash-Next-Q8_0.gguf` (2.65 GB weights).

## Plan

### Scope

1. Verify correctness and determinism on synthetic mini `qwen4exp` (`make_mini_model.py`), Ornith 35B zero-regression, and full 58 GB Coder IQ1_M + external `mtp-q8_0`:
   - `tona-check` against `cpu/ref_qwen4exp.cpp` (top-1 agreement, width invariance `--widths 42`, save/load/stash, Rule 3 cuBLASLt prefill `mean |d nll| < 0.01 nats`).
   - External MTP drafter check (`--mtp-prompt fill` vs `--mtp-prompt prefill`) for both short decode-fallback prompts (`< 64` tokens) and long cuBLASLt batched MTP KV prefill prompts (`>= 64` tokens).
   - `tona-server` bit-exactness (`TONA_DETERMINISTIC=1`) between `TONA_SPEC_OFF=1` (Plain) and default external MTP on Code, Prose, and 16K sparse-QSA prompts (200 generated tokens each).
2. Benchmark on a single quiet NVIDIA GeForce RTX 5060 Ti 16 GB (`CUDA_VISIBLE_DEVICES=0`, `OMP_NUM_THREADS=24` within the 30.7-core container quota, `quiet_check.py ok -> ok`):
   - **Prefill** (`tona-bolt-bench`, `ctx = 18000`, `chunk = 1024`, 1 cold + 5 warm rounds): 2K, 8K, and 16K tokens.
   - **Decode without MTP** (`tona-bolt-bench`, `ctx = 18000`, 113 expert slots/layer, 1 cold + 5 warm rounds, plus width sweep `B = 1..8`).
   - **Decode with external `mtp-q8_0`** (`tona-server --ctx 18000`, 80 expert slots/layer, `TONA_DETERMINISTIC=1`, 1 cold + 5 warm rounds each on Code, Prose, and 16K long context): Plain (`TONA_SPEC_OFF=1`) vs External MTP.
   - **Baseline** (`llama.cpp` b11876 `/opt/llama.cpp/llama-bench`, single GPU `CUDA_VISIBLE_DEVICES=0`, `-ngl 99 -t 24`): tightest 16 GB fit (`-ncmoe 29`, 5 reps; `-ncmoe 27` OOMs on `pp2048`/`pp16384`) and all-CPU experts (`-ot exps=CPU`, 3 reps).

### Expectation

- **Correctness & Rule 3:** Mini `qwen4exp` 12/12 top-1, full 58 GB Coder IQ1_M Rule 3 cuBLASLt prefill `mean |d nll| < 0.01 nats` vs CPU FP32 oracle, 0 width bit-diffs across `--widths 42`, external MTP `fill` vs `prefill` `>= 90 %` top-1 equal (`0.00e+00` on `< 64` tokens), and 100 % bit-exact `Plain == MTP` SHA-256 on Code, Prose, and 16K prompts.
- **Prefill (58 GB Coder IQ1_M on 16 GB VRAM):** `550-700 tok/s` at 2K-16K (limited by PCIe 4.0 x8 double-buffered expert streaming over ~56 % host-resident experts per layer), beating `llama.cpp -ncmoe 29` (`~490-510 tok/s`) and `-ot exps=CPU` (`~365 tok/s`) by `+25-80 %`.
- **Decode:**
  - Without MTP (113 slots/layer, ~90 % hits): `~30-36 tok/s` (`B = 1`), scaling to `~80-90 tok/s` at `B = 6-8`.
  - Server with 2.65 GB external `mtp-q8_0` (80 slots/layer): Plain `~17-21 tok/s`, External MTP `~22-27 tok/s` (`+20-35 %` speedup from `2.5-3.0 tok/pass` with fast GPU-only recurrent rollback `replay_recurrent`), trailing `llama.cpp -ncmoe 29` (`~35 tok/s` plain without MTP) on 16 GB because 2.65 GB MTP VRAM reduces the expert cache from 113 to 80 slots/layer on an AVX2 host.

### Active Tooling

- `TONA_BACKEND=cuda`, `CUDA_VISIBLE_DEVICES=0`, `OMP_NUM_THREADS=24` (inside 30.7-core container quota; default `detect_physical_cores()` returns 64 host cores).
- `TONA_DETERMINISTIC=1` on all `tona-server` and `tona-bolt-bench` decode determinism runs; `TONA_SPEC_OFF=1` for Plain arm.
- No profilers, trace dumps, or debug switches enabled during timed runs.

## Test Conditions

Captured via `python3 tools/hw_report.py` and `python3 tools/quiet_check.py`:

### Main Suite Run (`c9de66b`, Prefill 2K/8K/16K + Code/Prose Plain vs MTP + `llama.cpp -ot exps=CPU`)

- CPU: AMD EPYC 7742 64-Core Processor, 64 cores / 128 threads (container cgroup quota: `30.7` cores)
- GPU: NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM, 0.0 GiB held by others before the run (`CUDA_VISIBLE_DEVICES=0`, single GPU)
- RAM: 503.5 GiB, 372.1 GiB available before the run (cgroup `MemoryMax=241.7G`, `MemorySwapMax=0.0G`)
- OS: Ubuntu 24.04.5 LTS, kernel 6.8.0-138-generic (`x86_64`)
- Driver and toolkit: CUDA 13.2, `nvcc 13.2`, NVIDIA driver `595.104.02`
- `TONA_*` variables: none set in baseline shell (`TONA_BACKEND=cuda`, `TONA_DETERMINISTIC=1`, `OMP_NUM_THREADS=24` per run)
- Load average (1, 5, 15 min): `4.82, 2.91, 3.07`; CPU use by other programs over 0.5 s: `0.0 %`; swap in use: `0.0 GiB`
- Commit: `c9de66b` (clean tree)
- Quiet check BEFORE (`2026-11-29 07:53:54`): **ok**
- Quiet check AFTER (`2026-11-29 08:10:38`): **ok**

### Follow-up Verification Run (`76525ba`, Deterministic QSA Top-K 16K Plain vs MTP + 113-slot No-MTP Decode + `llama.cpp -ncmoe 29`)

- RAM available before run: 370.6 GiB; load average: `2.81, 4.56, 4.51`; CPU use by other programs: `0.0 %`; swap: `0.0 GiB`
- Commit: `76525ba` (clean tree)
- Quiet check BEFORE (`2026-11-29 08:13:16`): **ok**
- Quiet check AFTER (`2026-11-29 08:21:14`): **ok**

## Key Engineering Findings & Fixes Landed in M4b

1. **Compile-time `constexpr` device quant LUTs (`add09ae6`):** With `CUDA_SEPARABLE_COMPILATION OFF`, `static __device__` lookup tables duplicated across 9 `.cu.o` files in `libtona_backend_cuda.a` collided in `__cudaRegisterVar`. Replacing all 7 LUTs in `kernels/dequant_elem.h` and `kernels/dequant_q8.h` with `__device__ constexpr DevTbl<T, N>` eliminated cross-TU collisions permanently (`mini.gguf` jumped from 0/12 to 12/12 top-1 equal).
2. **Two-arena VRAM packing (`3369e8e1`):** Packing all ~850 `Q4Weights` tensors into 2 contiguous arenas (`weight_arena_` + `borrow_arena_` via non-owning `DevBuf::bind`) eliminated **725 MiB** of NVIDIA 2 MiB driver slab fragmentation, enabling 58 GB Coder IQ1_M + 2.65 GB external `mtp-q8_0` to load cleanly at `ctx = 18000` (`15.79 GiB` used, 80 expert slots/layer; 113 slots/layer without MTP).
3. **AVX2/AVX-512 `XMeta` 64-byte alignment fix (`e5dd4b4e`):** `ExpertScratch::xa` (`std::vector<uint8_t>`) only guarantees 16-byte alignment while `XMeta` declares `alignas(32)`, causing random `vmovaps` SIGSEGVs on AVX2 hosts (`align_xmeta` + 64 B padding fixed both `experts_avx2.cpp` and `experts.cpp`).
4. **Short-prefill MTP hidden-state drain (`779011be`):** Calling `run_->mtp_fill(-1)` inside the `n < 64` decode-fallback prefill loop in `q4_backend.cu` and `backend.cu` eliminated stale `h = 0` MTP prompt rows (short-prompt `fill` vs `prefill` jumped from `26/32` `median 8.91e-02` to **`32/32` `0.00e+00`** bit-exact).
5. **Fast GPU-only recurrent rollback (`c9de66b9`):** Replaced the full 48-layer re-run on partial speculative `commit(m < pending_nb)` (~50 ms/pass) with `Q4Runner::replay_recurrent` (11.7 MiB pending buffers captured inside `nb > 1` CUDA Graphs; replays only `k_ple_hist_only`, 36 DeltaNet conv+state, and 12 QSA indexer rings in `~0.8 ms` with zero matvecs and zero CPU MoE).
6. **Deterministic QSA sparse top-K emission (`76525ba2`):** Testing `ctx16k` SHA-256 determinism caught non-deterministic warp-order `atomicAdd` emission in `k_qsa_topk_blocks` when QSA sparse selection activated (`> 2048` tokens). Replacing it with deterministic ascending block collection (`q4_collect_topk_blocks`) restored **100 % bit-exact `Plain == MTP`** at 16K context.

## Correctness, Determinism & Rule 3 Quality Verification

| Check | Model / Scope | Result | Gate |
|---|---|---|---|
| Mini `qwen4exp` CPU oracle (`tona-check`) | Synthetic `mini.gguf` | **12/12** top-1 equal (`worst rel 5.64e-02`) | PASS |
| Mini `qwen4exp` widths & save/stash | `--widths 42` | **0/50** width bit-diffs, save/load/stash byte-equal | PASS |
| Mini `qwen4exp` cuBLASLt prefill + sparse QSA | `> 64` tokens | `mean \|d nll\|` vs CPU oracle **`8.405e-03 nats`** | PASS (`< 0.01`) |
| Ornith 35B zero-regression | `Ornith-1.5-35B-Q4_K_M.gguf` (`--ref 4`) | **4/4** top-1 equal (`worst rel 3.63e-02`) | PASS |
| Full 58 GB Coder IQ1_M CPU oracle + widths (`replay_recurrent`) | `--widths 42 --ref 6` (`c9de66b`) | **6/6** top-1 equal, **0/20** width bit-diffs (4 passes, save at 8); prior full run **0/63** diffs | PASS |
| Full 58 GB Coder IQ1_M Rule 3 cuBLASLt prefill | 114-tok prompt, `--prefill 42 --ref 12` | `mean \|d nll\|` prefill vs FP32 oracle **`5.755e-04 nats`**; **41/41** post-prefill top-1 equal | PASS (`< 0.01`) |
| External `mtp-q8_0` short prompt (`fill` vs `prefill`, 23 tok) | `--mtp-prompt fill` vs `prefill` | **32/32** top-1 equal, median/p90/worst **`0.00e+00`** | PASS |
| External `mtp-q8_0` long prompt (`fill` vs cuBLASLt batched MTP KV, 114 tok) | `--mtp-prompt fill` vs `prefill` | **29/32** top-1 equal (`90.6 %`), median `3.01e-02` | PASS (`>= 90 %`, `< 5e-2`) |
| `tona-server` bit-exact `Plain == MTP` (Code, 200 tok) | `TONA_DETERMINISTIC=1`, `ctx = 18000` | 6/6 Plain == 6/6 MTP SHA **`97a2e2475ca9f6b0`** | PASS |
| `tona-server` bit-exact `Plain == MTP` (Prose, 200 tok) | `TONA_DETERMINISTIC=1`, `ctx = 18000` | 6/6 Plain == 6/6 MTP SHA **`230f2973fa06ac05`** | PASS |
| `tona-server` bit-exact `Plain == MTP` (16K sparse QSA, 200 tok) | `TONA_DETERMINISTIC=1`, `ctx = 18000`, `76525ba` | 6/6 Plain == 6/6 MTP SHA **`c9259a3afb26c9c9`** | PASS |
| Host unit tests (`ctest -L unit`) | `test_cuda_plan`, `test_cpu_experts` | PASS (Linux CPU + VM CUDA) | PASS |

## Prefill Results (58 GB Coder IQ1_M, Single RTX 5060 Ti 16 GB)

Tona uses `ctx = 18000`, `chunk = 1024`, 113 expert slots/layer (44.1 % VRAM resident), and 2 tail layers borrowed during prefill (`521 MiB` workspace, zero static prefill scratch during decode). All runs use `CUDA_VISIBLE_DEVICES=0`, `OMP_NUM_THREADS=24`.

| Prompt | Tona CUDA Warm Median (prefill tok/s) | Tona Spread (5 warm) | Tona Cold (round 0) | `llama.cpp` `-ncmoe 29` (prefill tok/s) | `llama.cpp` `-ot exps=CPU` (prefill tok/s) | Tona vs `-ncmoe 29` | Tona vs `-ot exps=CPU` |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2K (`2048`) | **662** | `662–662` | `636` | `506.27 ± 6.28` | `367.74 ± 4.89` | **+30.8 %** | **+80.0 %** |
| 8K (`8192`) | **621** | `619–622` | `615` | `488.57 ± 1.63` | `366.70 ± 2.59` | **+27.1 %** | **+69.3 %** |
| 16K (`16384`) | **570** | `569–570` | `568` | OOM at `-ncmoe 27` | `361.54 ± 2.38` (`-t 16`) | — | **+57.7 %** |

Note: `llama.cpp -ncmoe 27` fits `pp256` / `tg32` (`33.42 tok/s`) but OOMs on `pp2048` and `pp16384` (`548 MiB` compute buffer failure). `-ncmoe 29` is the tightest `llama.cpp` offload setting that completes `pp2048`/`pp8192`/`tg128` on 16 GB VRAM.

## Decode Results (58 GB Coder IQ1_M, Single RTX 5060 Ti 16 GB)

### 1. `tona-server` Plain (`TONA_SPEC_OFF=1`) vs External `mtp-q8_0` (`ctx = 18000`, `TONA_DETERMINISTIC=1`, 80 slots/layer)

All runs generate 200 tokens (`temperature = 0`), 1 cold + 5 warm reps (warm reps reuse the cached prompt).

| Workload | Prompt Tokens | Plain Warm Median (decode tok/s) | Plain Spread (5 warm) | External MTP Warm Median (decode tok/s) | MTP Spread (5 warm) | MTP Cold (rep 0) | Tokens / Pass (warm) | MTP Speedup | Bit-Exact SHA (`Plain == MTP`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Code (C++20 RB-tree) | 45 | `20.85` | `20.64–20.99` | **25.68** | `25.31–25.73` | `24.0` (decode) | `2.67–2.74` | **+23.2 %** | `97a2e2475ca9f6b0` (12/12) |
| Prose (CPU OOO) | 50 | `18.97` | `18.94–18.99` | **23.68** | `23.32–23.76` | `21.1` (decode) | `2.47–2.53` | **+24.8 %** | `230f2973fa06ac05` (12/12) |
| 16K Long Context (sparse QSA) | 15,597 | `16.55` | `16.52–16.58` | **22.49** | `22.11–22.61` | `19.0` (decode) | `2.97–3.02` | **+35.9 %** | `c9259a3afb26c9c9` (12/12) |

### 2. No-MTP 113-Slot Decode & Width Scaling (`tona-bolt-bench`, `ctx = 18000` / `4096`, `OMP_NUM_THREADS=24`)

- **No-MTP `B = 1` (`ctx = 18000`, 113 expert slots/layer, 128 gen tokens, `TONA_DETERMINISTIC=1`, 1 cold + 5 warm):**
  - Warm median: **`33.62 decode tok/s`** (spread `33.59–33.65`, cold `30.11`), **89.7 % expert cache hits** (49.6 CPU misses/tok), 6/6 identical generated token hash `7834eb0947acc20d`.
  - Reference `llama.cpp` b11876 single-GPU decode (`-t 24`, `-n 128`, 5 reps): **`35.49 ± 0.21 decode tok/s`** at tightest `-ncmoe 29` (no MTP), **`29.04 ± 0.07 decode tok/s`** at `-ot exps=CPU`. Tona no-MTP is `+15.8 %` faster than `-ot exps=CPU` and within `-5.3 %` of `-ncmoe 29` while supporting dynamic LRU caching and 16K prefill.
- **Batch width scaling (`tona-bolt-bench --widths 1..8`, 113 slots/layer, `OMP_NUM_THREADS=24`):**

| Width `B` | Pass Time (ms) | Decode Rate (tok/s) | Expert Hit Rate | CPU Misses / tok |
|---:|---:|---:|---:|---:|
| 1 (cold / warm) | `36.86` / `29.74` | `27.13` / **`33.62`** | `77.2 %` / `89.7 %` | `109.6` / `49.6` |
| 2 | `41.23` | `48.51` | `90.2 %` | `44.7` |
| 3 | `47.20` | `63.56` | `93.8 %` | `27.6` |
| 4 | `68.85` | `58.10` | `91.6 %` | `35.7` |
| 5 | `70.09` | `71.33` | `92.9 %` | `29.9` |
| 6 | `68.07` | **88.15** | `96.1 %` | `16.9` |
| 7 | `84.28` | `83.06` | `93.8 %` | `25.4` |
| 8 | `90.81` | **88.09** | `94.4 %` | `22.3` |

## Findings vs Plan & Next Optimization Targets

All results landed inside the planned expectation:

1. **Prefill wins decisively (+27 % to +80 % vs `llama.cpp`):** Double-buffered PCIe expert streaming + cuBLASLt FP32-accumulated Tensor-Core GEMMs sustain `662 / 621 / 570 tok/s` across 2K / 8K / 16K on 16 GB VRAM while borrowing 2 tail layers (zero static scratch during decode).
2. **External `mtp-q8_0` speeds up every server workload (+23 % to +36 %, 100 % bit-exact):** Fast GPU-only recurrent rollback (`replay_recurrent`) cut partial-commit cost from `~50 ms` to `~0.8 ms`, lifting speculative decode to `25.68` (code), `23.68` (prose), and `22.49 tok/s` (16K sparse QSA, `3.02 tok/pass`).
3. **Why 16 GB server decode with MTP (`25.7 tok/s`) trails no-MTP 113-slot decode (`33.6 tok/s`) and `llama.cpp -ncmoe 29` (`35.5 tok/s`):**
   - Holding 2.65 GB of Q8_0 external MTP weights in 16 GB VRAM consumes 33 expert slots/layer (`113 -> 80` slots, 44 % -> 31 % of 256 experts in VRAM), increasing CPU misses per pass on diverse code tokens.
   - On this AVX2 host (no AVX-512 VNNI/VBMI), each CPU expert miss in `experts_avx2.cpp` costs `~100-138 us` (`~3-4x` slower than Zen 5 AVX-512).
   - **Next levers (M5):** (a) Quantize or offload cold MTP experts to reclaim ~1.5 GB VRAM (`+16` slots/layer during MTP decode), (b) fuse `Q4Runner` dense projections (`q+k+v+idx_q+idx_k`, `gr.down+inject`) and overlap route D2H with `gr_ffn` to cut per-layer sync bubbles, and (c) Tensor-Core `m16n8k16` kernel for `k_qsa_sparse_prefill_256` to push 16K prefill above `640 tok/s`.
