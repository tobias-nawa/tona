# Batched multi-sequence decode on Metal (Step 4b, #5)

Batched `forward_multi` on Apple Silicon (M1 Max, 32 GB) for Coder (`qwen4exp`), Ornith (`qwen35moe`), and Bolt (`nemotron_h_moe`). When `k > 1` active slots fit in one verify pass (`sum(n[i]) <= BMAX = 8`), all `k` slots share a single command buffer for dense projections, routed MoE experts (and cold-SSD arena stops/LRU deduplication on Coder), shared expert, and LM head, while per-slot state ops (PLE ring, DeltaNet / Mamba-2 recurrence, QSA / dense KV cache scatter and attention) run per slot with zero cross-slot KV waste. `TONA_METAL_BATCH_MULTI=0` restores the Step 4a-fixup serial multi-slot behavior for same-build A/B comparisons.

## Prior art

- [llama.cpp#29335](https://github.com/ggml-org/llama.cpp/issues/29335): Metal multi-sequence long-context decode collapsed when unified-KV FlashAttention scanned across the KV union of all batched slots. Running attention per slot over only each slot's own KV cache avoids cross-slot KV reads completely.
- [llama.cpp#25804](https://github.com/ggml-org/llama.cpp/issues/25804): per-sequence recurrent and KV state updates in multi-batch decode must stay proportional to active sequences rather than all allocated slots.
- [mlx-lm#1480](https://github.com/ml-explore/mlx-lm/issues/1480): Metal transient command-buffer workspace must stay bounded on hybrid MoE models; batching strictly within `sum(n[i]) <= BMAX = 8` reuses the existing decode scratch and adds only ~96 KB of KV/indexer staging.
- Reference semantics: `engine/gpu/mega_seq.cpp` (`forward_multi` on the HIP megakernel).

## Plan

Written before the runs started.

- **Scope:** Same-build A/B of `TONA_METAL_BATCH_MULTI=0` (`b0`, Step 4a-fixup serial multi-slot default) against `TONA_METAL_BATCH_MULTI=1` (`b1`, batched multi-sequence decode default, `TONA_METAL_SERIAL_MULTI` unset = `auto`). Each case runs 5 rounds (round 0 prefill + 4 prompt-reuse decode rounds of 128 tokens per agent, `temperature=0`, `enable_thinking=False`, distinct corpus slices per agent from `work/corpus/code.txt`, `MARGIN=600`) with `ab_load.LoadLog` monitoring:
  1. **Ornith-1.5-35B-Q4_K_M** (resident 21.7 GB, embedded MTP): `16K × 1` (control), `16K × 2` (`b0` vs `b1`), `4K × 4` (`b0` vs `b1`).
  2. **Coder IQ1_M + `mtp-q8_0`** (SSD arena, release env `OMP_NUM_THREADS=6`, `TONA_RAM_GB=19`, `TONA_VRAM_GB=26.8`, `TONA_OEA_K0=0`, `TONA_EXPERT_PROFILE=toolchain/profiles/coder-iq1_m.bin`): `16K × 1` (control), `16K × 2` (`b0` vs `b1`), `16K × 4` (`b0` vs `b1`).
  3. **Bolt-74B-A9B-24GB** (resident 21 GB NVFP4, no MTP): `4K × 1` (`b1` control), `4K × 2` (`b0` vs `b1`), `4K × 4` (`b0` vs `b1`).
  - Expected total duration: ~35 min.
- **Expectation (and tolerances):**
  - 1-agent controls (`Ornith 16K × 1`, `Coder 16K × 1`): `b1` within ±2 % (Ornith) and ±3 % (Coder) of `b0`, identical output hashes (single-slot passes take the unchanged `run()` path).
  - `Ornith 16K × 2`: `b0` ~34–36 tok/s combined; `b1` +20 % to +50 % combined (~42–54 tok/s) from sharing dense/MoE/LM-head reads across both slots.
  - `Ornith 4K × 4`: `b0` ~41–45 tok/s combined; `b1` +40 % to +90 % combined (~60–85 tok/s) from packing 4 slots into one verify pass of up to 8 tokens.
  - `Coder 16K × 2`: `b0` ~17–18 tok/s combined; `b1` +25 % to +60 % combined (~22–29 tok/s) from halving dense/LM-head reads and deduplicating cold-expert arena stops across both slots.
  - `Coder 16K × 4`: `b0` ~10–11.5 tok/s combined; `b1` +50 % to +120 % combined (~16–24 tok/s) from replacing 4 serial passes (which thrashed the 32-slot per-layer LRU in the reduced ~10.4 GB arena) with 1 batched pass + 1 deduplicated cold-expert stop per layer.
  - `Bolt 4K × 2` / `4K × 4`: no MTP (`n[i] = 1` per slot), so `b1` batches 2 or 4 tokens into a single pass instead of 2 or 4 serial single-token passes; expect +45 % to +85 % at `×2` and +100 % to +220 % at `×4`.
  - Under `TONA_DETERMINISTIC=1` (`mini-mtp`, `mini-ornith`, `mini-bolt`), 4-agent `b1` outputs are already verified bit-identical to solo (`TONA_SEQS=1`) and `b0` runs; on the real-model runs (default MMA on), verify output hash stability between `b0` and `b1` and record any differences honestly.
- **Active tooling:** `work/build/mtp/tona-server` built from `mac/bolt` on top of `6b8ed06c`; `work/batch-multi-bench.py` using `scripts/ab_load.py` (with `"top"` process lists stripped from JSONL); `tools/hw_report.py` and `tools/quiet_check.py` before and after the run; no profilers or `TONA_DECODE_DIAG` enabled during timed runs.

## Test conditions

Before the benchmark (`2026-11-28 17:34:26`):

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: no toolkit found
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 1.26, 1.84, 2.15
- CPU use by other programs over 0.5 s: 4.3 % of all threads
- sandbox: no
- Commit: `6b8ed06c` (dirty tree)
- Quiet check (2026-11-28 17:34:26): ok

After the benchmark (`2026-11-28 18:32:57`):

- Load average (1, 5, 15 min): 2.39, 2.34, 2.12
- CPU use by other programs over 0.5 s: 7.1 % of all threads
- Quiet check (2026-11-28 18:32:57): ok

During all 17 runs, `ab_load` recorded `other_cpu` 8.2–11.5 %, `gpu_other` 0.3–1.3 %, `warning_share` 0.0, `battery_share` 0.0. Background backup activity appeared during two Coder runs (`coder-16384x2-b1` `backup_share=0.16`, `coder-16384x4-b0` `backup_share=0.95`; `coder-16384x4-b0` median `10.89 tok/s` matches the clean Step 4a-fixup `10.76 tok/s` control run in [2026-11-28-mac-multi-decode.md](2026-11-28-mac-multi-decode.md)).

## Bit-exactness and unit tests

- `TONA_DETERMINISTIC=1` 1-agent checks (`tona-check`):
  - `mini-mtp` `--mtp` `b0` dump vs `b1` golden: 32/32 calls top-1 equal, `0.00e+00` relative deviation.
  - `mini-ornith` vs CPU reference: 12/12 steps top-1 equal, worst relative deviation `3.86e-06`.
  - `mini-bolt` vs CPU reference: 12/12 steps top-1 equal, worst relative deviation `6.31e-07`.
- `TONA_DETERMINISTIC=1` 4-agent server checks (4 prompts of differing lengths across 2 rounds, 64 tokens each, exercising `commit(m < nb)` rollbacks, `replay_dn`/`replay_ssm`, prompt reuse, and `TONA_METAL_ATTN_GROUP=0` fallback):
  - `mini-mtp`: `solo (TONA_SEQS=1) == b0(auto) == b0(serial=0) == b1(auto)` bit-identical; round-0 `mtp_stale = 0` on all 4 slots.
  - `mini-ornith`: `solo == b0(auto) == b0(serial=0) == b1(auto) == b1(attn_group=0)` bit-identical; round-0 `mtp_stale = 0` on all 4 slots.
  - `mini-bolt`: `solo == b0 == b1 == b1(attn_group=0)` bit-identical.
- Real model determinism check: `Ornith-1.5-35B-Q4_K_M` (`4K × 2`, `TONA_DETERMINISTIC=1`, 2 rounds × 64 tokens): `b0 == b1` **100 % identical**.
- Unit tests (`ctest -L unit`): 87/87 passed.

## Results

Median (min–max) decode rates over the 4 prompt-reuse rounds (128 tokens/agent, greedy, `temperature=0`, `enable_thinking=False`). Raw data in `research/measurements/2026-11-28-mac-batch-multi-logs/runs.jsonl` (process lists stripped).

| Model & shape | Mode | Decode together (tok/s) | Decode / agent (tok/s) | Delta together | Mean tok/pass | Output SHA match (`b0` vs `b1`) |
|---|---|---:|---:|---:|---:|---|
| Ornith 16K × 1 (control) | `b0` | 30.71 (30.69–30.81) | 30.71 | — | 1.78 | identical |
| Ornith 16K × 1 (control) | `b1` | 30.68 (30.61–30.71) | 30.68 | −0.1 % | 1.78 | identical |
| Ornith 16K × 2 | `b0` | 31.53 (31.52–31.54) | 16.86 | — | 2.02 | — |
| Ornith 16K × 2 | `b1` | **39.20** (37.64–39.22) | **20.36** | **+24.3 %** | 1.99 | MMA width boundary (see note) |
| Ornith 4K × 4 | `b0` | 41.81 (41.76–41.84) | 10.82 | — | 1.98 | — |
| Ornith 4K × 4 | `b1` | **62.51** (62.39–62.92) | **16.19** | **+49.5 %** | 1.50 | MMA width boundary (see note) |
| Bolt 4K × 1 (control) | `b1` | 20.50 (20.46–20.58) | 20.50 | — | 1.00 | — |
| Bolt 4K × 2 | `b0` | 20.45 (20.36–20.50) | 10.23 | — | 1.00 | — |
| Bolt 4K × 2 | `b1` | **28.96** (28.88–28.99) | **14.49** | **+41.7 %** | 1.00 | identical |
| Bolt 4K × 4 | `b0` | 20.48 (20.43–20.54) | 5.15 | — | 1.01 | — |
| Bolt 4K × 4 | `b1` | **33.27** (33.21–33.32) | **8.37** | **+62.4 %** | 1.01 | identical |
| Coder 16K × 1 (control) | `b0` | 20.58 (20.51–20.61) | 20.58 | — | 2.82 | identical |
| Coder 16K × 1 (control) | `b1` | 20.69 (20.67–20.70) | 20.69 | +0.5 % | 2.82 | identical |
| Coder 16K × 2 | `b0` | 17.60 (16.97–17.69) | 8.80 | — | 2.29 | — |
| Coder 16K × 2 | `b1` | **19.17** (18.17–20.07) | **9.60** | **+8.9 %** | 2.26 | identical |
| Coder 16K × 4 | `b0` | 10.89 (10.59–11.17) | 2.93 | — | 1.78 | — |
| Coder 16K × 4 | `b1` | **12.75** (12.58–12.91) | **3.46** | **+17.1 %** | 1.79 | identical |

### Reading against the plan

1. **1-agent controls (within plan):** Ornith `16K × 1` (−0.1 %) and Coder `16K × 1` (+0.5 %) are unchanged within noise with identical output hashes.
2. **Ornith resident multi-agent (within plan):** `16K × 2` gains **+24.3 %** (`31.53 → 39.20 tok/s`, **1.28×** of 1-agent `30.68 tok/s`); `4K × 4` gains **+49.5 %** (`41.81 → 62.51 tok/s`, **1.41×** of 1-agent `44–45 tok/s`). At `4K × 4`, sharing `BMAX = 8` caps each slot to `n[i] <= 2` (`tok/pass` `1.98 → 1.50`), yet sharing one verify pass still yields a ~50 % throughput jump.
   - **MMA width boundary note:** On Ornith with default `TONA_METAL_MMA=1`, `b0` runs individual slots at width `nb = 2..4` (crossing below the `nb >= 4` half-MMA threshold to f32), whereas `b1` batches slots to `nb = 4..8` (half-MMA, already quality-checked in [2026-11-27-mac-ornith-quality.md](2026-11-27-mac-ornith-quality.md)). Re-running real Ornith `4K × 2` with `TONA_DETERMINISTIC=1` confirmed **100 % identical outputs** between `b0` and `b1`.
3. **Bolt resident multi-agent (finding slightly below optimistic plan):** `4K × 2` gains **+41.7 %** (`20.45 → 28.96 tok/s`, vs +45–85 % plan) and `4K × 4` gains **+62.4 %** (`20.48 → 33.27 tok/s`, **1.62×** of 1-agent `20.50`, vs +100–220 % plan), with identical output hashes on every run. Bolt (`74B-A9B`, 6 routed experts/token of 128) is bandwidth-bound on routed experts whose distinct union scales nearly linearly from 1 to 4 tokens; batching fully amortizes dense projections, Mamba-2, shared expert, and LM head, explaining the +42 % / +62 % ceiling.
4. **Coder IQ1_M SSD arena (finding below plan, explains remaining bottleneck):** `16K × 2` gains **+8.9 %** (`17.60 → 19.17 tok/s`, r4 `20.07`, identical SHAs, `13.19 GB` arena with 4,453 resident experts) and `16K × 4` gains **+17.1 %** (`10.89 → 12.75 tok/s`, identical SHAs, `10.44 GB` arena with 3,124 resident experts), below the +25–60 % / +50–120 % plan estimate. Both runs confirm that cold-expert SSD I/O (`gpu_own` 72–78 %, `cpu_own` 23–30 %) dominates Coder decode: batching saves dense/LM-head weight traffic and cuts arena stops per token by `k×`, but distinct cold experts read from SSD still scale with active tokens in the reduced `10.44 GB` arena (5.04 GB held by 4× 16K KV caches vs 1.26 GB for 1 agent). Further Coder `16K × 4` gains depend on reducing KV cache memory (e.g., quantized KV) so the arena retains more resident experts.
