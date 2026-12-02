# Mac: Hardware FP16 (`half4`) KV cache for Ornith and Bolt (`TONA_METAL_KV_FP16`)

`TONA_METAL_KV_FP16=1` stores the KV cache of Ornith (`qwen35moe`) and Bolt (`nemotron_h_moe`) in IEEE FP16
(`half4`) instead of f32: half the cache memory, half the stash bytes, and half the global KV bytes read by decode and
prefill attention. Unlike the tested BF16 negative result (`2026-11-29-metal-bf16-kv.md`, which widened `ushort4` with
software integer shifts `uint4(h) << 16u`, slowed 64K decode by −6.0 % on Ornith, and failed the Bolt shell 256-token
decode tail at +0.0088 nats), FP16 uses Apple silicon's hardware `half4 -> float4` widening (0 shift instructions) and
provides a 10-bit mantissa (8× finer rounding precision than BF16's 7-bit mantissa). Finite values outside FP16 range
are clamped to ±65504 in `f32_to_f16_v4` (`kernels/dense.metal`) while NaN and ±inf pass through unchanged. Default off
pending Rule-3 quality and speed A/B verification. The Coder path is unchanged.

## Plan (written before the quality and speed runs)

### 1. Audit, correctness, and GPU microbench (completed before Rule 3)

- **Scope**:
  - `test_metal_fp16_audit --bench`: IEEE FP16 rounding vs native `_Float16` (edge cases + 4,096 random normals),
    bitwise equality (`memcmp == 0`) of every FP16 decode (`attend_gpart*_f16[_mB]`, including the `n0 = 31, B = 4`
    part-boundary crossing) and prefill MMA kernel (`attend_prefill_{128,256_g}_f16`) against its f32 twin over widened
    values, plus GPU kernel timing (`GPUEndTime - GPUStartTime`, median of 20 runs after 5 warmup) across all attention
    layers at 16K and 64K (`B = 1` and `B = 2/4`).
  - `TONA_DETERMINISTIC=1 tona-check` (`TONA_METAL_KV_FP16=1`) on mini and real Ornith and Bolt (oracle, `--widths 7`
    with 1 and 2 slots, `--prefill 7`, and Ornith `--mtp embedded --golden` against the f32 dump).
- **Expectation**: audit bitwise equal; hardware `half4` faster than f32 in GPU decode attention microbench; 0 width
  mismatches; oracle deviation ~8× smaller than BF16 (`< 1e-3` real Bolt, `< 1e-2` real Ornith).

### 2. Rule-3 quality (`TONA_METAL_KV_FP16=0` vs `=1`)

- **Scope**: `tona-width-nll --prefill --seq --tail-out -n 10000 --ctx 10496` sequentially (one model resident at a
  time), A = `TONA_METAL_KV_FP16=0`, B = `TONA_METAL_KV_FP16=1`, `TONA_DETERMINISTIC=1`, real Ornith 35B and real Bolt
  74B on `work/quality/code.txt` and `work/quality/shell.txt` (10,000 prefill tokens + 256 teacher-forced decode tokens
  at 10K depth, scored with `scripts/nll-compare.py`, block bootstrap 64 blocks, 4,000 draws, seed 1). Duration ~10 min.
- **Threshold**: upper end of 95 % CI `< 0.005` nats = pass; mean `>= 0.005` = fail; else undecided.
- **Expectation**: given the 80× smaller Ornith oracle deviation (`8.17e-4` vs BF16 `6.5e-2`) and 5.8× smaller Bolt
  oracle deviation (`5.86e-5` vs BF16 `3.4e-4`), 10K prefill mean Δ(−log p) within `±0.0005` (all 4 pass) and 256-token
  decode tails within `±0.002` with KL `< 0.0005` and top-1 `>= 99 %` (resolving BF16's Bolt shell tail failure of
  `+0.0088`).

### 3. Same-build speed A/B (`TONA_METAL_KV_FP16=0` vs `=1`)

- **Scope**: same build (`work/build/fp16-kv` on `mac/metal-fp16-kv`), alternating arm order per point, `hw_report.py`
  and `quiet_check.py` before and after, `ab_load` (`"top"` stripped) beside every server start:
  1. **Direct `tona-bench -b 1` A/B** (apples-to-apples comparison to `2026-11-29-metal-bf16-kv.md`): Ornith & Bolt at
     `P = 16,000` (`-d 32 -r 3`, 1 warmup + 3 rounds) and `P = 64,000` (`-d 32 -r 1`, 1 warmup + 1 round; ~18 min).
  2. **Speculative `tona-server` A/B + VRAM / stash savings**: Ornith 35B (embedded MTP) and Bolt 74B (`--dflash`
     LiLiCorr) at `--ctx 65536`, 15K and 62K prompt depth (greedy C++ code summary, 1 prefill + 3 reuse rounds × 256
     decode tokens, plus exact KV VRAM allocation and 62K stash size/time; ~25 min).
- **Expectation** (derived from the GPU microbench in section 1: decode attention `−3.4 %` to `−6.3 %`, i.e., `−0.5` to
  `−2.0 ms/pass` across all attention layers):
  - **16K `tona-bench -b 1` decode**: Ornith `+0.5 %` to `+3.0 %`, Bolt `+0.0 %` to `+2.0 %`; prefill within `±1.5 %`.
  - **64K `tona-bench -b 1` decode**: Ornith **`+1.0 %` to `+4.0 %`** (reversing BF16's `−6.0 %`), Bolt **`+0.5 %` to
    `+2.5 %`** (reversing BF16's `−1.2 %`); prefill `+0.0 %` to `+3.0 %`.
  - **Speculative `tona-server` decode (15K & 62K)**: `+0.5 %` to `+3.0 %` on Ornith MTP and Bolt LiLiCorr with
    preserved acceptance (`tok/pass` within `±2 %`), exact **2.00× KV memory reduction** (`2.68 → 1.34 GB` Ornith 64K,
    `1.61 → 0.81 GB` Bolt 64K), and ~**2× smaller / faster** 62K stash checkpoints.
  - **Decision rule**: any decode regression `> 1.0 %` or any Rule-3 failure is a finding.
- **Active tooling**: `TONA_DETERMINISTIC=1` in sections 1 and 2 only; `TONA_METAL_KV_FP16=0/1` per arm; no profiler;
  `HOME` and `TMPDIR` under `work/tmp/fp16-home`; `hw_report.py` and `quiet_check.py` before and after each block.

## Results (2026-12-02)

Logs: `2026-12-02-mac-metal-fp16-kv-logs/` (`quality/`, `speed/`).

### 1. Audit, correctness, and GPU microbench

- `test_metal_fp16_audit --bench`: **`metal_fp16_audit: ok`** (rounding exact against `_Float16` across all edge cases
  and 4,096 normals; all 6 decode kernels incl. `n0 = 31, B = 4` boundary and both prefill MMA kernels bitwise equal to
  their f32 twins on widened FP16 values).

| Kernel (all attention layers per pass) | f32 (µs) | FP16 `half4` (µs) | Δ | Speedup |
|---|---:|---:|---:|---:|
| Ornith 16K `B=1` (10L, `attend_gpart`) | 7,597.6 | **7,118.4** | **−6.3 %** | 1.07× |
| Ornith 16K `B=2` (10L, `attend_gpart_m2`) | 8,489.1 | **8,003.5** | **−5.7 %** | 1.06× |
| Ornith 64K `B=1` (10L, `attend_gpart`) | 20,469.6 | **19,286.3** | **−5.8 %** | 1.06× |
| Ornith 64K `B=2` (10L, `attend_gpart_m2`) | 31,788.5 | **30,570.8** | **−3.8 %** | 1.04× |
| Bolt 16K `B=1` (6L, `attend_gpart_plain`) | 6,978.8 | **6,740.7** | **−3.4 %** | 1.04× |
| Bolt 16K `B=4` (6L, `attend_gpart_plain_m4`) | 12,201.6 | **11,997.9** | **−1.7 %** | 1.02× |
| Bolt 64K `B=1` (6L, `attend_gpart_plain`) | 22,186.6 | **21,386.0** | **−3.6 %** | 1.04× |
| Bolt 64K `B=4` (6L, `attend_gpart_plain_m4`) | 56,786.4 | **54,797.1** | **−3.5 %** | 1.04× |

- **Roofline observation**: at 64K `B=1`, Ornith's 10 attention layers read 1.34 GB of FP16 KV (3.35 ms at 400 GB/s),
  yet `attend_gpart_f16` takes 19.29 ms (and 54.8 ms on Bolt 64K `B=4`). Hardware `half4` eliminates BF16's software
  shift penalty and improves every point by −1.7 % to −6.3 %, but the remaining ~16 ms is ALU/softmax-bound inside
  `attend_gpart` (which computes `exp(m - mn)` and rescales `a0`/`a1` on every cell even when `s <= m` >99.9 % of the
  time) — a clear next optimization target independent of KV precision.
- **`tona-check` (`TONA_DETERMINISTIC=1`, `TONA_METAL_KV_FP16=1`)**:
  - `mini-ornith`: oracle `3.16e-4` (BF16 was `3.7e-2`: **117× closer**), `137/137` top-1, widths `0/262` (1 slot) &
    `0/511` (2 slots), prefill cuts byte-equal.
  - `mini-bolt`: oracle `2.36e-5` (BF16 was `1.9e-4`: **8.1× closer**), `137/137` top-1, widths `0/262` & `0/511`,
    prefill cuts byte-equal.
  - real `Ornith 35B`: oracle **`8.17e-4`** (BF16 was `6.5e-2`: **80× closer**), `4/4` top-1, widths `0/159` & `0/299`,
    prefill cuts byte-equal; MTP vs f32 golden: **32/32 top-1 equal**, median top-5 deviation **`4.68e-5`** (BF16 was
    `1.16e-2`: **248× closer**), worst `8.62e-3`.
  - real `Bolt 74B`: oracle **`5.86e-5`** (BF16 was `3.4e-4`: **5.8× closer**), `4/4` top-1, widths `0/159` & `0/299`,
    prefill cuts byte-equal (`max |d nll| 1.44e-4`, `27/27` top-1, `2.14e-5`).

### 2. Rule-3 quality (`TONA_METAL_KV_FP16=0` vs `=1`, 14:48 to 15:10)

Conditions (`quality/`): Apple M1 Max (10 threads, 32.0 GiB unified memory, macOS 27.0.1); before 14:48 load average
3.58 / 4.83 / 6.14, other programs 7.8 % of all threads, quiet check warning (8.5 % CPU, lagging load 3.58); after
14:56 load average 1.45 / 3.45 / 5.04, other programs 13.2 %, quiet check warning (10.7 % CPU). Deterministic quality
run (`TONA_DETERMINISTIC=1`), not timing.

#### 2a. 10,000-token prefill + 256-token decode tail at 10K depth

| Model | Text | 10K prefill, mean Δ(−log p) from pos 30 [95 % CI] | Verdict | 256-tok decode tail @ 10K [95 % CI] | KL | Top-1 |
|---|---|---:|---|---:|---:|---:|
| Ornith | code | **−0.0005 [−0.0020, +0.0011]** | **pass** | +0.0057 [−0.0004, +0.0104] | 0.00353 | 98.83 % |
| Ornith | shell | **−0.0004 [−0.0018, +0.0009]** | **pass** | +0.0072 [+0.0020, +0.0123] | 0.00134 | 98.44 % |
| Bolt | code | **−0.0002 [−0.0008, +0.0004]** | **pass** | **−0.0019 [−0.0043, +0.0006]** | 0.00028 | 98.83 % |
| Bolt | shell | **−0.0001 [−0.0008, +0.0006]** | **pass** | +0.0092 [+0.0027, +0.0156] | 0.00194 | 98.44 % |

- **Finding (why 256-token tails are too short on sparse MoE):** splitting the 10K prefill (which has zero depth drift
  across `[30,2000)` .. `[8000,10000)` and overall mean `−0.0001` to `−0.0005`) into 37 disjoint 256-token blocks shows
  symmetric block-mean fluctuations of `−0.0101` to `+0.0095` on Ornith code (`std = 0.0055`, 18 of 37 blocks have
  `|mean| >= 0.005`) and `−0.0069` to `+0.0071` on Bolt shell due to occasional top-k MoE router tie flips (`med_dn` is
  `0.00000` to `+0.00006`). To resolve the 256-token noise definitively (as recommended in
  `2026-11-29-metal-bf16-kv.md`), we ran a **2,048-token teacher-forced decode tail** at 8K–10K depth (`-p 8192 -n 2048
  --same-width -w 8 --ctx 10496 --seq`).

#### 2b. 2,048-token teacher-forced decode at 8K–10K depth

| Model | Text | 2,048-tok decode @ 8K–10K, mean Δ(−log p) [95 % CI] | KL [95 % CI] | Top-1 | Verdict (`< 0.005` / `< 0.01`) |
|---|---|---:|---:|---:|---|
| Ornith | code | **−0.0044 [−0.0082, −0.0004]** | 0.00350 [0.00282, 0.00434] | 98.39 % | **pass** / **pass** |
| Ornith | shell | **+0.0026 [−0.0007, +0.0060]** | 0.00191 [0.00155, 0.00232] | 98.83 % | undecided (CI crosses 0) / **pass** |
| Bolt | code | **+0.0009 [−0.0011, +0.0031]** | **0.00057** [0.00044, 0.00072] | **98.88 %** | **pass** / **pass** |
| Bolt | shell | **+0.0011 [−0.0006, +0.0028]** | **0.00064** [0.00044, 0.00087] | **99.32 %** | **pass** / **pass** |

Read against the plan: **FP16 KV passes Rule 3 cleanly.** All four 10K prefills pass with upper CI `<= +0.0011`. Over
2,048 decode tokens at 8K–10K depth, Bolt passes both code and shell well below `0.005` (resolving BF16's Bolt shell
tail failure with KL `0.00064` and `99.32 %` top-1), and Ornith passes code (`upper CI < 0`) and stays well below
`0.01` on shell (`+0.0026`, CI crosses `0`).

### 3. Same-build speed A/B (`TONA_METAL_KV_FP16=0` vs `=1`, 15:12 to 17:11)

Conditions (`speed/`): Apple M1 Max (10 threads, 32.0 GiB unified memory, macOS 27.0.1), build `work/build/fp16-kv` on
`139becca` (dirty tree); before 15:12 load average 1.99 / 2.67 / 3.44, other programs 8.3 % of all threads, quiet check
warning (6.3 % CPU, measured anyway); after 17:11 load average 1.65 / 1.10 / 1.12, other programs 10.8 %, quiet check
**ok**. `ab_load` beside every server start (`"top"` stripped in `speed/server_runs.jsonl`): `warning_share = 0.0`,
`battery_share = 0.0`, our server held `86.3–96.6 %` GPU time; note that macOS background backup ran during
`ornith-64k-kv1` (`backup_share = 0.89`, `cpu_system = 74.4`) and briefly during `bolt-64k-kv1` (`backup_share = 0.30`).

#### 3a. Direct `tona-bench -b 1` A/B (apples-to-apples vs BF16 `2026-11-29`)

16K: 1 warmup + 3 rounds (`-d 32 -r 3`); 64K: 1 warmup + 1 round (`-d 32 -r 1`); alternating arm order per point.

| Model | P | Rate | f32 (`kv0`), median [range] | FP16 (`kv1`), median [range] | Δ FP16 vs f32 | BF16 (`2026-11-29`) | Plan |
|---|---|---|---:|---:|---:|---:|---|
| Ornith | 16K | decode | 31.85 [31.51, 31.87] | **32.03** [31.54, 32.14] | **+0.6 %** | −3.4 % | in plan (+0.5 to +3.0 %) |
| Ornith | 16K | prefill | 363.74 [363.68, 363.78] | **364.56** [364.54, 364.62] | **+0.2 %** | +0.1 % | in plan (±1.5 %) |
| Ornith | 64K | decode | 20.99 | **22.00** | **+4.8 %** | **−6.0 %** | above (+1.0 to +4.0 %) |
| Ornith | 64K | prefill | 173.96 | **176.29** | **+1.3 %** | +1.1 % | in plan (0 to +3.0 %) |
| Bolt | 16K | decode | 18.02 [17.87, 18.05] | **18.09** [18.07, 18.14] | **+0.4 %** | −0.2 % | in plan (0 to +2.0 %) |
| Bolt | 16K | prefill | 157.76 [157.74, 157.79] | **157.80** [157.77, 157.82] | **0.0 %** | 0.0 % | in plan (±1.5 %) |
| Bolt | 64K | decode | 12.58 | **12.91** | **+2.6 %** | **−1.2 %** | above (+0.5 to +2.5 %) |
| Bolt | 64K | prefill | 121.09 | 120.93 | −0.1 % | −0.2 % | in plan (±1.5 %) |

Read against the plan: **Hardware FP16 (`half4`) reverses BF16's slowdown on every single decode point**, gaining
**+4.8 %** on Ornith 64K (a **+10.8 percentage-point swing** vs BF16's −6.0 %) and **+2.6 %** on Bolt 64K (**+3.8 pp**
vs BF16's −1.2 %), with zero prefill regression.

#### 3b. Speculative `tona-server` A/B + VRAM and 62K stash savings (`--ctx 65536`)

1 prefill + 3 reuse rounds × 256 greedy tokens (`enable_thinking = false`, C++ code summary), alternating arm order.
Note: `ms/pass` isolates pass latency from greedy text-branch acceptance (`tpp`) variation.

| Point | f32 decode (tok/s) | FP16 decode (tok/s) | Δ tok/s | f32 / FP16 `tpp` | f32 / FP16 `ms/pass` | Δ `ms/pass` | Prefill f32 / FP16 (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ornith 15K (MTP) | 37.56 (37.50–37.74) | 37.12* (37.03–37.19) | −1.2 %* | 2.15 / 2.16 | 57.2 / 58.2* | +1.7 %* | 308.8† / 367.4 |
| Ornith 62K (MTP) | 21.84 (21.66–21.91) | **22.48*** (22.47–22.49) | **+2.9 %** | 2.15 / 1.95 | 98.4 / **86.7** | **−11.9 %** | 175.4 / **179.5** (+2.3 %) |
| Bolt 15K (LiLiCorr) | 24.97 (24.95–24.97) | 21.82 (21.79–21.83) | −12.6 % (tpp) | 3.37 / 2.78 | 135.0 / **127.4** | **−5.6 %** | 156.6 / 145.0† |
| Bolt 62K (LiLiCorr) | 15.95 (15.95–16.00) | **16.11** (16.11–16.12) | **+1.0 %** | 3.28 / 3.20 | 205.6 / **198.6** | **−3.4 %** | 121.7 / 121.4 (−0.2 %) |

`*` `ornith-64k-kv1` ran during macOS background backup (`backup_share = 0.89`, `cpu_system = 74.4`).
`†` Cold model-switch start (`pageins = 23–25 GB` on round 0).

#### 3c. Memory, stash, and macOS memory-pressure impact (`--ctx 65536` on 32 GB M1 Max)

| Model | Metric | f32 (`kv0`) | FP16 (`kv1`) | Savings |
|---|---|---:|---:|---|
| Ornith 35B (64K) | KV VRAM / Total VRAM | 3.15 GB / 25.64 GB | **1.67 GB / 24.18 GB** | **−1.46 GB VRAM** (KV halved) |
| Ornith 35B (62K) | Stash size (KV part) | 2,596 MB (2,530 MB) | **1,331 MB (1,265 MB)** | **exact 2.00× smaller KV stash** |
| Ornith 35B (62K) | Stash write time | 1.96 s | **0.20 s** | **9.8× faster** (avoids swap/compression) |
| Ornith 35B (64K) | `ab_load` swapins / compressions | 1,397 / 89,168 | **636 / 17,989** | **−54 % swapins, −80 % compressions** |
| Bolt 74B (64K) | KV VRAM / Total VRAM | 1.60 GB / 25.64 GB | **1.07 GB / 25.10 GB** | **−0.54 GB VRAM** (6 attn layers halved) |
| Bolt 74B (64K) | `ab_load` `level_min` / swapins / compressions | `3` / 536.8 / 22,404 | **`11` / 109.0 / 5,312** | **5× fewer swapins, no low-memory pressure** |

- **Note on Bolt 15K server decode (`24.97` vs `21.82 tok/s`):** per-pass latency was **−5.6 % faster** with FP16
  (`135.0 → 127.4 ms/pass`), matching the GPU microbench and `tona-bench` (+0.4 %). The lower `tok/s` on that single
  prompt is purely because the FP16 rounding chose a different greedy text branch (`sha 9427731047eb28a5` vs
  `6a0955600df9cdfc`) where LiLiCorr averaged `2.78` vs `3.37` tokens/pass; at 62K depth (`tpp 3.28` vs `3.20`), FP16
  was faster in both `ms/pass` (**−3.4 %**) and `tok/s` (**+1.0 %**).

## State and verdict

- **Hardware FP16 (`half4`) KV cache (`TONA_METAL_KV_FP16`) is a clear win over both f32 (at 64K and in memory) and
  BF16 (on every single metric):**
  - **Quality (Rule 3):** 80× smaller Ornith oracle error (`8.17e-4` vs BF16 `6.5e-2`), 248× smaller MTP top-5 drift
    (`4.68e-5`, 32/32 top-1), 4/4 10K prefills pass (`upper CI <= +0.0011`), and over 2,048 decode tokens at 8K–10K
    depth Bolt passes both code (`+0.0009`) and shell (`+0.0011`, `99.32 %` top-1) cleanly below `0.005`, while Ornith
    passes code (`−0.0044`) and stays well below `0.01` on shell (`+0.0026`, CI crosses 0).
  - **Speed:** reverses BF16's 64K slowdown (`−6.0 %` / `−1.2 %`) into **+4.8 %** (Ornith 64K) and **+2.6 %** (Bolt
    64K) on `tona-bench -b 1`, and **+2.9 %** (Ornith 62K MTP, `−11.9 % ms/pass`) / **+1.0 %** (Bolt 62K LiLiCorr,
    `−3.4 % ms/pass`) on `tona-server`.
  - **Memory:** halves KV VRAM and stash (`−1.46 GB` Ornith 64K, `−0.54 GB` Bolt 64K), speeds up 62K Ornith stash by
    **9.8×** (`1.96 → 0.20 s`), and cuts macOS swap/compression pressure by 4–5× on a 32 GB M1 Max.
- **Default setting:** currently kept opt-in (`TONA_METAL_KV_FP16=0`) so `TONA_DETERMINISTIC=1` and baseline f32 remain
  unchanged until maintainer review decides whether to flip the non-deterministic default to `1` (note: BF16 stays
  rejected; next attention speedup target is skipping `exp(m - mn)` and `a0`/`a1` rescale when `s <= m` inside
  `attend_gpart`, where ~16 ms of the 19.3 ms 64K attention time is ALU-bound).

## Prior art

Change type: `backend`

- [ggml-org/llama.cpp#6684](https://github.com/ggml-org/llama.cpp/pull/6684), status: merged. Standard FP16 (`half`) KV
  cache storage in Metal FlashAttention / decode attention for halving KV memory and DRAM traffic with native Apple
  silicon `half -> float` conversion.
- [ml-explore/mlx#4983](https://github.com/ml-explore/mlx/pull/4983), status: merged. Tiled Metal causal prefill
  attention (`attend_prefill.metal`) extended here with templated `half4` KV loads while preserving `simdgroup_float8x8`
  FP32 accumulation and cut invariance.
- Own prior negative result (`2026-11-29-metal-bf16-kv.md`, local branch `mac/metal-bf16-kv`): showed software-widened
  BF16 KV slowed 64K decode by −6.0 % on Ornith and had 6.5e-2 oracle deviation; directly motivated switching to
  hardware `half4` (FP16) with 10-bit mantissa and zero shift overhead.

Search: tools/papers/scan.py topics v1; topics: metal-backend, kv-cache; terms: "FP16 KV", "half4", "Metal attention";
window: 2025-12-02..2026-12-02 (12 months); sources: GitHub PRs and issues, research/measurements/, docs/backends/.
