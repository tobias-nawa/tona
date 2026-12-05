# HIP Megakernel Full-Context Attention — Zero-Spill Multi-Token GQA Q-Tile Packing on RX 9060 XT (2026-12-05)

## Plan (written before the runs)

**Question.** How much faster do `Ornith-1.5-35B-Q4_K_M.gguf` (`qwen35moe`, GQA-8 `nh=16, nkv=2`, `hd=256`) and `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf` (`nemotron_h_moe`, GQA-8 `nh=64, nkv=8`, `hd=128`) run on the RX 9060 XT 16 GB (`gfx1200`, 320 GB/s VRAM) when we target the top profiler gaps from our `TONA_MEGA_PROF=1` baseline (`fa.attn` 10x at 13.4K = `2,188 us` / 12.1 % vs `0.43 ms` HBM floor, `router` F32 = `1,196–1,804 us`, Q4_K `moe.gate_up` + `moe.down` + `dn.in` = `45–52 %`)?

**Optimizations planned and tested:**
1. **`engine/backends/hip/kernels/ops/mega_op_fattn.h` (KEPT):** pack up to `T = min(16 / g, c.nb)` tokens (`T = 2` on all GQA-8 models: Ornith 1.5, Coder IQ1_M, Qwen4-35B-A3B, Bolt 74B) into the existing 16-row WMMA tile in `op_fattn_split` whenever `g` is a power of two and `fa_chunk(c.pos + 1) == fa_chunk(c.pos + c.nb)`. Uses bit shifts (`__ffs(g) - 1`), recomputes task coordinates in `fattn_store` after the `c0` loop, and keeps `tail_sub` in an SGPR (`__builtin_amdgcn_readfirstlane`) so **zero extra VGPRs stay live across `fa::step<HD>`** — preserving exact `origin/main` scratch and VGPR spill counts across all 6 `k_mega` instantiations (`k_mega<1>`: `384 B / 27 spills`, `k_mega<4>`: `496 B / 55 spills`, `k_mega<8>`: `464 B / 71 spills` via `-Rpass-analysis=kernel-resource-usage`). Cuts `fa.attn` KV-cache reads by 2x at `nb >= 2` while staying **100 % bit-identical** to `origin/main`.
2. **Dropped trial A — `Raw<12>` Q4_K software pipelining in `matvec_q8_kquants.h` (Rule 2 record):** added `Raw<12>` (10 VGPRs/sub-block) to `row_q8_pipe`. While `fa.attn` + `router` + `Raw<12>` sped up `p=13312 w=4` (`22.01 -> 20.92 ms`), the extra live VGPRs in `k_mega` pushed `qwen35moe` over a register spill cliff: `p=512 w=1` regressed `10.92 -> 11.33 ms` (`-3.6 %`) and `p=13312 w=1` regressed `11.96 -> 16.44 ms` (`-27.3 %`), and `head.out` (Q6_K) slowed `1,319 -> 1,538 us`. Reverted cleanly.
3. **Dropped trial B — multi-token coalesced `row_f32/f16/bf16_multi` in `matvec_rows_float.h` + `matvec_loops.h` (Rule 2 record):** cut `router (40x)` from `1,804 -> 1,031 us` (`1.75x`) and lifted Ornith 1.5 live `long` decode `101.1 -> 109.3 tok/s` (`+8.1 %`). However, inlining `G = 4` multi-token loops into `matvec_loops.h` pushed Bolt 74B `k_mega<4>` over a VGPR cliff (`38.00 -> 41.53 ms`, `-8.5 %`), and making `row_f32_multi` `__noinline__` (`G = 2`) forced an AMDGPU ABI scratch frame in `k_mega` that slowed Ornith `w=1` (`10.94 -> 12.37 ms`) and Bolt `w=4` (`38.00 -> 40.67 ms`). Reverted cleanly to obey Rule 1 (no regression on Bolt or `w=1`).
4. **Dropped intermediate `op_fattn_split` drafts (Rule 2 record):** keeping integer division `/ g` or live task indices across `fa::step<256>` bumped `k_mega<1>` spills from `27 -> 57..60` (`ScratchSize 384 -> 496..512`, `p=512 w=1` `10.94 -> 12.21 ms`); recomputing task coordinates in `fattn_store` + bit shifts + `readfirstlane` restored exact `384 B / 27 spills` and eliminated the `w=1` regression completely.

**Decision.** Verify 100 % bit-exactness (`TONA_DETERMINISTIC=1` identical `first logits hash` and `generated ids hash` + `--check-widths 2,4,8` `0/16` diffs on both Ornith 1.5 and Bolt 74B), verify exact `-Rpass-analysis=kernel-resource-usage` scratch/spill parity, and run quiet 3-round interleaved A/B on `Ornith-1.5-35B-Q4_K_M.gguf` (`p=512, 13312, 32768`, `w=1,4`) plus 2-round interleaved Rule 1 check on `Bolt 74B` (`p=512, 13312`, `w=1,4`).

**Scope and size of the run.**
- Part 1 (Bit-Exact Proof, ~60 s): `TONA_DETERMINISTIC=1 tona-hip-bench --prompt 32 --gen 16` (`origin/main` vs `fattn-pack`) + `--check-widths 2,4,8` on both Ornith 1.5 and Bolt 74B.
- Part 2 (Speed A/B, ~7 min): 3 interleaved rounds `tona-hip-bench --widths 1,4 --gen 24` on Ornith 1.5 at `p = 512`, `13312`, and `32768`; 2 interleaved rounds on Bolt 74B at `p = 512` and `13312`.
- Arithmetic: 3 rounds per arm resolve a >= 2 % shift at < 1 % CV across all three context depths.

**Expectation (with tolerance, source).**
- `w=1` across all contexts: within `±1 %` of `origin/main` (zero extra spills).
- Ornith 1.5 `w=4`: `+0.5–2 %` at `p=512`, `+4–8 %` at `p=13312`, `+12–20 %` at `p=32768`.
- Bolt 74B `w=1,4`: `>= 0 %` at `p=512` and `p=13312`.

**Active tooling.**
- Timed runs: `TONA_DIAG` unset, `TONA_MEGA_PROF` unset, `TONA_DETERMINISTIC` unset.
- `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` immediately before and after the timed block.

## Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD 1002:13c0, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.62 GiB held by others before the run, 8 % busy before the run
- RAM: 60.5 GiB, 50.8 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: rocm 10.1.0
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 17.82, 6.48, 5.94 (lagging from preceding build; live CPU over 0.5 s: 0.2 % of all threads)
- Swap in use: 7.49 GiB
- sandbox: no
- Baseline commit: `db701aac` (`origin/main`, clean tree)
- Quiet check before (2026-12-05 05:58:52): warning (1-min lagging load average 16.39, live CPU 0.2 %; 1.62 GiB desktop VRAM held)
- Quiet check after (2026-12-05 06:13:19): warning (1.62 GiB desktop VRAM held; load normal)

## Results

### 1. Quiet Interleaved A/B (`tona-hip-bench --widths 1,4 --gen 24`)

| Model & Context | Width | `origin/main` median (range) | `fattn-pack` median (range) | Delta | Rounds |
|---|---:|---:|---:|---:|---:|
| Ornith 1.5 `p=512` | `w=1` | `91.37 tok/s` (`91.29–91.54`) | `91.14 tok/s` (`90.80–91.32`) | `-0.25 %` | `n = 3` |
| Ornith 1.5 `p=512` | `w=4` | `231.57 tok/s` (`231.56–231.88`) | **`234.01 tok/s`** (`233.90–234.20`) | **`+1.05 %`** | `n = 3` |
| Ornith 1.5 `p=13312` | `w=1` | `84.08 tok/s` (`83.94–84.27`) | `83.62 tok/s` (`83.39–83.69`) | `-0.55 %` | `n = 3` |
| Ornith 1.5 `p=13312` | `w=4` | `182.26 tok/s` (`182.21–182.60`) | **`193.32 tok/s`** (`192.86–194.68`) | **`+6.07 %`** | `n = 3` |
| Ornith 1.5 `p=32768` | `w=1` | `76.30 tok/s` (`57.91–76.56`) | `76.04 tok/s` (`57.69–76.19`) | `-0.34 %` | `n = 3` |
| Ornith 1.5 `p=32768` | `w=4` | `136.19 tok/s` (`130.52–138.56`) | **`161.48 tok/s`** (`160.58–167.62`) | **`+18.57 %`** (`29.37 -> 24.77 ms`) | `n = 3` |
| Bolt 74B `p=512` | `w=1` | `45.51 tok/s` (`45.49–45.52`) | **`46.19 tok/s`** (`46.17–46.21`) | **`+1.51 %`** | `n = 2` |
| Bolt 74B `p=512` | `w=4` | `105.32 tok/s` (`105.12–105.52`) | **`105.44 tok/s`** (`105.41–105.47`) | **`+0.11 %`** | `n = 2` |
| Bolt 74B `p=13312` | `w=1` | `44.11 tok/s` (`44.09–44.12`) | **`44.50 tok/s`** (`44.44–44.57`) | **`+0.91 %`** | `n = 2` |
| Bolt 74B `p=13312` | `w=4` | `95.45 tok/s` (`95.38–95.52`) | **`96.00 tok/s`** (`95.96–96.05`) | **`+0.58 %`** | `n = 2` |

### 2. Compiler Resource Parity (`-Rpass-analysis=kernel-resource-usage` on `qwen35moe/kernel.hip`, `gfx1200`)

| Kernel | `origin/main` | `fattn-pack` |
|---|---|---|
| `k_mega<1>` (`Q6Layout=1 / 0`) | `192 VGPRs`, `384 B scratch`, `27 / 28 spills`, `8 waves/SIMD` | **`192 VGPRs`, `384 B scratch`, `27 / 28 spills`, `8 waves/SIMD`** (identical) |
| `k_mega<4>` (`Q6Layout=1 / 0`) | `192 VGPRs`, `496 B scratch`, `55 / 56 spills`, `8 waves/SIMD` | **`192 VGPRs`, `496 B scratch`, `55 / 56 spills`, `8 waves/SIMD`** (identical) |
| `k_mega<8>` (`Q6Layout=1 / 0`) | `192 VGPRs`, `464 B scratch`, `71 / 71 spills`, `8 waves/SIMD` | **`192 VGPRs`, `464 B scratch`, `71 / 71 spills`, `8 waves/SIMD`** (identical) |

### 3. 100 % Bit-Exactness Proof (`TONA_DETERMINISTIC=1`)

- **Ornith 1.5 (`--prompt 32 --gen 16`):**
  - `origin/main`: `first logits hash: 92755fdd5b8be9b5`, `generated ids hash: c97c36e0d3b56163` (expert hits `4897`, misses `223`, cpu `126`).
  - `fattn-pack`: `first logits hash: 92755fdd5b8be9b5`, `generated ids hash: c97c36e0d3b56163` (expert hits `4897`, misses `223`, cpu `126`) — **100 % bit-identical**.
  - `--check-widths 2,4,8`: **`0/16`**, **`0/16`**, **`0/16`** diffs.
- **Bolt 74B (`--prompt 32 --gen 16`):**
  - `origin/main`: `first logits hash: df2eb6c75816f41b`, `generated ids hash: d4a7bccd13793c88`.
  - `fattn-pack`: `first logits hash: df2eb6c75816f41b`, `generated ids hash: d4a7bccd13793c88` — **100 % bit-identical**.
  - `--check-widths 2,4,8`: **`0/16`**, **`0/16`**, **`0/16`** diffs.
