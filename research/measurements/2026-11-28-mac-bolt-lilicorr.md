# Mac: LiLiCorr DFlash speculative decoding for Bolt 74B-A9B on Metal (#36)

Metal GPU implementation of the DFlash 5-layer block-diffusion drafter and the LiLiCorr 2-layer 56-node lattice
correlator for `nemotron-bolt-74b-a9b-24gb` on Apple M1 Max (32 GB unified memory), plus fast IEEE-754 NVFP4 decoding
(`ue4m3_half` + `uint2` loads) and half-MMA dense mat-vec (`mvm_NVFP4`) for verify passes of width 4 to 8 and DFlash
forward passes.

## Implementation summary

- **Target feature tapping (`arch/nemotron_h/pass.mm`, `runner.mm`, `kernels/dflash.metal`):** `dflash_tap` copies
  the configured target layers' pre-norm residuals (`[13, 27, 41, 55, 69]` for Bolt) per token into per-slot scratch
  in decode (single and batched `forward_multi`) and over the sliding window `[max(pos, end - swa), end)` in prefill.
- **Metal DFlash backbone (`arch/nemotron_h/dflash.{h,mm}`, `kernels/dflash.metal`):** 5-layer gated-conv + non-causal
  GQA attention (`dflash_attn_part_128` / `dflash_attn_join` with `attn_sinks` and SWA-1024 f16 KV ring) + SwiGLU FFN +
  target LM head (`hc.vocab = UINT32_MAX` so the 7-token Q8_0 LM head runs in one MMA pass). Per-slot 9-row `g_p`
  anchor ring (`block_size + 1`), save/load/stash/unstash integrated into `Runner`.
- **Metal GPU LiLiCorr scorer (`arch/nemotron_h/lilicorr.{h,mm}`, `kernels/lilicorr.metal`):** full 56-node 2-layer
  lattice correlator encoded into the same single `MTLCommandBuffer` as DFlash (`lc_scale_add_bias`, `lc_topk_part/join`,
  `lc_feat_ln_up_silu`, `lc_node_sum`, `lc_attn_128`, `lc_factor_cat`, `lc_l2_norm`, `lc_score_first`, `lc_score_trans`),
  followed by the tiny 7 × 8 CPU greedy lattice walk. `TONA_LILICORR_CPU=1` restores CPU `ref::LiLiCorr` fallback.
- **NVFP4 decode + MMA (`kernels/decode.metal`, `kernels/matvec_mma.metal`, `matmul.{h,mm}`):** bit-exact IEEE-754
  `ue4m3_half` (replacing `ldexp()`) and aligned `uint2` load in `NVFP4::dec`; added `mvm_NVFP4` for 4–8 token passes.
- **Opt-in shared hooks (`backend/backend.h`, `server/draft.cpp`, `server/generator.cpp`):** virtual `draft_tokens()` /
  `draft_probs()` (default `nullptr`) and `PassCosts::draft` (default `0`). Reference backend unchanged.

## Correctness checks (before timing)

All checks run on Apple M1 Max (32 GB), build `work/build/lilicorr`:

| Check | Result |
|---|---|
| `test_lilicorr` (CPU unit test) | `lilicorr: ok` |
| `test_dflash_metal` synthetic Bolt (`d=256`, `swa=16` past wrap-around, prefill+decode, save/load/stash/unstash) | anchor rel diff `2.27e-07`; GPU vs CPU LiLiCorr `7/7` tokens identical, `max \|dp\| = 8.94e-08`; GPU e2e vs `ref::DFlash::draft` `7/7` tokens equal; stash round-trip bit-identical (`dflash_metal: ok`) |
| `test_dflash_metal` real 74B Bolt + official 998 MB LiLiCorr GGUF (`080e1ea4...`) | GPU vs CPU LiLiCorr `7/7` tokens identical, `max \|dp\| = 1.73e-06`; Metal DFlash+LiLiCorr `14.45 ms` (down from `27.35 ms` before `mvm_NVFP4` + LM-head MMA; CPU scorer alone `221.27 ms`) |
| `tona-server` `TONA_DETERMINISTIC=1` (base vs `--dflash`, temperature 0, 2 prompts × 128 tokens) | `code`: `bdc4f89aa14391d8 == bdc4f89aa14391d8` (MATCH); `knowledge`: `8732215e2de90faa == 8732215e2de90faa` (MATCH) |

Direction check on `tona-bench` (`p = 3500`, `W = 1..8`, 1 round, `TONA_METAL_MMA=1` with `mvm_NVFP4`, not a final
measurement): W1 `48.77`, W2 `63.39`, W3 `86.57`, W4 `89.48`, W5 `101.75`, W6 `118.12`, W7 `130.56`, W8 `142.11 ms`
(compared to `102.32 / 123.56 / 153.87 / 173.39 / 189.52 ms` for W4–W8 before `mvm_NVFP4`).

## Section 1: Rule-3 quality check of `mvm_NVFP4` (`TONA_METAL_MMA=0` vs `=1`)

`ue4m3_half` + `uint2` in `NVFP4::dec` is bit-exact (`TONA_DETERMINISTIC=1` token SHAs match before and after).
Enabling `mvm_NVFP4` on target verify passes of width 4 to 8 uses half-precision inputs and weights on the 8×8 simdgroup
matrix units (`TONA_METAL_MMA=1`, off under `TONA_DETERMINISTIC=1`). Previously Bolt never reached width >= 4 in decode
(`2026-11-27-mac-bolt-quality.md`); with LiLiCorr DFlash it now does, so Rule 3 (`docs/backends/README.md#checks`,
item 2) requires a 10,000-token NLL/KL comparison against the exact f32 path.

### Plan (written before the run)

- **Scope**: `tona-width-nll` with `--same-width --seq` on `nemotron-bolt-74b-a9b-24gb`, width `W = 8` in both arms
  (A = `TONA_METAL_MMA=0`, exact f32 mat-vec proven bit-identical to width 1; B = `TONA_METAL_MMA=1`, half-MMA including
  `mvm_NVFP4` and `mvm_Q80`), prefill 8 tokens, then 10,000 predicted tokens each of `work/quality/code.txt` and
  `work/quality/shell.txt` (`--ctx 10240`). Evaluation with `scripts/nll-compare.py` (block bootstrap, blocks of 64
  tokens, 4,000 draws, fixed seed). Expected duration: ~12 to 18 minutes.
- **Thresholds** (`docs/backends/README.md#checks`, item 2, fixed before the run), per text, on the 95 % interval of the
  mean Δ(−log p) = B − A: upper end below `0.01` nats: pass; mean below `0.01` with upper end at or above: undecided;
  mean at or above `0.01`: fail. KL and top-1 reported.
- **Expectation** (from Ornith's half-MMA check `2026-11-27-mac-ornith-quality.md`, which gave mean Δ −0.0001 to +0.0014
  nats, KL 0.0035 to 0.0038, top-1 97.7 to 98.1 %): Bolt's Mamba-2 NVFP4 weights and Q8_0 attention/shared-expert
  weights decode cleanly into fp16 while activations round to fp16; expected mean Δ(−log p) within `±0.005` nats (95 %
  upper end well below `0.01`), mean KL `0.0005` to `0.008`, top-1 agreement `96` to `99.5 %`. A mean Δ upper bound
  `>= 0.01` nats is a fail (in which case `mvm_NVFP4` would be restricted to DFlash only).
- **Active tooling**: `TONA_METAL_MMA=0` in A, `TONA_METAL_MMA=1` in B (`TONA_DETERMINISTIC` unset so MMA is active in
  B); `hw_report.py` and `quiet_check.py` before and after; no profiler; `HOME` and `TMPDIR` in `work/tmp/`.

### Result (2026-11-28 21:09 to 21:25, 15.7 min)

Conditions (`2026-11-28-mac-bolt-lilicorr-logs/quality/`): Apple M1 Max (10 threads, 32.0 GiB unified memory,
macOS 27.0.1), build `work/build/lilicorr` on `fb4803d2` (dirty tree); `hw_report.py` before: load average
1.59 / 1.08 / 1.61, other programs 6.0 % of all threads; after: load average 1.34 / 1.50 / 1.60, other programs
14.6 % of all threads. Quiet check before (21:09:13): **ok**; after (21:24:54): **warning** (other programs 11.3 % CPU;
pure quality check, not timing). Per-token rows (`bolt-mma0-mma1.txt.gz`), `nll-compare.py` output and test conditions
in `2026-11-28-mac-bolt-lilicorr-logs/quality/`.

| Model | Text | Tokens | Mean Δ(−log p) B − A [95 %] | KL [95 %] (p99) | Top-1 equal | Verdict |
|---|---|---:|---|---|---:|---|
| Bolt 74B-A9B (`TONA_METAL_MMA=0` vs `=1`, W = 8) | code | 10,000 | −0.0001 [−0.0010, +0.0006] | 0.00050 [0.00043, 0.00058] (0.0060) | 99.30 % | **pass** |
| Bolt 74B-A9B (`TONA_METAL_MMA=0` vs `=1`, W = 8) | shell | 10,000 | +0.0004 [−0.0006, +0.0013] | 0.00074 [0.00064, 0.00084] (0.0097) | 99.21 % | **pass** |

Read against the plan:

- **Both texts pass Rule 3 by a wide margin:** the 95 % upper bounds on mean Δ(−log p) are `+0.0006` (code) and
  `+0.0013` nats (shell), 7.7× to 16× below the `0.01` nats threshold.
- Mean KL (`0.00050` / `0.00074`) and top-1 agreement (`99.30 %` / `99.21 %`) are cleaner than Ornith's `Q4_K_M`
  half-MMA check (`KL 0.0035`–`0.0038`, top-1 `97.7`–`98.1 %`). `mvm_NVFP4` therefore stays enabled for both target
  verify passes (`W = 4..8`) and DFlash forward passes (`TONA_DETERMINISTIC=1` disables MMA automatically).

## Section 2: Metal Bolt pass-cost calibration (`tona-bench`, 3 rounds)

`tona-bench` on `nemotron-bolt-74b-a9b-24gb` at 3,500-token prefill depth (`-p 3500 -d 64 -r 3 --ctx 16384`), widths
`W = 1..8`, `TONA_METAL_MMA=1` with `mvm_NVFP4`:

| Width | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Median pass (ms, 3 rounds) | 48.28 | 63.18 | 86.19 | 89.29 | 102.08 | 117.37 | 130.57 | 142.62 |
| Range (ms) | 48.20–48.28 | 63.18–63.33 | 86.16–86.33 | 89.27–89.44 | 102.04–102.19 | 116.83–117.51 | 130.47–131.11 | 141.62–142.79 |

Single-command-buffer Metal DFlash + GPU LiLiCorr time on real Bolt: `14.45 ms` (`test_dflash_metal`; CPU scorer alone
`221.27 ms`). `bolt_pass_costs()` in `engine/backend/metal/arch/nemotron_h/backend.mm` uses
`{0, 48.3, 63.2, 86.2, 89.3, 102.1, 117.4, 130.6, 142.6}` ms and `draft = 14.5` ms (`235.0` ms when
`TONA_LILICORR_CPU=1`).

Kill-switch check (`tona-server --dflash`, code prompt, 128 tokens, temperature 0):

- `TONA_DETERMINISTIC=1`, `TONA_LILICORR_CPU=0` (GPU LiLiCorr): `sha=bdc4f89aa14391d8`, `26.55 tok/s`
- `TONA_DETERMINISTIC=1`, `TONA_LILICORR_CPU=1` (CPU LiLiCorr): `sha=bdc4f89aa14391d8` (MATCH), `9.97 tok/s`
- Default (`TONA_METAL_MMA=1`, GPU LiLiCorr): `sha=bdc4f89aa14391d8`, `38.24 tok/s`

## Section 3: Server benchmark at 4K, 16K, and 64K (baseline vs LiLiCorr DFlash)

### Plan (written before the run)

- **Scope**: same build (`work/build/lilicorr`) on `nemotron-bolt-74b-a9b-24gb`, 1 agent (`TONA_SEQS=1`), contexts
  `4096` (5 rounds: 1 prefill + 4 reuse), `16384` (5 rounds: 1 prefill + 4 reuse), and `65536` (4 rounds: 1 prefill +
  3 reuse), generating 256 tokens per round (`temperature = 0`, `enable_thinking = false`, same C++/HIP code-summary
  corpus `work/corpus/code.txt` and `MARGIN = 600` as `2026-11-27-mac-bolt-anchors.md` and
  `2026-11-28-mac-batch-multi.md`). Two arms per context:
  - `base`: no drafter (1.00 tokens/pass).
  - `lilicorr`: `--dflash NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr.gguf` (Metal DFlash + GPU LiLiCorr +
    calibrated `bolt_pass_costs()`).
  - Plus a 4K deterministic identity pair (`base-det` vs `lilicorr-det`, `TONA_DETERMINISTIC=1`, 2 rounds × 256 tokens)
    confirming bit-identical answer SHAs at ~3.5K depth.
  - Expected duration: ~25 to 35 minutes (mostly the two 64K prefills).
- **Expectation** (from the 3.5K pass-cost table, `2026-11-27-mac-attend-group.md`, `2026-11-28-mac-prefill-tiled.md`,
  and the short code-prompt check above):
  - **Base decode (no drafter):** 4K `19.5` to `21.5 tok/s` (previous `20.3`–`20.9`), 16K `17.0` to `18.8 tok/s`
    (previous `17.9`), 64K `10.0` to `13.5 tok/s` (previous `10.0` before grouped attention, higher with grouped
    attention).
  - **LiLiCorr decode (`--dflash`):** on code summarization prompts, expected acceptance `3.0` to `5.5` tokens/pass
    (verify pass `89`–`143 ms` + `14.5 ms` draft at 4K; plus KV attention overhead at 16K/64K):
    - 4K: `28` to `42 tok/s` (**+40 % to +100 %** over base)
    - 16K: `24` to `36 tok/s` (**+35 % to +95 %** over base)
    - 64K: `14` to `24 tok/s` (**+25 % to +85 %** over base; SWA-1024 caps DFlash attention cost, while target
      attention grows with context)
  - **Prefill:** base 4K `150`–`180`, 16K `145`–`170`, 64K `90`–`135 tok/s`; `lilicorr` within `−15 %` to `0 %` of base
    at 4K (1,024-token DFlash feature injection overhead is fixed, so < 4 % at 16K and < 1 % at 64K).
  - **Determinism:** `base-det` and `lilicorr-det` output SHAs must be identical on both rounds.
  - **Decision rule:** any context where `lilicorr` is slower than `base` in decode, or where `base-det` vs
    `lilicorr-det` SHAs differ, is a finding that blocks acceptance.
- **Active tooling**: `ab_load.LoadLog` beside every server start (`"top"` stripped before saving JSONL);
  `hw_report.py` and `quiet_check.py` before and after; no profiler; default env (`TONA_SEQS=1`, `TONA_DETERMINISTIC=1`
  only in the `-det` arms); `HOME` in `work/tmp/bolt-home`, `TMPDIR=/tmp`, port `8678`.

### Result (2026-11-28 21:47 to 22:18, 30.3 min)

Conditions (`2026-11-28-mac-bolt-lilicorr-logs/server/`): Apple M1 Max (10 threads, 32.0 GiB unified memory,
macOS 27.0.1), build `work/build/lilicorr` on `fb4803d2` (dirty tree); `hw_report.py` before: load average
1.54 / 2.80 / 2.78, other programs 6.6 % of all threads; after: load average 1.32 / 1.05 / 1.09, other programs 9.0 %
of all threads. Quiet check before (21:47:37): **ok**; after (22:17:55): **warning** (other programs 9.4 % CPU).
`ab_load` sums per server start: other programs 8.0 to 11.1 % of one core, our server 94.1 to 97.6 % of GPU time
(other GPU 0.3 to 1.0 %), `warning_share` 0.0, `battery_share` 0.0, swap-ins at most 0.5 MB, page-ins 16 to 1,296 MB;
`backup_share` 0.0 for all 4K/16K and 64K-base starts, 0.46 during 64K-lilicorr and 1.0 during 4K-det (decode spread
across reuse rounds remained <= 0.11 %). Raw logs, `runs.jsonl` (`"top"` stripped), and test conditions in
`2026-11-28-mac-bolt-lilicorr-logs/server/`.

Reuse decode rates are medians (min–max) over the reuse rounds (4 rounds at 4K and 16K, 3 rounds at 64K; 256 tokens
each); prefill is round 0.

| Context | Prompt | Base decode (tok/s) | LiLiCorr decode (tok/s) | Decode gain | Tokens/pass | Base / LiLiCorr prefill (tok/s) | Plan |
|---|---:|---:|---:|---:|---:|---:|---|
| 4K | 3,377 | **20.74** (20.68–20.83) | **25.08** (25.07–25.09) | **+20.9 %** | 2.81 | 165.1 / 164.8 (−0.2 %) | base in plan; LiLiCorr below (28–42) |
| 16K | 15,546 | **18.14** (18.09–18.19) | **22.30** (22.30–22.32) | **+22.9 %** | 3.00 | 156.3 / 156.2 (−0.1 %) | base in plan; LiLiCorr below (24–36) |
| 64K | 64,883 | **12.93** (12.93–12.95) | **13.39** (13.38–13.39) | **+3.5 %** | 3.08 | 119.9 / 119.9 (0.0 %) | base in plan; LiLiCorr below (14–24) |
| 4K (`TONA_DETERMINISTIC=1`) | 3,377 | 20.97 (r1) | **22.04** (r1) | **+5.1 %** | 3.00 | 165.4 / 164.7 (−0.4 %) | **SHAs bit-identical** (`e4f7c81148aff9ac`) |

Note on interactive code generation (Section 2 check, 42-token prompt, 128 tokens): LiLiCorr accepted `4.27`
tokens/pass and reached **`38.24 tok/s`** (**+84 %** over 4K base; identical SHA `bdc4f89aa14391d8` across base,
GPU-det, CPU-det, and default MMA).

Read against the plan:

- **All three contexts are faster with LiLiCorr than without, prefill is unchanged (−0.2 % to 0.0 %), and
  `TONA_DETERMINISTIC=1` is 100 % bit-identical at 4K depth (`e4f7c81148aff9ac` on both rounds).** Base decode and
  prefill land inside the planned ranges at every context.
- **Finding 1 (4K and 16K LiLiCorr decode below plan: 25.08 / 22.30 vs 28–42 / 24–36 tok/s):** the code-summary
  workload (`enable_thinking = false`, prose bullet-list summary) yielded `2.81` to `3.00` tokens/pass (at the bottom
  of the planned `3.0`–`5.5` acceptance range, compared to `4.27` tokens/pass and `38.24 tok/s` on code generation).
  At `2.81`–`3.00` tokens/pass and `14.5 ms` draft + `97`–`120 ms` verify, decode is `25.08 tok/s` (+20.9 %) at 4K and
  `22.30 tok/s` (+22.9 %) at 16K.
- **Finding 2 (64K LiLiCorr gain narrows to +3.5 %, 13.39 vs 12.93 tok/s, despite 3.08 tokens/pass):** at 64,883
  positions, 1-token base decode takes `77.3 ms` (`48.3 ms` weights + `29.0 ms` KV attention over 1.04 GB f32 KV).
  With LiLiCorr, `3.08 / 13.39 = 230.0 ms/pass` (`14.5 ms` draft + `215.5 ms` verify). `attend_gpart_plain` launches
  one separate KV scan per token in the verify block (`MTLSizeMake(parts, nkv, s.nb)`), reading the 1.04 GB KV cache
  `nb` times (`~5 × 29 ms = 145 ms`), while `bolt_pass_costs()` uses the 3.5K cost table. Sharing a single KV read
  across the `nb` tokens of a verify pass (next Metal optimization) has a ceiling of `~131 ms` verify + `14.5 ms`
  draft = `~21 tok/s` (+63 %) at 64K for the same `3.08` tokens/pass.

## Prior art

Change type: `backend`

- [DFlash: Block Diffusion for Flash Speculative Decoding](https://arxiv.org/abs/2602.06036), status: read. Adopted:
  5-layer block-diffusion target-feature-conditioned drafter (`fc`, `enc.output_norm`, target-layer tapping, SWA KV
  injection, non-causal block attention, target LM head).
- [NVIDIA Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr GGUF / llama.cpp DFlash & LiLiCorr support](https://github.com/ggml-org/llama.cpp/pull/22003),
  status: read (Phase 1a CPU oracle merged in `aded70d2`). Adopted: 2-layer 56-node LiLiCorr lattice correlator
  with `attn_sinks`, 9-row `g_p` anchor ring, and 7 × 8 greedy lattice walk on Metal GPU; `TONA_LILICORR_CPU=1`
  fallback to `cpu/ref_lilicorr.cpp`.
- `docs/backends/metal.md` and `engine/backend/metal/AGENTS.md`: Metal backend conventions (single command buffer per
  decode/draft pass, `mvm_*` half-MMA kernels gated by `TONA_METAL_MMA` and disabled under `TONA_DETERMINISTIC=1`,
  Rule-3 10K NLL/KL check for non-bit-exact kernels).

Search: tools/papers/scan.py topics v1; topics: speculative-decoding, metal-backend; terms: "DFlash", "LiLiCorr",
"NVFP4"; window: 2025-11-28..2026-11-28 (12 months); sources: arXiv, GitHub PRs and issues, research/papers.md,
docs/backends/.
