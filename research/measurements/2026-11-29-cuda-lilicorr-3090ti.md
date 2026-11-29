# LiLiCorr DFlash drafter on CUDA: Bolt 74B-A9B, RTX 3090 Ti (2026-11-29)

Plan first, results below. The VM is a shared cloud host (one tenant slot, other tenants on the machine unknown).

## Plan

**Question.** Does the CUDA port of the LiLiCorr DFlash drafter (`engine/backend/cuda/nh_draft*.cu`, `lilicorr.cu`) draft
like the CPU reference and the HIP version, and what does it do to Bolt decode on a 24 GB Ampere card?

**Decision per result.**
- Tokens differ from plain decode under `TONA_DETERMINISTIC=1`: the port is wrong, no speed numbers are published.
- `TONA_LILICORR_CHECK=1` reports a mismatch against `ref::LiLiCorr`: the scorer is wrong.
- Speed gain below +20 % on prose: the drafter cost is too high, profile before merging.

**Scope.** Bolt 74B-A9B (`NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf`) with `--dflash` (`...-LiLiCorr.gguf`), `tona-server`,
`--ctx 20000`, `TONA_SEQS=1`, `TONA_CUDA_PREFILL_MIN` at its default (64, tokens of `tona-check` and the server depend on
it). Three arms, B=1 (one conversation), temperature 0, 256 decode tokens, a distinct first characters per run so each run
is a cold prompt:

| Arm | Meaning |
|---|---|
| plain | `TONA_SPEC_OFF=1`: one token per pass, no drafter, no history drafts |
| hist | default server without `--dflash` (history drafts only) |
| dflash | `--dflash` LiLiCorr |

Workloads: code and prose at about 2K and about 16K prompt tokens (plus the short prompts), 3 runs each, arms in blocks
(AB order is not alternated: one server start per arm and workload block; the spread is within a start). About 25 min.

**Correctness.** `TONA_DETERMINISTIC=1`: output SHA-256 of plain and dflash equal on short and long prompts;
`TONA_LILICORR_CHECK=1` (GPU scorer against the CPU scorer on the same backbone output) and `TONA_LILICORR_CPU=1`
(CPU scorer kill switch); `test_cuda_lilicorr` (scorer against the CPU reference on F32 and NVFP4 weights, ties, NaN).

**Expectation.**
- Decode with dflash: 120-150 tok/s on prose, 150-190 on code (plain 89 tok/s, `research/measurements/2026-11-29-cuda-*`
  Bolt rows of the 3090 Ti). Source: the HIP version gave +31 to +36 % at 3.1-3.2 tokens per pass with a 24 ms pass and an
  11 ms draft; here the pass is 11 ms and the draft is expected near 5-8 ms (1.1 GB of weights at 1 TB/s plus the scorer),
  3.0-3.5 tokens per pass in prose. Tolerance: +-25 %.
- Tokens per pass 3.0-3.5 (HIP, vLLM reports 4.68 accepted at block 8).
- Prefill: a few percent slower (feature taps, window injection), less VRAM for experts if the drafter does not fit.

**Active tooling.** `TONA_VRAM_RESERVE_MB` unset (default), no profilers; `TONA_LILICORR_CHECK` and `TONA_LILICORR_CPU`
only in the correctness runs, never in speed runs. `tools/hw_report.py` and `tools/quiet_check.py` before and after.

