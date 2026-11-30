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
it). Three arms, B=1 (one conversation), temperature 0, 256 decode tokens, a distinct first character per run so each run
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

## Test conditions

```text
- CPU: AMD Ryzen Threadripper 1920X 12-Core Processor, 12 cores / 24 threads
- GPU: NVIDIA GeForce RTX 3090 Ti, 24.0 GiB VRAM, 0.0 GiB held by others before the run
- RAM: 125.7 GiB, 121.4 GiB available before the run
- OS: Ubuntu 24.04.5 LTS, kernel 6.8.0-147-generic (x86_64); container on a shared cloud host
- Driver and toolkit: cuda 13.2, nvcc 13.2, NVIDIA driver 595.112.07; host code g++-14, `-DTONA_PORTABLE_X86=ON`, sm_86
- TONA_* variables: TONA_BACKEND=cuda, TONA_SEQS=1 (speed runs); TONA_DETERMINISTIC=1 in the correctness runs only
- Quiet check before (13:03): ok; after (13:15): ok
- Commit: c3c1dd85 (branch feat/cuda-lilicorr on feat/cuda 49a38716), clean checkout built on the VM
```

## Correctness

| Check | Result |
|---|---|
| `test_cuda_lilicorr` (scorer vs `ref::LiLiCorr`, F32 and NVFP4 weights, ties, NaN logits) | ok (candidates, tokens equal; scores and probabilities within 1e-4) |
| `TONA_DETERMINISTIC=1`, output SHA-256 plain vs dflash, 5 prompts (47, 48, 1948, 2140, 14511 prompt tokens, 256 tokens) | 5 of 5 equal (`bdb7b7e5...`, `51cca314...`, `36498421...`, `4c2844e8...`, `8e6a066b...`) |
| same with `TONA_LILICORR_CHECK=1` (GPU scorer vs CPU scorer on the same backbone output, every draft) | 5 of 5 equal; `LILICORR_CHECK` mismatch lines: 0 |
| same with `TONA_LILICORR_CPU=1` (CPU scorer) on 3 prompts | SHAs equal to the GPU scorer's |
| tokens per pass under `TONA_DETERMINISTIC=1` (width cap 4) | 3.66 code, 2.97 prose, 2.43 code 2K, 2.88 prose 2K, 2.71 code 16K, identical for GPU and CPU scorer |

Not checked: the backbone (5 drafter layers, injection, ring) against `ref::DFlash::draft` op by op. It is covered by the
end-to-end results above (a wrong backbone would lower the acceptance, and the CPU scorer takes the GPU backbone's output);
a CPU-side drafter run with injected features is open.

## Results

B=1, decode tok/s (`timings.predicted_per_second` of the server), 6 runs per cell (2 server starts, 3 requests each, order
plain, hist, dflash and then reversed), mean (min-max); tokens per pass is the mean of the server's log line. 256 decode
tokens, `--ctx 20000`, 496 of 496 expert slots resident in every arm.

| Workload (prompt tokens) | plain | hist | dflash | gain vs plain | tokens per pass |
|---|---|---|---|---|---|
| code (47) | 90.0 (89.7-90.3) | 90.1 (89.7-90.5) | **178.6** (177.2-181.0) | **+98 %** | 5.78 |
| prose (48) | 89.2 (88.7-89.6) | 89.5 (89.0-90.0) | **123.7** (119.4-130.8) | **+39 %** | 3.70 |
| code 2K (1,948) | 87.4 (86.7-87.8) | 87.6 (86.9-88.2) | 88.2 (81.2-96.1) | +1 % | 2.66 |
| prose 2K (2,140) | 87.8 (87.6-88.1) | 87.8 (87.6-88.1) | **103.5** (102.0-106.4) | **+18 %** | 3.21 |
| code 16K (14,511) | 82.9 (82.5-83.3) | 82.8 (82.3-83.3) | **95.5** (92.5-98.8) | **+15 %** | 3.14 |
| prose 16K (15,190) | 82.6 (82.5-83.1) | 83.1 (82.7-83.4) | **96.4** (90.9-102.3) | **+17 %** | 3.31 |

"code 2K" and "code 16K" ask for a summary of C++ source, "prose" workloads are explanation and rewriting prompts; the
short prompts are a code-generation and an explanation prompt (`bench.py` in the raw data folder is not tracked).
Raw per-run lines: `work/results/rtx3090ti/2026-11-29-lilicorr/matrix/bench.txt` (ignored folder).

Drafter wall time per draft (injection of the last pass, block of 8, scorer, copies; `TONA_DRAFT_PROF=1`, build with that
switch): **7.1 ms** (prose, 48-token prompt) to **8.7 ms** (2K code). A draft-and-verify cycle is about 30 ms (tokens per pass divided by decode rate);
the remainder after the draft is the verify pass, 16-22 ms by the bandwidth-scaled pass-cost table (not measured per width); one plain pass takes 11.1 ms.

VRAM: 24.45 GB in use with the drafter (23.35 GB without), 496 of 496 expert slots in both. Prefill and the drafter ring
after a prefill were not measured separately (see open points).

## Findings

- The expectation held for the short prompts (code 150-190, prose 120-150 tok/s) and missed for long ones: at 2K and 16K
  tokens per pass drops to 2.7-3.3 and the cycle stays at about 30 ms, so the gain falls to +1 to +18 %. The draft cost is
  as planned (7-9 ms); the cycle minus the draft leaves 21-23 ms for the verify pass against 11.1 ms for a single token, which
  caps the gain (per-width pass times were not measured). Code 2K is the worst cell because the summary prompt is low in repeats and the acceptance drops (2.66).
- Planner: with the whole drafter estimate added to the VRAM reserve the 24 GB card fell from 496 expert slots to 240
  (0.6 GB pinned) although everything fits. The reserve now takes the estimate minus 192 MiB; decode was the same in both
  layouts (178 tok/s code), so this is a footprint fix, not a speed one.
- 'hist' (history drafts of the stock server) gives nothing on these prompts (1.00 tokens per pass), as on the HIP build.
- Without `TONA_DETERMINISTIC=1` the speed runs were not compared by output hash across arms; only the deterministic runs are.

## Open points

- Prefill speed with the drafter (feature taps, injection of the last 1,024 positions) and the stash/unstash round trip of
  the drafter ring have no measurement of their own; they ran inside the server runs above (cold prompts up to 15K tokens)
  and were not compared with a drafter-less prefill.
- Backbone against the CPU drafter op by op (see Correctness).
- `PassCosts` for the drafter (`dflash_pass`, `dflash_drf`) are scaled from the 5060 Ti table by memory bandwidth
  (`cuda_pass_costs_nemotron_h`); the measured draft time (7-9 ms) is within 15 % of the 8.4 ms the table gives here.
- One drafter slot only (`TONA_SEQS=1`); another value stops with an error.
