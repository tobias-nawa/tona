# Image input for the Coder (Qwen3.8-Flash-Next GSQ-RCO IQ1_M), 2026-11-30 (#121)

## Plan

Written before the first run. Stages of 10 to 30 minutes; each is read before the next starts.

- Question: does the vision path of Ornith (#92) carry over to the Coder, and do text requests stay bit-identical?
  Decision: image support is shipped for the Coder if stages 1 to 4 pass; a speed run (stage 5) needs the coordinator's go.
- Facts checked before the code (no GPU):
  - Tower: `mmproj-Qwen3.8-Flash-Next-BF16.gguf` of the Coder repository, revision `bba88856f8c3c0c9e40e45f82d05e228b814ac43`,
    907,543,008 B, SHA-256 `b1a82259702816a5330d7bd7607cd9676b11780e79ff7348c21103ff3ce49bd0`. Same shape as Ornith's tower
    (27 blocks, 1152 wide, merge 2, no DeepStack); only the merger output differs (2560 against 2048).
  - PLE n-grams hash the id `ple.image_token_id` (248056) at image rows and in the context of the tokens after them;
    the indexer query rotates at the (t, h, w) of its token and a pooled key at that of its first member
    (llama.cpp `qwen4exp.cpp`, `llama-memory-hybrid-idx.cpp`; probe: 0 differences over a 32-token prompt).
- Stages:
  1. Unit tests without a model: `gpu_qsa_mrope` (identity, delta, axes, indexer and pool), ctest label unit. Expect all pass.
  2. Coder server with the tower: one image, greedy, `TONA_DETERMINISTIC=1`; the answer names the content. Also one text-only
     request: tokens identical to a base build (`origin/main`) with the same seed. Expect identical text tokens.
  3. Text goldens: `python3 tools/select_checks.py`, then the checks it asks for. Expect identical.
  4. Image quality: the 20 images of `bench/vision/` (`run_tona.py`), greedy, 48 tokens. Expect 17 to 20 of 20
     (llama.cpp with this tower and quant: 20 of 20, `2026-11-29-vision-yardstick-llamacpp.md`).
  5. Speed (text decode and prefill at 2K and 64K, `scripts/ab.py`): only after the coordinator's go.
- Active tooling: none (no `TONA_DIAG`, no profiler); the tower is streamed from host memory (default).

### Stages 3 to 7: what `tools/select_checks.py` asks for (C7: R3, R4, R5, R7), planned before they run

A = `origin/main` (`31226c28`, build in its own worktree), B = `feat/coder-vision`. The Coder kernels are not ISA-identical
(the QSA prep op reads the M-RoPE delta of the pass), so speed is measured, not argued.

| Stage | What | Queue kind | Size arithmetic | Expectation (source) |
|---|---|---|---|---|
| R3 | `scripts/gpu-status.sh --own --keep-going` (gpu, cpu plan, prefill, prefill dflash, server; 346 s) | gpu | one run | all identical to `work/golden/` (text path: no axes, delta 0, the old kernels) |
| R4 | `ab.py --workload mid,long`, `TONA_DETERMINISTIC=1` both arms, 2 rounds AB/BA | gpu | per start: load 20 s, 30K prefill about 10 s, 130K prefill about 50 s, 400 decode tokens; 2 arms x 3 min + warm-up: about 20 min | output SHAs equal in all rounds and equal to `bench/sha.toml` (same text path, same arithmetic) |
| R5 | (first) `ab.py --workload server --targets 2000:400,64000:200`, ctx 262144, default MTP drafter; then `--workload set` | exclusive | server: per start load 20 to 60 s, 2K prefill under 1 s, 400 decode at about 60 tok/s 7 s, 64K prefill about 25 s, 200 decode 4 s: about 1.5 min per start, 2 arms, 2 to 6 rounds: 10 to 25 min; set: 14 requests about 6 min per start, 2 to 4 rounds: 25 min | decode and prefill of B against A within -0.5 .. +0.5 % (source: one 8-byte read per prep op, `2026-11-30-vision-mrope-compile-time.md`: -0.17 % median on Ornith) |
| R7 | order in the night, all exclusive: (1) `bench/needle --hard` at 128K, 1 text per arm (about 5 min per arm); (2) `ab.py --workload huge`: one server start per arm at ctx 1048576, `TONA_SEQS=1`, requests of 512K and 1M, 200 decode tokens each, one run per arm, repeated on a deviation | exclusive | huge per arm: prefill 512K at about 1,500 tok/s = 350 s, prefill 1M at about 1,100 tok/s = 950 s, 2 x 200 decode tokens at about 57 tok/s = 7 s, load 60 s: about 28 min per arm (c4 of `2026-11-26-scale-run.md`), 2 arms about 1 h, a repeat doubles it | hit rate equal within the pairwise spread of the needle set; prefill 512K / 1M 1,430 to 1,540 / 1,000 to 1,180 tok/s and decode 58.5 to 63.5 / 54.5 to 59 tok/s in both arms (same source), B within -0.5 .. +0.5 % of A; answer SHAs under `TONA_DETERMINISTIC=1` equal in both arms (c4: 512K `32e65dd9bc402413`, 1M `dc6c12a50914afe6`) |

Active tooling: none (`TONA_DIAG` off, no profiler); `TONA_DETERMINISTIC=1` in R3 and R4 only. `tools/quiet_check.py` before and after every
exclusive run; a warning is reported with the available resources, not fixed by closing programs unasked.
Rule: a text-path decode or prefill drop outside the spread is a blocker, reported with its cause.

## Results

### Stage 1 and 2 (no speed claim)

- `gpu_qsa_mrope` (new indexer case: identity triples, delta against cache index, one axis against the mixed run): ok.
- Server (Coder IQ1_M, tower streamed from host memory, ctx 32768, `TONA_DETERMINISTIC=1`): `chart-bar-months` answered "Sep" and the title
  "Monthly revenue (k EUR)"; 504 prompt tokens, 0.7 s prefill (one request, no speed claim).
- First server run crashed at the first image (segmentation fault in `deq_iq4_xs`): the MTP prefill looked up the embedding table with a virtual id.
  Fixed (`Mega::embed_row` for virtual ids in the MTP input), which also gives the MTP KV the same RoPE positions as the trunk.

### Stage 4: image quality, 20 images of `bench/vision/`

20 of 20 correct (`2026-11-30-coder-vision-tona.jsonl`), 227 to 478 image tokens per image, greedy, 48 tokens, one round. Expectation was
17 to 20 of 20: inside. llama.cpp with the same tower and quant: 20 of 20 (`2026-11-29-vision-yardstick-llamacpp.md`). Not a speed claim.

### Stage 3 (R3): text goldens

First head `d1c9096e`: gpu, cpu plan, prefill, prefill dflash identical; golden server: case `ssd` failed at a server restart (GTT out of memory while another
worker's server still held the memory: the worktree had its own lock file, so the run was not queued behind it). Repeated through the shared queue:
`ssd-1`, `ssd-2` identical. Final head `126a3e53`: `scripts/gpu-status.sh --own` (not posted): golden identical (prefill dflash; gpu; cpu plan; server; prefill).

### Stage 4 (R4): bit-equality against `origin/main` (head `d1c9096e`)

`TONA_DETERMINISTIC=1`, workloads mid and long, 2 rounds AB/BA: output SHAs equal in both arms and equal to the reference of main
(30K `ee58880d3f5b558f`, 130K `7d2996546076d1b0`); expert hits and misses and tokens per pass equal. The speed columns of this run are no claim
(`quiet_check` said "do not measure" before it: 14.8 GiB VRAM held by others).

### Stage 5 (R5): speed against `origin/main`

First head `d1c9096e` (the prep op read the M-RoPE delta from `MegaParams` in the shared kernel), `ab.py` workload `server`, targets `2000:400,64000:200`,
ctx 262144, 6 rounds AB/BA: **decode after 64K: A 71.3 (70.6-71.5), B 68.0 (67.2-68.8) tok/s = -4.47 % [-5.32, -3.63], B slower.** Tokens per pass, expert hits
and SHAs were equal, so the loss was kernel time. Cause tested with a build with the read replaced by 0 (`rd = 0`, same head otherwise), 6 rounds at 64000:200:
decode A 74.4 (73.1-74.6), B 74.2 (72.5-74.6) = -0.17 % [-1.95, +1.61]: the read of two `MegaParams` fields per prep op, in a kernel that
spills (`engine/gpu/mega_kernel.h`, `2026-10-28-mega-spills.md`), caused it.

Fix (head `126a3e53`): the prep op with M-RoPE is a second instantiation of `k_mega` (`Qwen4ExpProfile<L, true>`, 256-expert unit only), chosen by
`Mega::launch_program` only when a sequence of the pass has a delta; the text instantiation calls the original code. `scripts/isa-diff.py` against
`origin/main`: all 12 `k_mega` of the Coder (3 widths x 2 Q6 layouts, 256 and 512 experts), `op_qsa_prep` and `k_qsa_prep` are instruction-identical once the
PC-relative literals (`s_add_co_u32 sN, sN, 0x...`) are masked; Ornith and Bolt kernels were never different. Added: 6 `k_mega<.., true>` and `op_qsa_prep<true>`.

Confirmation on `126a3e53`, 4 rounds AB/BA, `quiet_check` warning before (swapping, 59 pages in 1 s), ok after:

| Metric | A (`origin/main`) median (range) | B median (range) | B against A, mean [CI] |
|---|---|---|---|
| decode after 64K | 71.2 (70.6-71.5) | 70.9 (69.9-71.4) | -0.47 % [-1.02, +0.08], within -0.5 .. +0.5 % |
| prefill after 64K | 1,984 (1,978-1,995) | 1,988 (1,984-1,994) | +0.16 % [-0.44, +0.76] |
| decode after 2K | 76.5 (68.9-76.8) | 76.4 (75.3-76.6) | +2.26 % [-4.6, +9.1], open |
| prefill after 2K | 1,167 (1,119-1,464) | 1,127 (1,083-1,212) | -6.26 % [-22.1, +9.6], open |

The 2K rows are open because A alone jumps between about 1,150 and 1,480 tok/s (state of the GPU or the expert cache; the same jump appeared in A in the first
R5). Repeated with 8 rounds at 2000:400 (`quiet_check` warning before and after, swapping 13 and 1 pages in 1 s): decode after 2K A 76.4 (75.1-77.4), B 76.7
(75.4-77.4) = +0.22 % [-1.43, +1.87]; prefill after 2K median A 1,159, B 1,180 tok/s (+1.8 %), mean +2.29 % [-12.1, +16.7]; the outliers
(A round 2: 1,475; B round 1: 1,435) fall on both arms and B is nowhere systematically below A.

### Stage 5b: decode on the M-RoPE instantiation

Same server (Coder, tower streamed, ctx 32768, `TONA_DETERMINISTIC=1`), greedy, 200 tokens, three requests each: after the chart image (504 prompt tokens, M
kernel) 77.2 / 75.9 / 80.4 tok/s at 2.9 tokens per pass; after a text prompt (343 tokens, text kernel) 66.5 / 72.1 / 70.4 tok/s at 2.5 tokens per pass. The M
kernel is not slower; the difference is the content (draft acceptance). `quiet_check` warned before (2 pages in 1 s) and after (180 pages in 1 s): a hint, no claim.
Image quality on the final head: 20 of 20 (`2026-11-30-coder-vision-tona-final.jsonl`).

### Stage 7 (R7): long context

`bench/needle --hard` at 128K (131,072 tokens), `TONA_SEQS=1 TONA_PROMPT_RAM_GB=0`, ctx 140,000, one server start per arm, `origin/main` against `126a3e53`:
120 paired needles (single 60, multi 60): 59 both right, 61 both wrong, 0 only A, 0 only B (+0.0 pp, McNemar p = 1.0); hit rate 49 % (`off` of the needle README: 50 %).
`ab.py --workload huge` (512K and 1M): see below.

R7 huge (`ab.py --workload huge`, ctx 1,048,576, `TONA_SEQS=1`, `TONA_DETERMINISTIC=1`, 2 rounds AB/BA = 80.5 min; the plan said one round per arm, but `ab.py` needs at least 2 rounds). `quiet_check` warning before (load 8.3, swapping 54 pages in 1 s) and warning after (1.4 GiB VRAM held by others, swapping 45 pages in 1 s): not strictly quiet.

| Metric | A (`origin/main`) median (range) | B (`126a3e53`) median (range) | B against A, mean [CI] | Expectation |
|---|---|---|---|---|
| decode after 512K | 60.6 (60.5-60.8) | 60.8 (60.7-60.9) | +0.27 % [-0.68, +1.23] | 58.5-63.5, within |
| prefill after 512K | 1,541 (1,515-1,567) | 1,566 (1,566-1,567) | +1.66 % [-0.51, +3.83] | 1,430-1,540, B above the band |
| decode after 1M | 57.3 (56.8-57.8) | 57.1 (56.6-57.6) | -0.38 % [-2.48, +1.72] | 54.5-59, within |
| prefill after 1M | 1,146 (1,094-1,199) | 1,199 (1,199-1,199) | +4.81 % [-0.75, +10.36] | 1,000-1,180, B above the band |

Output SHAs equal in both arms and equal to the plan: 512K `32e65dd9bc402413`, 1M `dc6c12a50914afe6`; tokens per pass equal (2.78 and 3.12). Both prefill rows are findings against the plan (above the band, B faster); A's own rounds differ by 3.3 % and 9 %, and B's two rounds agree within 0.1 %, so this is A's spread, not a gain of B (text kernels are instruction-identical). Expert hits and misses differ between A's rounds (76,148 / 74,727 at 512K); B's rounds are equal.

> Note (#1637): `bench/needle` was changed after this was measured (neutral wording, one independent request per question, larger token limits, outcomes counted apart). Needle hit rates in this file are not comparable with runs of the changed test; the numbers above are unchanged.
