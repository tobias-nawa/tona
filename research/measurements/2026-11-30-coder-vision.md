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

R3 to R7: pending.
