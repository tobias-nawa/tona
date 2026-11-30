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

## Results

Not run yet.
