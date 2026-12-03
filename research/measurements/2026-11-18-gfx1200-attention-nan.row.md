date: 2026-11-18
question: Does our attention show the NaN and run-to-run variation of llama.cpp #32178, and does the VMM growth failure of #32350 touch our pool (#171)?
setup: correctness record, no speed: `test_gpu_fattn` (oracle), `test_gpu_fattn --stress 200` (4 shapes x 6 cases x 200 runs, bit comparison and NaN scan), `test_gpu_attn_wmma`, cross-check x 3 with `TONA_DETERMINISTIC=1`, `vmm_grow` at minimum and recommended granule; queue jobs beside another worker's GPU job, so no speed number
result: 0 NaN, 0 inf, 0 differing runs in 4,800 stress passes (ragged 75 / 76 tokens, 512 positions, groups of 8 and 16); oracle tests all ok; cross-check top-1 equal 6 of 6, worst relative deviation 7.46e-02, identical in 3 runs; VMM growth at nonzero offsets works at 4 KiB (10 steps) and 2 MiB (7 steps, then the micro's reservation ended), no #32350 failure; no fix needed
file: research/measurements/2026-11-18-gfx1200-attention-nan.md
