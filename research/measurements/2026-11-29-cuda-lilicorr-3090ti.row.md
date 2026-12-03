date: 2026-11-29
question: CUDA LiLiCorr DFlash drafter for Nemotron 3.5 Bolt 74B-A9B on RTX 3090 Ti 24 GB (`sm_86`, all 496 experts resident, B=1): bit-identical output plain vs dflash under `TONA_DETERMINISTIC=1` (5 prompts, GPU and CPU scorer), plain vs history drafts vs dflash
setup: `tona-server --dflash`, `--ctx 20000`, 256 decode tokens, 6 runs per cell
result: **decode:** short code `90.0` -> **`178.6 tok/s`** (+98 %, 5.78 tokens per pass), short prose `89.2` -> **`123.7`** (+39 %, 3.70), 2K prose `87.8` -> `103.5` (+18 %), 2K code `87.4` -> `88.2` (+1 %, 2.66), 16K code `82.9` -> `95.5` (+15 %), 16K prose `82.6` -> `96.4` (+17 %); drafter 7.1-8.7 ms per draft
file: research/measurements/2026-11-29-cuda-lilicorr-3090ti.md
