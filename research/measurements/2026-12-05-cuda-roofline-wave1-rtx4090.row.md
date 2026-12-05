date: 2026-12-05
question: CUDA Roofline Wave 1 (`sm_89+` FP8 E4M3 prefill, `IQ1_M`, Kolibri 1.1 batched prefill/GQA-12/bitwise NVFP4/CUDA Graph, Ministral 3 GQA-4/FP8, Bolt/Inkling FP8) on RTX 4090 (#350)
setup: RTX 4090 24 GB (`cuda-sm89`), 3-round interleaved A/B (`tona-cuda-bench --gen 128 --widths 1 --prefill-rounds 1`), `ctest -L gpu` + `test_cuda_deltanet`, `tona-check`, Rule 3 4K NLL gate across all 5 models
result: `ctest` 12/12 pass, Rule 3 4K NLL pass on Ministral 3 (`+0.0054`), Bolt (`-0.0022`), Inkling (`+0.0024`), FP8 dropped on Kolibri/Ornith; Ministral 3 4K prefill 3,538 -> **6,033 tok/s** (+70.5 %) / decode 66.20 -> **84.49 tok/s** (+27.6 %); Kolibri 1.1 `IQ2_XS` 4K prefill 77 -> **3,681 tok/s** (47.8x) / decode 13.70 -> **98.08 tok/s** (7.16x, **151.85 tok/s** @ 512p); Bolt 4K prefill 5,048 -> **5,763 tok/s** (+14.2 %); Inkling 4K prefill 5,546 -> **5,988 tok/s** (+8.0 %); Ornith 0.0 % regression
file: 2026-12-05-cuda-roofline-wave1-rtx4090.md
