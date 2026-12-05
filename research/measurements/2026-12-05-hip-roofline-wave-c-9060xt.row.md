date: 2026-12-05
question: HIP Roofline Wave C (Inkling verify split-K WMMA + fused verify + DSpark hipGraph/GQA + chunk 2048/FP8 core/GPU MoE scatter; Bolt LiLiCorr Ozaki-2 WMMA + 80% drafter loan cap; Ministral 3 prefill sync; Ornith opt-in MTP Q2_0) on RX 9060 XT
setup: RX 9060 XT (gfx1200, 16 GB VRAM, 64 GB RAM), ROCm 10.1, 3 interleaved rounds via tona-server + exact 4K tona-logits-dump across all 6 models
result: Inkling + DSpark short decode 74.42 -> 91.86 tok/s (+23.4%), 6.2K decode 56.93 -> 70.38 tok/s (+23.6%), 6.2K prefill 2,031 -> 2,286 tok/s (+12.5%, 4K 2,369 tok/s), Rule 3 NLL +0.00041 PASS; Bolt + LiLiCorr 5.5K prefill 1,728 -> 2,098 tok/s (+21.4%, 4K 2,158 tok/s), decode 48.77 tok/s (+3.1% short, bit-exact); Rule 1 counter-checks (Ornith, Ministral 3, Kolibri IQ2_XS, Coder) zero regressions; Ministral 3 synced 4K prefill 2,304 tok/s
file: research/measurements/2026-12-05-hip-roofline-wave-c-9060xt.md
