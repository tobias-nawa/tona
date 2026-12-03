date: 2026-11-02
question: How long do the golden checks take when the model loads once per check instead of once per prompt (#90), and is the output the same?
setup: golden.sh old (process per prompt) against new (`ie-gpu-gen --prompts-file`), big model, 1 to 2 runs each, plus the 13K prefill profiled once (`IE_MEGA_PROF=1`)
result: gpu 68 -> 29 s, cpu plan 68 -> 28 s, dflash prefill 27.9 -> 27.6 s, prefill 359.6 -> 359.1 s (unchanged: one prompt), server 105 s; all five 631 -> 548 s; every output identical to the references, also with a warm expert cache and in reverse prompt order. Golden prefill: 17 s load, 13,328 passes of 25.4 ms (94 %), 64 decode tokens 37.6 tok/s decode
file: research/measurements/2026-11-02-golden-loads.md
