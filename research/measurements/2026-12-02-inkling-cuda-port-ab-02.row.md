date: 2026-12-02
question: Does the Inkling-2-Mini CUDA port on the clean branch (perf/inkling-cuda) run as fast as the long branch (#49)?
setup: `tona-ik-dump --prefill` (batched) and `--time 64` (decode), long-branch binary against the branch binary, AB/BA over 3 rounds with one arm per GPU of the RTX 5060 Ti VM, chunk 2,048 (512 for the short prompt)
result: Prefill 1,631.1 against 1,625.3 tok/s (512 tokens, -0.4 %), 2,116.2 against 2,111.9 (4K, -0.2 %), 1,913.7 against 1,908.7 (32K, -0.3 %); decode 74.37 against 74.13, 71.73 against 71.45, 60.45 against 60.28 tok/s (-0.3 to -0.4 %); equal within the round spread (up to 1.6 %); quiet check ok
file: research/measurements/2026-12-02-inkling-cuda-port-ab.md
