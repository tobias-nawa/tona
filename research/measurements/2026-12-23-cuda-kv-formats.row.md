date: 2026-12-23
question: Does the packed 4-bit KV of Inkling (int4) cost decode or prefill speed on an NVIDIA card against the 8-bit rows (int8) with the DSpark drafter?
setup: RTX 5060 Ti 16 GB (sm_120, PCIe 4.0 x8), EPYC 7B13, 396 GB RAM, Ubuntu 22.04, driver 580.196.07, CUDA 13.5; Inkling 2 Mini IQ3_S with `--dflash`, ctx 90000, pass 1024, prompts 16K and 82,400 tokens with 300 decoded, A B B A, farm stopped and load below 10
result: decode at 82,400 tokens 74.0 ms per pass (int8) against 81.4 (int4), +10.0% slower with int4, spread 2% inside an arm; decode at 16K 35.9 against 38.7 ms per pass; prefill +0.6% and +1.3% for int4 (equal); outside the 3% limit, so int8 stays the CUDA default
file: research/measurements/2026-12-23-cuda-kv-formats.md
