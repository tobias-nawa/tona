date: 2026-12-23
question: Does the K8V4 KV row format (keys 8 bit, values 4 bit) of Ministral 3 14B cost quality or speed on an NVIDIA card against int8?
setup: RTX 5060 Ti 16 GB (sm_120, PCIe 4.0 x8), EPYC 7B13, 396 GB RAM, Ubuntu 22.04, driver 580.196.07, CUDA 13.5; Ministral 3 14B Q4_K_M, no drafter, ctx 65536, prompts 16K and 60K with 300 decoded, A B B A, farm stopped and load below 10
result: decode NLL k8v4 minus int8 -0.0010 on code and +0.0006 on prose (intervals inside +-0.01); decode +0.15% at 16K and +0.78% at 60K, prefill +0.33% and +1.60% (all inside the 3% and 2% limits); K8V4 becomes the CUDA default
file: research/measurements/2026-12-23-cuda-ministral-k8v4.md
