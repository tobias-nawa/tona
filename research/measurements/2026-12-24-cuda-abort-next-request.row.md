date: 2026-12-24
question: After a client disconnects 5 s into a prompt of about 60,000 tokens, how long until the next small request is answered on an NVIDIA 16 GB card?
setup: RTX 5060 Ti 16 GB (sm_120, PCIe 4.0 x8), EPYC 7B13, 396 GB RAM, Ubuntu 22.04, driver 580.196.07, CUDA 13.5; `d6ae0af8`; `tools/kv_session_probe.py abort`, Inkling 2 Mini IQ3_S with drafter and Ornith 1.5 35B A3B, one run each
result: next request answered after 0.66 s (Inkling, 59,585-token prompt; 0.19 s when idle) and 0.35 s (Ornith, 60,585-token prompt; 0.30 s when idle); 0.04 s and 0.02 s on the request after that
file: research/measurements/2026-12-24-cuda-abort-next-request.md
