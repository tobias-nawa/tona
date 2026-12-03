date: 2026-12-02
question: Does the DeltaNet state update over 2 to 4 blocks per V head gain in the CUDA server decode of Ornith and the Coder on the current tree (#40)?
setup: `tona-server` code workload through `bench_server.py`, split on against off (`TONA_DN_SPLIT=1`), 3 rounds AB/BA, 1 cold + 5 warm requests per start, RTX 5060 Ti 16 GB (`sm_120`)
result: Ornith MTP 170.27 -> 172.51 tok/s (+1.3 %), plain 123.69 -> 123.91 (+0.2 %); Coder MTP 81.11 -> 81.49 (+0.5 %), plain 43.07 -> 43.05; `test_cuda_deltanet` bit-identical, server token SHA equal on both models; quiet check ok
file: research/measurements/2026-12-02-cuda-deltanet-rows.md
