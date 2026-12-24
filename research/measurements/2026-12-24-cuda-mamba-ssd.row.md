date: 2026-12-24
question: Is the chunked Mamba-2 scan faster in the Bolt prefill on an NVIDIA card at the same likelihood?
setup: Bolt 74B-A9B on a 24 GB NVIDIA card, TONA_CTX_AUTO=1 at 262,144, 20K code prompt, prefill seconds of the first request of a fresh start, order A B B A A B (serial against chunked scan), no compiles beside the pairs except one start at load 9 to 10; quiet_check not run
result: prefill 14.5 / 14.4 / 14.5 s serial against 13.5 / 13.6 / 13.4 s chunked, 6.68% faster (interval 4.12 to 9.24%); likelihood on 5,127 positions -0.0003 nats per token (-0.0046 to +0.0039), cut invariance byte-equal; the chunked scan is the default
file: research/measurements/2026-12-24-cuda-mamba-ssd.md
