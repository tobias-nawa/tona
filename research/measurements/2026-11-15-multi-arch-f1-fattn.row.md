date: 2026-11-15
question: Do the full-context attention steps (F1, #143) match the oracle to 262K positions, and how close are they to the bandwidth bound?
setup: `test_gpu_fattn` and `--bench` x 3, hd 256 and 128, decode per layer and pass of 1 token; prefill per token and layer
result: decode at 262K positions 2.6x (hd 256) and 4.0x (hd 128) the 315 GB/s time, above the 2x aim; at 2048 positions 6 % faster than the QSA path; prefill 3-6 % slower than the QSA kernel; all cases correct
file: research/measurements/2026-11-15-multi-arch-f1-fattn.md
