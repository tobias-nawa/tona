date: 2026-12-24
question: Where does the time of Ornith's long prefill on the RTX 5060 Ti 16 GB go at 32K and 128K prompt tokens, and how far is each part from the ceiling of the card?
setup: RTX 5060 Ti 15.9 GiB (PCIe 4.0 x8) on a rented machine, `0639e80a` CUDA with the stage timer, Ornith 1.5 35B A3B Q4_K_M with 128 expert slots per layer, 2,048-token passes, a cold prompt, two starts per length, a coverage job of another queue on the processors
result: prefill 32K 1,461 and 1,469 tok/s, 128K 816 and 812 tok/s (runs 0.5% apart); the wait of the compute stream for the PCIe expert copy 32.0% of the pass at 32K and 17.7% at 128K, flash attention 21.2% and 56.2% (15.6 TFLOP/s at 128K, 17% of the measured tensor peak of 93.2 TFLOP/s); copies run at 13.6 GB/s of the 14.1 GB/s link; the copy stream is busy 52% of the pass at 32K
file: research/measurements/2026-12-24-cuda-ornith-prefill-stages.md
