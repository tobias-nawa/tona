date: 2026-12-23
question: Why does a 16 GB AMD card lose 15 to 23 percent of its speed at a context of 131,072 and more, and what did the HIP planners not count (#1636)?
setup: RX 9060 XT (`gfx1200`, 15.9 GiB), Ryzen 9 9950X, Fedora 44; Inkling 2 Mini IQ3_S with the DSpark drafter, packed 4-bit rows, one 16K prompt, one start per context, noisy machine (other programs held 0.8 to 1.1 GiB of VRAM)
result: decode 33.4 ms per pass up to 114,688 context (60.4 tok/s, prefill 2,227 tok/s), 40.9 ms at 131,072 (49.8 tok/s, prefill 1,772) with the card full and engine buffers in system memory; hipMemGetInfo does not count the desktop (1,123 MiB); 723 MiB between requested bytes and the card, about 517 of it rounding to 2 MiB; the acceptance runs after the fix are -: not measured
file: research/measurements/2026-12-23-hip-vram-accounting.md
