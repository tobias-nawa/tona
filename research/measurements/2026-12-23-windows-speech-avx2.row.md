date: 2026-12-23
question: Does the AVX2 path of the speech kernels on Windows (MSVC `/arch:AVX2`, shared ISA header) speed up transcription (#1638)?
setup: Windows virtual machine with 6 cores, MSVC build, `parakeet-ultra` Q8_0 through `tona-server` on the CPU, one WAV of 5.5 s, 3 runs each
result: request time 5.48, 5.45, 5.47 s before and 2.61, 2.69, 2.64 s after (2.1 times as fast, spread under 2%), same text
file: research/measurements/2026-12-23-windows-speech-avx2.md
