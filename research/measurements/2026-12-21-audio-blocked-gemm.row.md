date: 2026-12-21
question: Audio models on the blocked AVX-512 GEMM (#1579): wall time per audio second of `cohere-transcribe-2.0` and `parakeet-ultra` (Q8_0), main against the change
setup: Ryzen 9 9950X CPU (8 threads), `google/fleurs` 30 DE + 30 EN, language automatic, 5 alternating passes per arm
result: `cohere-transcribe-2.0` 0.0557 vs 0.0555 s/s (-0.3%, equal); `parakeet-ultra` 0.0186 vs 0.0169 s/s (-8.9%); transcripts, word times and diarization spans byte-identical
file: research/measurements/2026-12-21-audio-blocked-gemm.md
