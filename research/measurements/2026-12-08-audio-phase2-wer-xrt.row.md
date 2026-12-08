date: 2026-12-08
question: Audio Phase 2 (#47): symmetric DE/EN speech-to-text WER, CPU xRT, and peak RSS across `parakeet-ultra`, `cohere-transcribe-2.0`, and `parakeet-primeline` (Q8_0) plus `nemotron-3-diarization` via `libtranscribe.so` v0.6.0
setup: Ryzen 9 9950X CPU (8 threads, `GGML_VK_VISIBLE_DEVICES=""`, `--isolate`), `google/fleurs` test split (30 DE 435.5 s + 30 EN 345.6 s) + 3-pass spread + 31.0 s 2-speaker diarization merge
result: `parakeet-ultra` 3.99% DE / 4.50% EN WER at 57.0x / 57.8x RT (1.41 GB RSS, default); `cohere-transcribe-2.0` 2.56% DE / 3.54% EN WER at 17.7x / 18.8x RT (2.69 GB RSS, high-accuracy alt); `parakeet-primeline` 6.13% DE / 5.04% EN WER at 59.8x RT (dropped); `nemotron-3-diarization` 174.2x RT, 222 MB RSS, 100% 2-speaker separation
file: research/measurements/2026-12-08-audio-phase2-wer-xrt.md
