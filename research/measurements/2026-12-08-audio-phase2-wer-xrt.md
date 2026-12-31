# Audio Phase 2: Symmetric DE/EN Speech-to-Text and Diarization Benchmark (#47)

Date: 2026-12-08

## Plan (written before the run)

- **Decision served:** Select Tona's default fast speech-to-text model and high-accuracy multilingual alternative, and verify `nemotron-3-diarization` CPU speed, peak RSS, and 2-speaker turn merge accuracy so the `transcription` task can move from `coming` to `available` in `data/modeldb/offer.json` and `README.md`.
- **Scope:**
  - Three Q8_0 ASR models via pinned `handy-computer/transcribe.cpp` `v0.6.0` (`libtranscribe.so`, CPU backend `libggml-cpu-zen4.so`):
    1. `parakeet-ultra` (`parakeet-ultra-Q8_0.gguf`, 740.4 MB, CC-BY-4.0)
    2. `parakeet-primeline` (`parakeet-primeline-Q8_0.gguf`, 739.5 MB, CC-BY-4.0)
    3. `cohere-transcribe-2.0` (`cohere-transcribe-2.0-Q8_0.gguf`, 2,352.4 MB, Apache-2.0)
  - One Q8_0 diarization model via `include/transcribe/diarize.h`:
    4. `nemotron-3-diarization` (`Nemotron-3-Diarization-Q8_0.gguf`, 108.7 MB, OpenMDW-1.1)
  - Symmetric evaluation set from `google/fleurs` test split (parallel utterance IDs, 16 kHz mono 16-bit PCM WAV):
    - German (`de_de`): 30 utterances, 435.54 s total (min 5.10 s, max 46.50 s)
    - English (`en_us`): 30 utterances, 345.62 s total (min 3.96 s, max 29.30 s)
  - Speed spread: 3 repeated timing passes on the first 5 German utterances per ASR model (reporting median and min..max xRT) plus the full 60-utterance accuracy and throughput pass, each model run in an isolated child process (`--isolate`) for exact peak RSS.
  - Diarization test: 3 repeated timing passes on a 31.04 s synthetic 2-speaker clip (DE speaker + 0.5 s silence + EN speaker) merged with `parakeet-ultra` word timestamps using Tona's deterministic overlap algorithm.
- **Size arithmetic:** 30 utterances per language gives ~550 to 700 reference words per language (binomial SE ~0.8 to 1.0 percentage points near 4% WER), large enough to separate a >=2 pp WER gap across models while completing in ~2.5 minutes wall time (~781 s audio x 3 models at ~12x to 40x RT plus 3-pass spread checks).
- **Expectations (with tolerance):**
  - `parakeet-ultra` Q8_0: DE WER 4.0%..7.0%, EN WER 3.5%..6.5%, CPU speed (8 threads) 25x..70x RT, isolated peak RSS 1.0..1.6 GB.
  - `parakeet-primeline` Q8_0: DE WER 4.5%..8.0%, EN WER 4.0%..7.0%, CPU speed (8 threads) 25x..70x RT, isolated peak RSS 1.0..1.6 GB.
  - `cohere-transcribe-2.0` Q8_0: DE WER 2.5%..5.5%, EN WER 2.5%..5.5%, CPU speed (8 threads) 8x..25x RT, isolated peak RSS 2.5..3.5 GB.
  - `nemotron-3-diarization` Q8_0: CPU speed (8 threads) 40x..200x RT, isolated peak RSS 200..450 MB, detects 2 speakers with 100% turn separation before and after the silence boundary.
  - Source of expectations: `handy-computer/transcribe.cpp` validation docs plus single-thread smoke verification (`9.04x` RT for `parakeet-ultra`, `3.08x` RT for `cohere-transcribe-2.0`, `26.44x` RT for `nemotron-3-diarization`).
- **Active tooling and environment:** `work/tmp/bench_audio_phase2.py --isolate --backend cpu --threads 8 --spread-runs 3`, `GGML_VK_VISIBLE_DEVICES=""` (forces CPU-only execution without touching GPU VRAM), no profiler or sanitizer active.

### Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0% busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 2.02 GiB held by others before the run, 0% busy before the run
- RAM: 60.5 GiB, 51.2 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.16.26385-0000000
- TONA_* variables: none set (`GGML_VK_VISIBLE_DEVICES=""` set for CPU-only isolation)
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 0.42, 2.22, 2.87
- CPU use by other programs over 0.5 s: 0.1% of all threads, swap in use 7.93 GiB
- sandbox: no
- Commit: `2d947daa` (clean tree)
- Quiet check before run (2026-12-08 02:15:18): warning (2.02 GiB of 15.9 GiB VRAM held by others; CPU 0.1% busy, GPU 0% busy; run is CPU-only).
- Quiet check after run (2026-12-08 02:17:45): warning (2.04 GiB of 15.9 GiB VRAM held by others; CPU idle; run is CPU-only).

## Results

### Symmetric DE/EN Speech-to-Text (`google/fleurs` test split, 30 DE + 30 EN utterances)

All three Q8_0 GGUF models ran sequentially on CPU (`libggml-cpu-zen4.so`, 8 threads, `GGML_VK_VISIBLE_DEVICES=""`) via pinned `libtranscribe.so` `v0.6.0`, each in an isolated child process (`--isolate`) for exact peak RSS.

| Model | GGUF size | DE WER (30 clips, 702 words) | EN WER (30 clips, 734 words) | DE speed (xRT) | EN speed (xRT) | 3-pass spread (5 DE clips, xRT) | Load time | Isolated peak RSS |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `parakeet-ultra` (Q8_0) | 740.4 MB | 3.99% (28 edits) | 4.50% (33 edits) | 57.02x (7.64 s) | 57.75x (5.99 s) | median 57.80x (56.47..58.71) | 0.122 s | 1,410.4 MB |
| `cohere-transcribe-2.0` (Q8_0) | 2,352.4 MB | 2.56% (18 edits) | 3.54% (26 edits) | 17.65x (24.68 s) | 18.75x (18.44 s) | median 17.88x (17.86..17.94) | 0.136 s | 2,688.3 MB |
| `parakeet-primeline` (Q8_0) | 739.5 MB | 6.13% (43 edits) | 5.04% (37 edits) | 59.75x (7.29 s) | 59.63x (5.80 s) | median 60.03x (59.64..60.29) | 0.263 s | 1,689.6 MB |

Audio totals: German 435.54 s (30 clips), English 345.62 s (30 clips). WER uses lowercased, Unicode-normalized, punctuation-stripped word Levenshtein distance across all words per split.

### Speaker Diarization (`nemotron-3-diarization` Q8_0 via `include/transcribe/diarize.h`)

Measured on a 31.04 s synthetic 2-speaker recording (19.02 s German FLEURS speaker + 0.50 s silence + 11.52 s English FLEURS speaker; speaker boundary at 19,270 ms) merged with `parakeet-ultra` word timestamps via Tona's overlap merge.

| Metric | Measured value |
|---|---|
| Model | `Nemotron-3-Diarization-Q8_0.gguf` (108.7 MB) |
| CPU speed (8 threads) | 174.23x RT (0.178 s wall) |
| 3-pass speed spread | median 174.23x RT (170.72..175.54) |
| Isolated diarizer peak RSS | 222.4 MB |
| Combined ASR + diarizer peak RSS | 1,318.2 MB |
| Speakers detected | 2 (6 activity spans) |
| Turn separation at 19,270 ms | 100% (`SPEAKER_00` before boundary, `SPEAKER_01` after; 20 merged words) |

## Reading against the plan

- **`parakeet-ultra` Q8_0:** DE WER 3.99% beat the 4.0%..7.0% expectation by 0.01 pp; EN WER 4.50%, speed 57.02x..57.75x RT (spread 56.47..58.71x RT), and peak RSS 1,410.4 MB all landed inside expectation.
- **`cohere-transcribe-2.0` Q8_0:** DE WER 2.56%, EN WER 3.54%, speed 17.65x..18.75x RT (spread 17.86..17.94x RT), and peak RSS 2,688.3 MB all landed inside expectation. It cut German word errors by 35.7% relative (18 vs 28 edits, -1.43 pp) and English word errors by 21.2% relative (26 vs 33 edits, -0.96 pp) compared to `parakeet-ultra`.
- **`parakeet-primeline` Q8_0:** DE WER 6.13% and EN WER 5.04% landed inside the 4.5%..8.0% / 4.0%..7.0% bands, while isolated peak RSS (1,689.6 MB) was slightly above the 1.6 GB upper bound (+89.6 MB). Because `parakeet-ultra` is strictly better on both German (3.99% vs 6.13% WER) and English (4.50% vs 5.04% WER) at essentially the same size (740.4 MB) and speed (57x vs 60x RT), `parakeet-primeline` is not adopted.
- **`nemotron-3-diarization` Q8_0:** 174.23x RT (median of 3 passes), 222.4 MB isolated peak RSS, and 100% clean speaker separation all landed inside expectation.

## Decision

- Decision: promote `transcription` from `coming` to `available` in `data/modeldb/offer.json`, recommend `parakeet-ultra` (Q8_0, CC-BY-4.0) as the default fast speech-to-text model (57x RT on CPU, 3.99% DE / 4.50% EN WER, 1.41 GB peak RSS), offer `cohere-transcribe-2.0` (Q8_0, Apache-2.0) as the high-accuracy multilingual alternative (2.56% DE / 3.54% EN WER, 18x RT on CPU, 2.69 GB peak RSS), and pin `nemotron-3-diarization` (Q8_0, OpenMDW-1.1) for optional speaker labels (`--diarize`).
- Decision: do not adopt `parakeet-primeline`, because `parakeet-ultra` outperforms it on both German (-2.14 pp WER) and English (-0.54 pp WER) at the same footprint.

## Resampler against ffmpeg (2026-12-23)

- The 16 kHz resampler and stereo downmix of `decode_audio_to_pcm16k` differ from ffmpeg's on sine tones below 6 kHz (44.1 and 48 kHz, mono and stereo, WAV input) by a constant delay of 0.32 samples (20 microseconds) and a passband ripple of at most 2.2% (0.2 dB); the downmix is the plain mean, ffmpeg's is 0.707 times the sum. After fitting one shift and one gain the residual is -41 dB. Decision: harmless for speech recognition, no change.
