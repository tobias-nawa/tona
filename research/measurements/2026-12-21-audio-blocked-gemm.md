# Audio models on the blocked AVX-512 GEMM (#1579)

Date: 2026-12-21

## Plan (written before the run)

- **Decision served:** whether the audio call sites of `gemm_f16` and `gemm_f32` (Cohere Transcribe 2.0 encoder and
  decoder, the pointwise convolution in `cpu/ops/conv.cpp`, Parakeet encoder and voice-activity head, Nemotron
  diarization encoder) move to `gemm_f16_blocked` / `gemm_f32_blocked`, which fall back to the 4-column kernels for fewer
  than 12 rows or without AVX-512.
- **Workload:** the 60 FLEURS clips (30 DE, 30 EN; 435.5 s + 345.6 s of audio), language automatic, no word times,
  wall time of `transcribe` per clip; Cohere Transcribe 2.0 and Parakeet Ultra (both Q8_0), 8 threads, CPU.
- **Arms:** `main` at `e4fef030` (A) against this branch (B), same evaluator, same model files, one process per arm and
  model, 10 runs in the order A B B A A B B A B A (5 per arm).
- **Expectation with tolerance:** transcripts, segments, word times and diarization spans byte-identical (zero
  tolerance); wall time per audio second equal or lower; a spread above 2% between the repeats of an arm means the run
  is repeated. The change is code in `engine/models/audio/` and one call in `cpu/ops/conv.cpp`, which only audio code
  calls; no other model family reaches these call sites.
- **Conditions:** `tools/hw_report.py` and `tools/quiet_check.py` before and after; `work/tmp/vq.lock` held for the
  whole run, and before each arm no build or test process of ours runs.
- **Labels:** wall time of the whole transcription (encoder, decoder, and where used the voice-activity head), CPU. The
  evaluator reports no split between encoder and decoder.

## Result

Byte comparison against `main` (same inputs, 8 threads):

| Model | Inputs | Output compared | Result |
|---|---|---|---|
| Cohere Transcribe 2.0 | 30 DE, 30 EN, language given, word times on | text, segments, word times | identical |
| Parakeet Ultra | 30 DE, 30 EN, language given, word times on | text, segments, word times | identical |
| Nemotron 3 Diarization | 8 DE, 8 EN, 10 multi-pause recordings | speaker spans with confidence (9 digits) | identical (141 lines) |

Wall seconds per audio second (decode and prefill are not separate here), median of 5 passes (min..max) and the sum of
the per-clip minimum over the passes:

| Model | A median (min..max) | B median (min..max) | A per-clip min | B per-clip min | B vs A (median) | B vs A (per-clip min) |
|---|---|---|---:|---:|---:|---:|
| Cohere Transcribe 2.0 | 0.0570 (0.0563..0.0683) | 0.0566 (0.0564..0.0693) | 0.0557 | 0.0555 | -0.8% | -0.3% |
| Parakeet Ultra | 0.0192 (0.0188..0.0193) | 0.0174 (0.0172..0.0176) | 0.0186 | 0.0169 | -9.5% | -8.9% |

Cohere is equal within the spread (one pass of each arm was disturbed, 0.0683 and 0.0693; the per-clip minimum is
unaffected). Parakeet is 9% faster, the spread of its passes is under 3%. Why Cohere gains nothing and Parakeet gains 9% is not measured (no per-stage timing in this run).

Not measured: the Nemotron diarization speed (its output is identical; no speed claim), and an LLM profile as the
counter-candidate of another architecture: no LLM code calls the changed sites, so there is nothing to compare.

### Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 2.25 GiB held by others before the run, 0 % busy (CPU-only run)
- RAM: 60.5 GiB, 54.3 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- TONA_* variables: none set; load average (1, 5, 15 min) before the run: 1.15, 3.66, 6.78; CPU use by other programs
  over 0.5 s: 0.2 % of all threads
- Quiet check before the run: warning (VRAM held by others). After the run: warning (VRAM held by others, the system
  swapped 3 pages in 1 s).
- Build: Release, ccache, GCC; commit of B: `e4fef030` plus the change.
