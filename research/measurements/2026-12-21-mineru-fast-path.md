# MinerU 2.5 Pro CPU fast path: shared-kernel check and ceiling arithmetic (#1551)

Date: 2026-12-21

## Plan (written before the run)

- **Decision served:** `cpu/ops` is shared with the audio models. The comparison below was run on a state of the branch in which `gemm_f16` and `gemm_f32` dispatched to a blocked AVX-512 kernel for 12 or more rows. The final branch keeps the dispatch of those two functions as on `main` and gives the blocked kernel its own entry points, which only MinerU calls, so the audio models run the kernels of `main`; this comparison shows that the blocked kernel would not change their transcripts either (the speed run for using it is a follow-up).
- **Scope:** Cohere Transcribe 2.0 (Q8_0) and Parakeet Ultra (Q8_0), the same 60 FLEURS clips as `2026-12-08-audio-phase2-wer-xrt.md` (30 DE, 30 EN), language given, word times on, CPU, 8 threads. One build of `origin/main` and one build of the branch, both Release.
- **Expectation:** transcript, language, segment text and times, and word text and times are byte-identical in all 4 model/language runs. Any difference fails the check. No timings are recorded.
- **Active tooling:** a scratch program that prints transcript, segments and words per clip; `cmp` on the output files.

## Result

| Model | Split | Clips | Words with times | Output bytes | Identical to `origin/main` |
|---|---|---:|---:|---:|---|
| `cohere-transcribe-2.0` Q8_0 | DE | 30 | 693 | 29,187 | yes |
| `cohere-transcribe-2.0` Q8_0 | EN | 30 | 727 | 27,549 | yes |
| `parakeet-ultra` Q8_0 | DE | 30 | 695 | 29,116 | yes |
| `parakeet-ultra` Q8_0 | EN | 30 | 720 | 27,237 | yes |

All 120 transcripts (with segments and word times) are identical byte for byte. The audio models run Q8_0 weights through the integer kernels and F16 and F32 weights through the 4-column dot kernels; the blocked kernel reproduces the arithmetic of the old one per output (8 partial-sum lanes, fixed horizontal sum, same tail rounding), which `test_gemm_dot` checks bitwise against the old kernels.

## Ceiling arithmetic for the MinerU vision path (layout request of 1036x1036 pixels)

- 5,476 patches, 1,369 tokens after the 2x2 merge.
- Vision encoder linear layers 6.9 TFLOP, attention 4.9 TFLOP, patch embedding 16.5 GFLOP, merger 84 GFLOP: about 11.9 TFLOP.
- Language model prefill of 1,394 tokens: about 1.0 TFLOP, integer kernels for Q8_0.
- Zen 5 core: 2 FMA pipes x 16 F32 lanes x 2 FLOP = 64 FLOP per cycle; 8 cores at 4.5 GHz give about 2.3 TFLOP/s, so the vision encoder cannot go below about 5 s at 8 threads. The current kernels are measured against that line during development only; no wall times are recorded here.

## Parity with the FP32 reference (transformers, teacher-forced, 16 steps)

| Path | Layout page, worst top-8 logit difference | Text crop, worst top-8 logit difference | Top-1 misses |
|---|---:|---:|---:|
| oracle, F16 text | 3.4e-5 | 1.4e-5 | 0/16 |
| fast, F16 text | 2.3e-5 | 1.1e-5 | 0/16 |
| fast, Q8_0 text | 0.202 | 0.123 | 0/16 |

Test conditions: AMD Ryzen 9 9950X, 8 threads of the engine, shared machine with other work running (load average 16 at start), CPU only, branch commit as listed by `git log`. Quiet check reported "do not measure" because other programs were running; this run records no timing, so the check does not affect it.
