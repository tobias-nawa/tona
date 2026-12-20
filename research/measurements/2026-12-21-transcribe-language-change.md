# Cohere Transcribe 2.0: speech after a change of language (#1386)

Date: 2026-12-21

## Plan (written before the run)

- **Decision served:** the second decoding pass for speech without words (a recording that changes its language) may
  go in only if it does not make the word error rate (WER) of ordinary single-language clips worse.
- **Scope:** `cohere-transcribe-2.0` Q8_0 on CPU, 8 threads, the FLEURS set of
  [2026-12-08-audio-phase2-wer-xrt.md](2026-12-08-audio-phase2-wer-xrt.md): 30 German clips (702 reference words) and 30
  English clips (734 words). Four settings per build: language given (`de`, `en`) with word times, and language
  automatic without word times (the default of `POST /v1/audio/transcriptions`, which skips the alignment unless the
  recording has more than one speech run). Builds: before is `17b50ff6`, after is the change.
- **Expectation with tolerance:** the same text for every clip, so the same WER (2.56% DE, 3.54% EN with the language
  given, as on 2026-12-08). A clip with a long pause inside it may change, then only for the better. Tolerance: after is
  equal or lower in each of the four settings.
- **Not claimed:** real-time factors or any speed. The machine was not quiet (see below), and the alignment is only
  computed when the recording has two or more speech runs, which is not measured here.
- **Active tooling:** a small evaluator over `AudioModel::transcribe` (same code as the server), WER as in the 2026-12-08
  run (lowercased, NFKC, punctuation removed, word edit distance over all words of a split).

## Results

| Setting | Split | Before (edits / words) | After (edits / words) | Clips with a different text |
|---|---|---:|---:|---:|
| language given, word times | DE | 2.564% (18 / 702) | 2.564% (18 / 702) | 0 of 30 |
| language given, word times | EN | 3.542% (26 / 734) | 3.542% (26 / 734) | 0 of 30 |
| automatic language, no word times | DE | 2.849% (20 / 702) | 2.849% (20 / 702) | 0 of 30 |
| automatic language, no word times | EN | 3.815% (28 / 734) | 3.815% (28 / 734) | 0 of 30 |

The language-given rows reproduce the 2026-12-08 table (2.56% and 3.54%). The WER is equal in all four settings: all 120
transcripts are identical to before. The second pass found no speech without words in any of these single-language clips.

### Recording with a change of language (`audio_language_change` test)

One German FLEURS clip (19 s) and one English FLEURS clip (11.5 s), language automatic:

| Recording | Before | After |
|---|---|---|
| German, then English, no gap | German only | both sentences |
| German, 7 s silence, English | German plus a fragment of the English sentence ("drawn from writers ...") | both sentences, one sentence in one piece |
| English, then German, no gap | German only | both sentences |

The German text of the first pass is part of the result unchanged (the test compares it with the German clip alone).

## Speed plan (not run; waits for the maintainer's go)

- **Decision served:** whether the alignment that now runs for recordings with two or more speech runs costs too much
  for shared code (`engine/models/audio/`).
- **Workload:** the 60 FLEURS clips of the table above (30 DE, 30 EN; single-run and multi-run clips as they come), plus
  10 recordings of 20 to 60 s with several pauses of 0.5 to 3 s (two or more speech runs each, one language), cut from the
  same FLEURS clips with silence between them. Language automatic and no word times, as the default API path.
- **Arms:** `main` at the merge base (`17b50ff6`-equivalent: the audio code is identical to it) against this branch, same
  evaluator, same model file, 8 threads, one arm at a time, no builds during the run. `scripts/ab.py` drives the LLM
  server only, so the audio evaluator reports wall time per clip and the arms alternate A B B A.
- **Expectation with tolerance:** single-run clips equal within noise (the gate skips the alignment, so the same work
  is done; tolerance: the spread of the repeats, expected under 1%); multi-run clips at most 2% slower in wall time per
  audio second (the alignment is the CTC head, the Viterbi search and the boundary head; the encoder output is reused).
  A larger cost is dropped or reworked, not accepted.
- **Repeats:** 5 passes per arm over the whole set, median and min..max per group (single-run, multi-run); a pass that
  differs by more than 3% from the others is repeated.
- **Conditions:** `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` before and after; run only on a quiet
  machine. Labels: wall time of the whole transcription (encoder, decoder, and alignment), CPU.

### Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.16 GiB held by others before the run, 0 % busy before the run
- RAM: 60.5 GiB, 49.4 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.16.26385-0000000
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 23.92, 25.35, 21.1
- CPU use by other programs over 0.5 s: 39.2 % of all threads, swap in use 6.03 GiB
- sandbox: no
- Commit: `1668c474` plus the uncommitted changes of the change under test (before: `17b50ff6`)
- Quiet check after the run (2026-12-20 22:44:27): do not measure (other programs use 26.5 % of all CPU threads, load
  average 17.88). The run is a WER comparison, not a speed run, so the load does not change the text.
