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
