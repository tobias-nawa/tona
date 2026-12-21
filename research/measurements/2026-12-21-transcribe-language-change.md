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

## Speed plan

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

### Speed result

Run on 2026-12-21 with the plan above, with these differences: the arms are `main` at e4fef030 (A) and this branch (B), one process per arm and set, 10 runs in the order A B B A A B B A B A (5 per arm), 8 threads, language automatic, no word times, wall time of `transcribe` per clip, Release builds. The 10 multi-pause recordings are 20.8 to 44.2 s long (5 DE, 5 EN, 2 to 4 pauses of 0.5 to 3 s between FLEURS clips, low-level noise in the pauses). A second set of runs repeated the 60 clips with Parakeet Ultra (Q8_0), because the convolution change below is shared code that the Parakeet voice-activity head also uses. Transcripts: identical text in every run, both arms, both sets.

Wall seconds per audio second, Cohere Transcribe 2.0, CPU, encoder plus decoder plus alignment. Median of 5 passes (min..max) and the sum of the per-clip minimum over the passes, which a short disturbance in one pass cannot raise. Another program compiled on the machine during part of the last run (load average 33 at its end), which widens the spread of the medians; the per-clip minimum is the figure to read.

| Branch state | Set | A median (min..max) | B median (min..max) | A per-clip min | B per-clip min | B vs A (per-clip min) |
|---|---|---|---|---|---|---:|
| alignment as first written | 60 FLEURS clips | 0.0563 (0.0560..0.0588) | 0.0671 (0.0668..0.0672) | 0.0554 | 0.0661 | +19.3% |
| alignment as first written | 10 multi-pause | 0.0611 (0.0606..0.0621) | 0.0680 (0.0679..0.0687) | 0.0595 | 0.0670 | +12.6% |
| convolution in blocks of eight | 60 FLEURS clips | 0.0619 (0.0571..0.0684) | 0.0752 (0.0636..0.1576) | 0.0559 | 0.0630 | +12.6% |
| convolution in blocks of eight | 10 multi-pause | 0.0635 (0.0609..0.0763) | 0.0651 (0.0636..0.0859) | 0.0603 | 0.0627 | +4.0% |
| convolution in blocks of eight | 60 FLEURS clips, Parakeet Ultra | 0.0223 (0.0194..0.1344) | 0.0210 (0.0195..0.0257) | 0.0189 | 0.0189 | +0.3% |
| CTC frames on all threads, no wider decode without words (final) | 60 FLEURS clips | 0.0591 (0.0574..0.0651) | 0.0582 (0.0580..0.0625) | 0.0564 | 0.0572 | +1.4% |
| CTC frames on all threads, no wider decode without words (final) | 10 multi-pause | 0.0617 (0.0616..0.0774) | 0.0629 (0.0620..0.0643) | 0.0605 | 0.0612 | +1.0% |

Per clip (final state, per-clip minimum): of the 60 FLEURS clips 20 are within 2% of A (the recordings with one speech run, which skip the alignment), 37 are 2 to 20% slower (two or more speech runs, which now compute the alignment), and 3 are more than twice as slow (the second pass decoded a span again and the text stayed the same). The expectation of at most 2% holds for the single-run path (no work added) and does not hold for recordings with several speech runs: +4.0% on the multi-pause set, +12.6% over the FLEURS set including the three re-decoded clips. A profile of one affected clip shows what remains: the CTC projection (`gemm_f32` with 14,965 columns, 2.5% of the time), the boundary-head convolutions (2.1%), and the serial Viterbi search.

Rework after the first result (a correctness fix may cost at most 2% on the normal path), measured in a second window with `work/tmp/vq.lock` held, a check before every arm that no build or test process runs, and 5 passes per arm in the order A B B A A B B A B A (load average 1.6 before the run, VRAM of 2.2 GiB held by others, CPU-only run): (1) the log-sum-exp over the 14,965 CTC classes ran on one thread over all frames; each frame is independent, so frames now run on all threads and the per-frame sum stays one serial pass (bits unchanged); the alignment GEMMs use the blocked kernel (k is a multiple of 8, bits unchanged); (2) the second pass decodes the uncovered piece alone first, and when it gives no words the wider decode (neighbors included, the costly one) is skipped, and a piece inside a run that already has words gives no note either (a breath or the tail of the speech). Every length in that rule comes from the existing speech runs and word times, no new constant. Result: +1.4% on the 60 FLEURS clips and +1.0% on the multi-pause set (per-clip minimum), within the 2% allowance; the medians are -1.6% and +1.8%, inside the spread of the arms. 36 clips are within 2% of A, 22 are 2 to 20% slower, 2 are slower by more than 20%: they have uncovered speech runs after the last word (a breath of 1 s or more, a separate run), so the piece is decoded alone and gives nothing. Text, segments and word times of the 60 FLEURS clips (language given, with word times) are byte-identical to `main`, the multi-pause recordings keep their fixed output, and `cohere_coverage` and `audio_language_change` pass.

Cause found and fixed in this branch: the one-channel loop of the 1-D convolution (the boundary head) was 13% of the time of an affected clip; computing eight output channels together with their weights packed side by side brings it to 2% and leaves every bit of the output unchanged (text, segments and word times of the 60 FLEURS clips with the language given equal those of `main`, and the Parakeet transcripts with word times equal as well). The remaining cost is the CTC projection, which the blocked GEMM of #1579 targets.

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
- Commit: `1668c474` plus the uncommitted changes of the change under test (before: `17b50ff6`). Speed run: `9f74049b` against `e4fef030`, conditions in the block below.
- Quiet check after the run (2026-12-20 22:44:27): do not measure (other programs use 26.5 % of all CPU threads, load
  average 17.88). The run is a WER comparison, not a speed run, so the load does not change the text.

Speed run (2026-12-21):

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 2.24 GiB held by others before the run, 0 % busy before the run (CPU-only run)
- RAM: 60.5 GiB, 54.1 GiB available before the run
- TONA_* variables: none set; load average (1, 5, 15 min) before the run: 1.61, 5.47, 6.84; CPU use by other programs over 0.5 s: 0.2 % of all threads
- Quiet check before the run: warning (VRAM held by others). After the run: warning (load average 32.85, another program was compiling during the last third of the run; swap in use).
