# Mac: Inkling 2 Mini stops a prompt inside a chunk on Metal, 2026-12-24

Question: a client that leaves during a long prompt freed the GPU only at the end of the running 2,048-token chunk
(about 7 s at 290 tok/s). Does a stop between command buffers, with the slot put back to the last whole chunk, bring
the next answer within about 0.5 s of the stop, without a prefill price?

## Plan (written before the runs)

- Change: `models/inkling2/runner_stop.mm`. Before a chunk the local rings (183 MB on Inkling 2 Mini) are copied into
  the global KV rows behind the chunk's end; the prompt reserved them and no pass reads them before a later chunk
  writes them (`core/memory/chunk_backup.h`, by formula from the row size of the format, the pool is not grown for it). Buffer
  k + 1 is committed only after k finished and the stop was not asked; on a stop the running buffer finishes, the
  rings are copied back and the slot stays at the chunk's start. A chunk without room for the copy runs as before (6
  visits per buffer, all committed at once) and stops at its end. Visits per buffer: as many as fit in 0.25 s of GPU
  time, measured from the buffer before, between 1 and 6.
- Correctness: `test_inkling2_stop` on the mini model (deterministic, int8): a stop before buffer 2, 6 and 16 of chunk
  2 leaves the state of a prompt that ended at chunk 1 byte for byte (state, KV, rings, through save_state and
  stash), the rest of the prompt gives the fresh logits (memcmp); a stop after the last buffer keeps chunk 2; a restore
  point at the chunk's start survives the stop (load_state returns to it); without room only the chunk starts ask.
- Stop time: the client leaves 5 s into a 29,934-token prompt (ctx 40,960), 3 runs; the next small request (24
  tokens, 48 output tokens) is timed from the moment the client's socket is closed. Before: 7.5 s. Expected: its own
  time (about 2.5 s) plus at most 0.5 s.
- Price: `scripts/ab.py --workload server`, 16,000:64, 3 pairs, base `0b762b21` against the branch, prefill primary.
  Expected within -1% to +0.5%: one blit of 183 MB per chunk (about 1 ms) and a CPU wake-up between 48 buffers instead
  of 8 (0.1 to 0.3 ms each) are 0.02% plus 0.1 to 0.2% of a 7 s chunk.
- Tooling: no profiler; `TONA_DETERMINISTIC=1` in the stop runs; Inkling 2 Mini IQ3_S with DSpark Q8_0, int4 KV.

## Results

### 1. Correctness

`test_inkling2_stop` passes; 54 stop questions over a 96-token prompt with room (3 chunks of 16 visits, one visit per
buffer by `TONA_TEST_STOP_VISITS=1`: 3 x (16 + 2)), 3 without. With the copy-back removed the test fails at the state
and at the logits. `test_inkling2_metal` is unchanged (0 bit-differences over the widths, prefill cuts byte-equal).

### 2. Stop time

| Build | Next answer after the client left (s) | Own time of that answer (s) | Waiting (s) |
|---|---|---|---|
| ec52c48a | 7.58 / 7.53 / 7.48 | 2.6 (24 tokens in 0.7 s, 48 tokens in 1.9 s) | about 5.0 |
| branch | 2.74 / 2.59 / 2.71 | 2.5 to 2.7 (24 tokens in 0.6 to 0.7 s, 48 tokens in 1.8 to 1.9 s) | about 0.1 to 0.2 |

The server log shows "stopped after 0 of 29934 prompt tokens": the stop lands inside chunk 1, which is put back. Every
answer after the stop equals the fresh one. A request with its 24 tokens reused takes 1.7 s; that is the "one more"
request of the script, not the one after the stop. Ornith (its own runner, which already stops inside a chunk):
2.42 s, before 2.3 s, one run.

### 3. Price

| Metric | Base, per round | Branch, per round | Branch against base [95% CI] |
|---|---|---|---|
| prefill@16000 (tok/s) | 273.0 / 273.0 / 273.1 | 273.1 / 273.0 / 273.1 | +0.00% [-0.57, +0.58], equal after round 3 |
| decode@16000 (tok/s) | 18.8 / 18.8 / 18.8 | 18.8 / 18.8 / 18.8 | +0.19% [-0.42, +0.81] |

The answers are byte-identical (SHA `e5088f202231824a` in both arms, every start). Read against the plan: inside the
expectation. Load per server start: system CPU 27 to 162% of one core (the first starts, then 27 to 32%), other
programs 7 to 13%, no backup, no thermal warning.

## Where the copy fits

The copy needs `ring bytes / (row bytes per position over all global visits)` free positions behind the chunk's end:
183 MB / 10,240 B = about 17,900 positions with int4, 9,900 with int8. The pool grows by doubling from 16K, so a chunk
gets the stop inside it while `cap - chunk end` is at least that; the last chunks of a prompt that nearly fills its
step stop at their end as before. Each slot has its own global rows (`State::global_kv`), so with two sequences a
slot copies into its own rows only.

## Other Metal models (from the code)

| Model (runner) | Stop | Chunk | Chunk in seconds on the M1 Max (prefill of `installer/modules/metal_apple.cpp`) |
|---|---|---|---|
| Ornith, Qwen4, Coder (`qwen4exp`) | inside the chunk (own backup) | 2,048 | - |
| Ministral 3 14B (`ministral3`) | chunk boundary | 2,048 | 11.7 at 4K, 15.4 at 16K |
| Bolt (`nemotron_h`) | chunk boundary | 2,048 | 9.6 at 4K, 10.1 at 16K |
| Kolibri (`kolibri1`) | chunk boundary | 512 | not measured |
| Granite Docling, Qwen3.5 MoE (`granite_docling`, `qwen35moe`) | chunk boundary | 2,048 | not measured |

## Test conditions

`python3 tools/hw_report.py`: Apple M1 Max, 10 cores, 32.0 GiB unified memory, macOS 27.0.1, no TONA_* variables, AC
power. Quiet check before the stop runs: warning (other programs 18.1% of the CPU threads, load 19.3); after: "do not
measure" (43.2%); after the A/B: warning (other programs 8.2%, load 3.0). The A/B report: [2026-12-24-mac-inkling-prefill-stop-ab.md](2026-12-24-mac-inkling-prefill-stop-ab.md). The stop times are wall-clock times of one request each and carry that
load; the price comes from paired, alternating rounds.
