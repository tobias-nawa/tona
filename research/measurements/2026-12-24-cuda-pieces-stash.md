# Saved conversations in pieces on CUDA: file bytes, RAM stash time, restore (#1644)

## Question

HIP and Metal write and read a saved conversation to the SSD in pieces (`stash_in_pieces()`, `stash_head()`,
`stash_kv_rows()`); CUDA did not. With the pieces on all six CUDA models (Ministral, Inkling, Ornith, Coder and Qwen4,
Bolt, Bienenelfe): is the file the same bytes as the whole-stash file, does a restart restore it with the same answer, and
does the stash into RAM stay as fast as before?

## Test conditions

- GPU: NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM, nothing else on the card; CPU AMD EPYC 7B13 (122 threads), 396 GiB RAM;
  Ubuntu 22.04, kernel 6.8, CUDA 13.0, driver 580.196.07.
- Other jobs of the machine run beside the timed starts unless the `HOLD` file is set. The timed runs below used `HOLD`
  (load average 1.7 to 9.9 when it took effect); quiet_check warned about load in the report taken between runs.
- Builds: `bb8e2789` (pieces, first version), `054d466c` (ring across planes), `0091764e` (staging buffers made at start),
  `6aa77a13` (RAM stash and restore copy straight again). Old direct copy: `46c5dab5`. Common head without CUDA pieces:
  `494164bf`.

## Result

### Minis: file bytes, restart, answer (`6aa77a13`)

Per model: the whole-stash file and the pieces file of the same conversation (about 13,200 tokens), then a restart that
reads the file, then a reference server without a file (deterministic mode).

| Model | Tokens | File bytes | Whole file = pieces file | Restart reuse | Answer |
|---|---|---|---|---|---|
| Ministral | 13,137 | 35,889,188 | identical | 13,137 | equal |
| Inkling | 13,241 | 59,811,500 | identical | 13,241 | equal |
| Ornith | 13,190 | 33,082,488 | identical | 13,190 | equal |
| Coder (with MTP) | 13,190 | 55,416,696 | identical | 13,190 | equal |
| Bolt | 13,216 | 9,287,392 | identical | 13,216 | equal |
| Bienenelfe | 13,330 | 9,200,168 | identical | 13,330 | equal |

Qwen4 shares the code path of the Coder (`q4_seq_snap.cu`) and carries no extra drafter rows in the stash; its mini model
does not start (MTP shapes), so it is covered by the Coder mini. The file layout is unchanged: files written before this
change load, no version bump.

### Chat displaced into RAM and restored from RAM (`6aa77a13`)

Chat A, then chat B takes its slot (RAM stash allowed), then A's next turn; compared with a run where nothing displaces A.

| Model (mini) | Chat A tokens | Third request | Answer |
|---|---|---|---|
| Inkling | 7,081 | 7,081 reused, "conversation from RAM in 8 ms", displaced chat saved in 14 ms | equal |
| Ministral | 6,959 | 6,959 reused, from RAM in 3 ms, saved in 7 ms | equal |
| Ornith | 7,011 | 7,011 reused, from RAM in 3 ms, saved in 8 ms | equal |

### Stash time into RAM, Inkling int4 with DSpark, chat of 9.4K tokens (560 MB)

"stashing N ms" of the server log, a new conversation arriving, per start; first stash, then the mean of the later ones.
The first line of each start reads 0 ms (nothing to stash) and is left out.

| Run | Binary | First stash (ms) | Later stashes, mean (ms) | Note |
|---|---|---|---|---|
| chain6b, 3 starts | old direct `46c5dab5` | 120 to 126 | 111 to 123 | |
| chain6b, 3 starts | ring per plane (first version) | 273, 179, 183 | 143 to 363 | +37% over the old copy |
| chain6b, 3 starts | ring across planes `054d466c` | 174, 177, 177 | 114 to 132 | first stash 55 ms more: the staging buffers were allocated at the first use |
| chain7, pair 1 | old direct | 141 | 133.1 | |
| chain7, pair 1 | `0091764e` (buffers at start) | 160 | 150.9 | ratios 1.135 and 1.134: RED against the limit 1.05 |
| chain8, pair 1 | old direct | 142 | 136.2 | |
| chain8, pair 1 | `6aa77a13` | 310 | 229.4 | ratios 2.18 and 1.68: RED |
| chain12, round 1 | old direct | 131 | 129 | |
| chain12, round 1 | common head `494164bf` (no CUDA pieces) | 207 | 147 | |
| chain12, round 1 | `6aa77a13` | 130 | 128 | |
| chain12, round 2 (reverse order) | `6aa77a13` | 129 | 126 | |
| chain12, round 2 | common head `494164bf` | 192 | 330 | |
| chain12, round 2 | old direct | 169 | 152 | |

Why single pairs mislead here: the same binary (`6aa77a13`) gave 310/229 ms in chain8 and 130/128 and 129/126 ms in
chain12, the head without any CUDA pieces gave 147 and 330 ms, and the old direct copy gave 129 and 152 ms. The stash time
of one start jumps by a factor of two with the state of the host memory, not with the copy code. With the rotation of three
binaries, the code under test is at the old copy's time (ratio 0.99 twice).

### Where the time goes (scratch benchmark, 36 planes of 16 MiB = 604 MB from the card, 12 reps, two runs)

| Host buffer | Direct copy per plane (ms) | Ring through two pinned buffers (ms) |
|---|---|---|
| already touched | 64.8 and 65.5 | 57.4 and 58.4 |
| fresh (never touched) | 483 and 480 | 492 and 493 |
| touching 604 MB of fresh memory alone | 476 and 477 | |

The copy from the card is about 60 ms (about 10 GB/s); the first touch of fresh memory costs about 420 ms for 604 MB on
this host. Direct copy and ring do not differ on fresh memory. In the server the 560 MB buffer costs 125 to 130 ms when
the host reuses freed pages and up to 230 to 330 ms when it does not.

### Huge pages for the stash buffer (`6aa77a13`, 10 stashes, glibc 2.35, `glibc.malloc.hugetlb=1`)

The machine has transparent huge pages `madvise` and defrag `madvise`.

| Start | First (ms) | Later stashes (ms) |
|---|---|---|
| plain | 128 | 130 113 156 213 199 196 186 195 188 |
| `hugetlb=1` | 128 | 132 125 131 127 127 125 129 132 131 |
| `hugetlb=1` | 122 | 128 122 133 125 121 132 128 126 124 |
| plain | 125 | 121 125 123 125 125 130 122 127 138 |

The tunable does not bring the stash below 80 ms: the plain start that stays flat (second one) is as fast as the huge-page
starts, and `AnonHugePages` read 0 kB after every start. Not pursued.

## Decisions

- File bytes, restart and RAM restore are equal on all six models; the pieces are safe for the SSD path.
- The RAM stash and the restore from RAM copy one span per plane straight (as before the change); only the pieces and a
  restore from a read-only file mapping use the staging ring. The first stash of a server costs what the later ones do.
- The scatter of the stash time between starts is first-touch cost of the fresh buffer on this host. A reused buffer would
  remove it but holds one stash of RAM between stashes and sits in shared code; not built.

## Stall of a second running answer during the SSD save (Inkling 2 Mini IQ3_S, RTX 5060 Ti 16 GB)

Question: does the stream S in the other slot stand still for less time when the saved chat A goes to the SSD in pieces
(CUDA pieces, binary `6aa77a13`) than with the whole copy (the head without the CUDA pieces)? Harness: A of 9,113 tokens
plus a second turn of 2,138 tokens, S decodes 6,000 tokens, C (20 tokens) is sent 1 s after A's answer; server time stamps
per line; window = save end minus its duration, 0.05 s on each side; the script ends non-zero if no save line lies between
A's long turn and C's first token. `TONA_TEST_STASH_RESERVE_GB=1000` (free RAM 204 to 214 GB, so no whole copy is accepted),
two starts per build in the order before, after, after, before.

| Start | Save of 11,251 tokens | S longest gap around the save | S tokens in the save window | C first token after send |
|---|---|---|---|---|
| before 1 | 539 ms | 3.065 s | 0 | 5.46 s |
| after 1 | 626 ms | 3.058 s | 0 | 5.51 s |
| after 2 | 702 ms | 3.352 s | 0 | 5.71 s |
| before 2 | 595 ms | 3.345 s | 0 | 5.89 s |

The pieces change nothing here: S stands still for the same 3.1 to 3.4 s with both builds. The 3 s are, from the time
stamps: prefill of A's 2,138 new tokens 1.5 to 1.6 s, restore of A (RAM 61 to 118 ms, SSD 210 to 317 ms) 0.3 to 0.4 s, the
save 0.54 to 0.70 s, and about 0.3 s of switching between passes.

Why the pieces do not help in this case: Inkling on CUDA has one place on the card (`seqs() == 1`,
`engine/backends/cuda/models/inkling2/ik_backend.cu:392`). S and A share it. When A's turn ends, S resumes into that
place (`resume_stream`, `prompt_cache.cpp`), and A must leave first: `keep_current()` writes it to the SSD because the RAM
stash is refused. S waits for the very place A occupies, so no pass of S can run before A's state has left the card; the
write pumps all pieces in one go (`displace.cpp`, loop over `pieces_pump`). The pieces cannot help in this situation by
nature. This is a reading of the code and of the time stamps (S has 0 tokens in the window, the save follows A's turn
by 0.06 to 0.9 s in every start); no log line names `resume_stream` as the caller. The "Memory pressure (critical)" line
in these logs comes from the reserve of 1000 GB, which rates free RAM as critical; the dry run with `TONA_MEM_PRESSURE=0`
wrote at the same moment, so the pressure level is not the cause.

The pieces let S run when A holds its own place and a third chat C displaces it: the file of A is then written while C
waits (`wait_for_displacement`, one piece per scheduler round) and S, in the other place, decodes between the pieces.
The HIP measurement (`2026-12-24-hip-displaced-chat-wait.md`, longest gap 0.72 s to 0.17 s) had that setup: Ornith,
`TONA_SEQS=2`, S in one place, A (57,101 tokens) in the other and unwritten, C taking A's place. In short: the pieces
shorten a pause when a chat is pushed out of its place by a new chat while another answer keeps running in a second place;
they change nothing when two chats share one place. On CUDA that needs a model with two places: Inkling and Ministral
have one (`ministral3/backend.cu:252`); Ornith, Coder/Qwen4, Bolt and Bienenelfe take `run_->seqs()`, which the
environment table gives as 1 on CUDA unless `TONA_SEQS=2` is set.

A start with the reserve at 300 GB (not critical) was tried with the mini model only; with one place the save is at A's
turn end in both builds, so it shows the same case. No real-model numbers exist for the two-place case.

## Open points

- Delta save. In the runs above 9,113 of the 11,251 tokens (81%) were read from a file a second before and written again;
  only 2,138 rows (about 0.12 GB of 0.62 GB) are new. Writing only those would take about 0.13 s instead of 0.54 to 0.70 s,
  0.4 to 0.57 s of the 3 s. The file format would need an append segment that names its base file and the base's checksum,
  so a reader can refuse a changed base; a rule for what happens when the base is evicted or replaced (the segment is
  useless alone: either the save writes a whole file again or the segment is dropped); and a rule for a torn append
  (the segment is written to a temporary name and renamed when complete, the base stays valid at every point). The planes
  are stored plane after plane, so the new rows of each plane need their own offsets in the segment. Not built.
- The two-place case on CUDA, not measured. Proposed run (Ornith with `TONA_SEQS=2`, the mini first for a dry run): PROOF:
  S decodes in one place, A (about 9K tokens, RAM stash refused by a reserve above the free RAM) in the other, C is sent
  as the third chat; the log must show the save of A after C's send and S tokens inside that window; before and after
  builds, ABBA, two starts each, longest gap of S and passes in the window. NOT BIGGER: one model, one length, 4 starts.
  STOP: after the first pair if the gaps differ by more than 3 times, or if the save line is outside the window.
- Real-model checks of the pieces on CUDA: the six mini models are identical and restore equal; a run with the real
  Ministral and Inkling is not done.
