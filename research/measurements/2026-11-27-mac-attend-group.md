# Mac: decode attention per KV head, Ornith and Bolt (#75)

Step 2 of the coordinator's list: the dense decode attention of Ornith and Bolt reads each K and V row once for all Q
heads of its KV head (`kernels/attend_group.metal`, `attend_gpart` and `attend_gjoin`). Before: `attend_dpart`
(`kernels/dense.metal`) per (part of 128 positions, Q head) and one dispatch per token of the pass, so each row was read
8 times per token on Ornith and 16 times on Bolt. `TONA_METAL_ATTN_GROUP=0` selects the old kernels. The Coder's QSA
attention is not touched.

## Version 1: bit-exact, but slower (rejected)

One threadgroup per (part of 128, KV head) for all Q heads and all tokens of the pass, in batches of 32 rows, with
`attend_dpart`'s arithmetic per row. Checks (`TONA_DETERMINISTIC=1`, the old kernels in the same build as A): mini
Ornith and mini Bolt logs identical to the old kernels over 200 steps and widths 1 to 8 (423 and 425 rows, 0 not
bit-identical), also with `TONA_SEQS=2`; real Ornith and Bolt with a 1,500-token prompt, widths 1 to 8 with 2 slots:
logs identical, 7,519 and 7,208 rows, 0 not bit-identical; Ornith's MTP dumps byte-identical. A first build skipped a
later batch of rows when an earlier one had no cell in the part (136 of 423 rows differed); fixed before these checks.

Its short timing (plan below, run 10:23 to 10:53; files in `2026-11-27-mac-attend-group-logs/v1/`) failed the plan in
every point:

| Point | Old kernel | Version 1 |
|---|---|---|
| Ornith pass of 1 token at 3,500 positions (`tona-bench`) | 25.9 ms | 33.4 ms |
| Ornith pass of 1 token at 15,000 positions | about 37.9 ms (26.4 tok/s) | 57.3 ms |
| Ornith decode 4K / 16K without MTP (server) | 38.8 / 25.9 tok/s | 30.5 / 17.5 |
| Bolt decode 4K / 16K (server, both arms in this build) | 21.0 / 16.9 tok/s | 18.2 / 12.8 |

Cause: the fixed parts of 128 positions (needed for the same bits) leave parts × KV heads threadgroups, 56 for
Ornith at 4K (2 KV heads) against 448 before, and each walks its rows one after the other; the GPU idled. The old
kernel was bound by its number of reads, not by bandwidth alone.

The plan of that run (written before it): pass costs of Ornith with `tona-bench --mtp embedded -k 3 -d 64` at 3,500
positions W = 1 to 8 (3 rounds) and at 15,000 positions W = 1, 2, 3, 4, 6, 8 (1 round); then `work/mtp-short.py`
(one start per point, 3 rounds of 256 tokens): Ornith 4K and 16K with and without MTP, Bolt 4K and 16K with
`TONA_METAL_ATTN_GROUP=0` and `=1`. Expected: Ornith pass of 1 token 22.5 to 25 ms at 3.5K and 25 to 30 ms at 15K;
Ornith decode 39 to 44 tok/s (4K) and 33 to 40 (16K) without MTP; with MTP at least +10 % over without; Bolt 20.9 to
22.5 (4K) and 19 to 22 (16K). Quiet check before: warning (8.4 % other CPU, measured anyway), after: ok; load per
start other programs 7.5 to 27 % of one core (81.7 % during the first Bolt start), our server 84 to 94 % of the GPU's
time, page-ins up to 21 GB at the first start of each model after the other one (the model file read again).

## Version 2: a simdgroup per Q head, parts by the token's length

One threadgroup per (part, KV head, token of the pass) with a simdgroup per Q head of the KV head (256 threads on
Ornith, 512 on Bolt); all simdgroups walk the part's cells together, so a K or V row comes from memory once and from
the cache for the other Q heads. Online softmax per simdgroup, each lane holds hd / 32 elements of the output. The part
size depends on the token's cell count alone (`attn_gpart_size`, `kernels/params.h`: at least 32 cells, at most 256
parts), never on the width of the pass, so every width gives the same bits; the numbers differ from the old kernel's
(another summation order), so the checks are top-1 against the CPU reference, not bit-identity with the old kernel.

A direction test before any plan (`tona-bench`, Ornith, 1 round each, `TONA_DETERMINISTIC=1`; not a measurement):
pass of 1 / 4 tokens at 3,500 positions 25.8 / 64.1 ms old, 25.6 / 57.3 new; at 15,000 positions 38.1 / 113.6 old,
32.7 / 77.9 new.

### Checks of version 2 (`TONA_DETERMINISTIC=1`, `work/attn2-checks.sh`)

| Check | Result |
|---|---|
| mini Ornith, mini Bolt: 200 steps against the CPU reference, widths 1 to 8 | 207 of 207 and 208 of 208 top-1 (worst 9.14e-06, 6.31e-07); 423 and 425 rows, 0 not bit-identical |
| the same with `TONA_SEQS=2` (64 steps) | 247 and 272 rows, 0 not bit-identical |
| real Ornith, 1,500-token prompt, 24 steps against the CPU reference | 24 of 24, worst relative deviation 2.22e-06 (old kernel 2.22e-06) |
| real Bolt, the same | 24 of 24, worst 3.23e-07 (old kernel 2.61e-07) |
| real Ornith and Bolt, that prompt, widths 1 to 8 with 2 slots | 7,519 and 7,208 rows, 0 not bit-identical |
| Ornith's MTP layer: prompt through prefill against through fill (mini, real) | 256 of 256 picks, worst 1.52e-05, 2.69e-06 |
| Ornith's MTP layer: the old kernel replaying the new kernel's dump (mini, real) | 256 of 256 picks, worst 3.52e-06, 8.57e-07 |

Read: version 2 keeps top-1 everywhere and stays within the old kernel's deviation from the reference (Bolt's worst
moves from 2.6e-07 to 3.2e-07, both far below the check's scale); the widths stay bit-identical, so the server's
outputs do not depend on the draft depth.

### Plan of the short timing of version 2 (written before the run)

- **Scope** (`work/attn-timing.sh` as for version 1, build `work/build/mtp` of this branch): Ornith pass costs with
  `tona-bench --mtp embedded -k 3 -d 64`, at 3,500 positions W = 1 to 8 (3 rounds), at 15,000 positions W = 1, 2, 3, 4,
  6, 8 (1 round); then `work/mtp-short.py` (one start per point, 3 rounds of 256 tokens): Ornith 4K and 16K with and
  without MTP, Bolt 4K and 16K with `TONA_METAL_ATTN_GROUP=0` and `=1`. About 40 minutes.
- **Expectation** (from the direction test above and the old values):
  - Ornith pass of 1 token: 3.5K 25 to 26.5 ms (25.9 old), 15K 31 to 34 ms (38.1 old); pass of 4 tokens 3.5K 55 to
    59 ms (62.5 old), 15K 74 to 82 (113.6 old).
  - Ornith decode without MTP: 4K 38 to 40.5 tok/s (38.8 old), 16K 28 to 31 (25.9 old). With MTP over without: 4K +8
    to +20 %, 16K +5 to +25 % (the extra tokens no longer pay the full KV read; the experts' cost per token stays).
  - Bolt decode: 4K 20.5 to 22 tok/s (21.0 old), 16K 18.5 to 21 (16.9 old).
  - Decision rule: Ornith with MTP slower than without at a context is a finding, and then the pass costs go by the
    context (coordinator: MTP must never make decode slower). The Ornith cost table in `arch/qwen35moe/backend.mm` is
    replaced with the new 3.5K values.
- **Active tooling**: `TONA_DETERMINISTIC=1` everywhere; `TONA_NO_MTP=1` and `TONA_METAL_ATTN_GROUP=0` only in the arms
  named; `ab_load.LoadLog` per start; no profiler. HOME and TMPDIR in `work/tmp/`. Port 8676.

## State (2026-11-27, paused by the coordinator: the week's budget is used up)

- **Done**: version 2 of the grouped decode attention for Ornith and Bolt, default on (`TONA_METAL_ATTN_GROUP=0`
  for the old kernels); all checks above green; gates green.
- **Open**: the short timing of version 2 planned above has **not run** (the machine was in use, then the pause). The
  only speed evidence is the one-round direction test (Ornith pass at 15K: 38.1 to 32.7 ms for 1 token, 113.6 to 77.9
  for 4). Ornith's cost table in `arch/qwen35moe/backend.mm` still holds the values measured with the old kernel.
- **Next**: run the planned timing (`work/attn-timing.sh`), put the new 3.5K costs into Ornith's table, check that
  MTP is not slower than without it at 4K and 16K (else pass costs by context), then steps 3 (tiled prefill attention)
  and 4 (#82 multi costs).
