# Mac: Ornith's MTP layer on Metal, checks and a short timing (#75)

Step 1 of the coordinator's list after the Bolt anchors: the MTP layer inside Ornith's model file (`blk.40`) as a
drafter on Metal (`arch/qwen35moe/pass_mtp.mm`, `runner_mtp.mm`), with the Coder's semantics (`runner_mtp.mm`,
`backend/mtp_track.h`). No long runs: checks, pass costs and a short timing for the direction; the long measurements
come later in one bundle.

## Plan (written before the runs)

- **Checks** (`work/mtp-checks.sh`, `TONA_DETERMINISTIC=1`): the logs of the target paths (mini Coder, Coder MTP dump,
  mini and real Ornith, widths) against the same commands on `mac/bolt` dd7e081b; mini Ornith widths with and without
  `TONA_NO_MTP=1`, with `TONA_SEQS=2`, prefill cuts; then `tona-check --mtp embedded --dump` on mini and real Ornith,
  repeated (byte-identical), and replayed with the prompt through fill and through prefill (`--golden`, picks equal
  within the tool's tolerance). No golden of the reference exists for Ornith's head; it is made on the PC later
  (`tona-check --mtp embedded --dump`, same prompt).
- **Pass costs** (`tona-bench -p 3500 -d 64 -b W -r 3 --ctx 8192 --mtp embedded -k 3`, W = 1 to 8): the time of a pass
  of W tokens at a 4K depth and of the MTP fill and step, for the server's width choice; 8 runs, about 10 minutes.
  - Expectation: W1 about 25 ms (Ornith's 4K decode 39.5 tok/s, `2026-11-27-mac-ornith-anchors.md`); every token
    past the first adds 8 to 20 ms (its own 8 of 256 experts per layer; the Coder adds about 16 ms, `backend.mm`).
    MTP step 2 to 6 ms (one layer of 41 and the truncated head, 85 MB, at 75 GB/s about 1.5 ms of reads plus about 40
    dispatches), fill 3 to 8 ms.
  - Use: the table goes into `arch/qwen35moe/backend.mm` as Ornith's `pass_costs()` (without it the server takes the
    reference's costs, whose step is 1.15 ms and whose width costs grow far slower).
- **Short timing** (`work/mtp-short.py`, `tona-server` of this branch, Ornith Q4_K_M, one start per point, 3 rounds of
  256 decoded tokens, round 0 with the prefill, rounds 1 and 2 reuse the prompt): 4K and 16K, each with the MTP layer
  (default) and with `TONA_NO_MTP=1`; 4 starts, about 15 minutes.
  - Expectation for the tokens: under `TONA_DETERMINISTIC=1` and temperature 0 the answer text is the same with and
    without MTP in every round (the target verifies every draft). Any difference is a finding.
  - Expectation for the rates: without MTP decode 4K 37 to 41 tok/s, 16K 25 to 28 (the anchors); with MTP 2.0 to 2.6
    tokens per pass (the reference: 2.21 to 2.38 on code, `2026-11-26-scale-run.md`), decode +20 to +60 % at 4K and
    +15 to +50 % at 16K (a pass of 2 to 3 tokens costs 1.3 to 1.8 times a pass of 1 by the expectation above, plus
    the steps). A gain below +10 % is a finding.
- **Active tooling**: `TONA_DETERMINISTIC=1` in all checks and in the short timing (both arms); `TONA_NO_MTP=1` in the
  arm without MTP; `ab_load.LoadLog` per start; no profiler. HOME and TMPDIR in `work/tmp/`. Port 8676.

## Result (2026-11-27 09:20 to 09:52)

Conditions: build `work/build/mtp` of this branch; quiet check before (09:42): warning, other programs 12.4 % of all
CPU threads (8.4 % in `hw_report.py`), the background backup not running; measured anyway, as the project's rule for an
unattended run says. After (09:51): ok. Load per server start (`ab_load` sums): other programs 7.8 to 11.1 % of one
core, our server 88.7 to 91.5 % of the GPU's time, page-ins 26 to 2,634 MB and swap-ins up to 404 MB (the 4K start
without MTP, right after the start with it), no backup. Test conditions, raw requests and server logs in
`2026-11-27-mac-ornith-mtp-logs/`.

### Checks

| Check | Result |
|---|---|
| target paths against `mac/bolt` dd7e081b (mini Coder, Coder 64 steps, mini Ornith 200 steps, real Ornith, widths) | logs identical (Coder: one arena wait line fewer) |
| Coder MTP dumps (mini and real) | byte-identical |
| mini Ornith widths with and without `TONA_NO_MTP=1`; `TONA_SEQS=2`; prefill cuts | identical; 247 rows, 0 not bit-identical; state byte-equal (3 rounds) |
| MTP dump repeated (mini and real Ornith) | byte-identical |
| MTP dump with the prompt through fill, replayed through prefill (GEMM entries) | mini 256 of 256 picks, top-5 deviation at most 1.4e-05; real 256 of 256, at most 2.7e-06 |
| the same replayed with 2 slots | 256 of 256, deviation 0 (mini and real) |

The replays of the first dump (prompt forwarded one token at a time, `--mtp-prompt forward`) through fill or prefill
matched only 114 (mini) and 223 (real) of 256 picks. That is the tool's forward mode, not the layer: there the first
fill catches up the prompt's entries with h = 0 (only the last pass's row is known), fill and prefill give every entry
its h. The Coder's head shows the same (mini 204, real 247 of 256 in that comparison), and fill and prefill agree with
each other to 2.7e-06 in all four cases.

### Pass costs (3,500 positions, medians of 3 rounds, `costs-w*.txt`)

| Width | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| pass (ms) | 25.9 | 40.4 | 51.3 | 62.5 | 74.1 | 89.2 | 100.9 | 110.8 |
| MTP fill (ms) | 2.11 | 2.56 | 3.09 | 3.66 | 4.22 | 4.79 | 5.25 | 2.89 |

MTP step 1.51 to 1.57 ms at every width; spread of each value at most 1.8 %. As expected: W1 25.9 ms (25), every token
past the first 10 to 15 ms (8 to 20), step 1.56 ms (2 to 6: lower, the truncated head is 85 MB), fill 2.1 to 5.3 ms.
The table is now Ornith's `pass_costs()` (`arch/qwen35moe/backend.mm`).

### Short timing (one start per point, 3 rounds of 256 tokens, `short.jsonl`)

| Context | Prompt tokens | Decode without MTP (tok/s) | Decode with MTP (tok/s) | Tokens per pass | Change | Prefill (tok/s, round 0, with / without) | Plan |
|---|---|---|---|---|---|---|---|
| 4K | 3,457 | 38.8 (38.7 to 39.0) | **41.4** (41.3 to 41.4) | 2.06 to 2.08 | **+6.6 %** | 428.5 / 431.1 | **below** (+20 to +60 %) |
| 16K | 15,179 | 25.9 (25.9 to 26.0) | **24.9** (24.9 to 25.0) | 2.01 to 2.07 | **−3.8 %** | 279.5 / 281.6 | **below** (+15 to +50 %) |

**Tokens: the answer text is the same with and without MTP in every round** at 4K and at 16K (`TONA_DETERMINISTIC=1`,
temperature 0; 988 and 927 characters), and the same across the rounds of each start.

Read against the plan:

- **The tokens per pass are as planned** (2.0 to 2.6), **the gain is not**. A pass of W tokens costs 25.9 + 12 (W − 1)
  ms at 3.5K: each token past the first adds 47 to 56 % of a one-token pass (the reference about 15 %, its table in
  `server/generator.h`). With 2.07 tokens per pass from passes of 2 to 3 tokens plus fill and steps, a token costs
  about 24 ms against 25.9 without MTP: +7 %, the measured value.
- **At 16K MTP loses 3.8 %.** The decode attention (`attend_dpart`, `qwen35moe/pass.mm`) runs once per token of the
  pass and per Q head, so each extra token reads all 15K positions of K and V again: about 0.6 GB per token at about
  40 GB/s, 15 ms; the cost table, measured at 3.5K, does not see it, and the server drafts as at 4K.
- **Next step (step 2 of the list)**: the decode attention with one threadgroup per KV head that reads each K and V row
  once for all Q heads of the group *and all tokens of the pass*. That removes the depth term of the extra tokens; the
  width cost then is the experts and mat-vecs (about 12 ms per token at 3.5K). After that the cost table is measured
  again at 4K and 16K. Not done here: a depth-dependent cost table (the interface has one table; that is #82's area).
- Prefill with the MTP layer's prompt entries is 0.6 to 0.7 % slower at 4K and 16K (428.5 against 431.1, 279.5 against 281.6 tok/s),
  one value each.
