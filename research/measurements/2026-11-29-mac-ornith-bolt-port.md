# Mac: Ornith and Bolt on Metal rebased onto main (PR A, #7)

The ten Metal commits for Ornith and Bolt (`qwen35moe`, `nemotron_h`, decode attention per KV head, tiled prefill
attention, Ornith's MTP layer) rebuilt on `14c49d81` of main. Their speed and quality were measured on the old base
(`2026-11-27-mac-ornith-quality.md`, `2026-11-27-mac-bolt-quality.md`, `2026-11-27-mac-ornith-anchors.md`,
`2026-11-27-mac-bolt-anchors.md`, `2026-11-27-mac-ornith-mtp.md`, `2026-11-27-mac-attend-group.md`,
`2026-11-28-mac-prefill-tiled.md`); this file checks that the port on main still behaves the same. The multi-token
shared-KV attention of `5b0750e0` is not in this state (section 1: it is why Bolt's widths check failed there).

## Plan

### 1. Correctness checks (Mac, by day)

- **Scope**: `TONA_DETERMINISTIC=1` `tona-check` on mini Ornith and mini Bolt (`--widths 7` with 1 and 2 slots,
  `TONA_PREFILL_CHUNK=64 --prefill 7`, 120 steps) and on real Ornith and Bolt (`--ref 4 --widths 7` with 1 and 2
  slots, `--prefill 7`, 64 steps), Ornith's MTP dump (`--mtp embedded --dump`, 256 calls); `ctest -L unit` (92 tests,
  including `metal_host`, `gpu_gaps`, `keepalive`); all gates on the branch.
- **Expectation**: every widths and cut check bit-identical (0 rows not identical), oracle deviation below 1e-4
  relative, Ornith's MTP dump byte-identical to the one of `5b0750e0` (the dropped attention is bit-exact there).
- **Active tooling**: `TONA_DETERMINISTIC=1`, no profiler, no `TONA_METAL_SOURCES`.

### 2. Speed: postponed, documentation only

No speed run for this change. Main has no Metal backend for these models, so there is no comparison arm, and the
speed of the code is documented in the files listed above. Speed is measured where it decides something: the pull
request that shows Mac speeds to users measures the shipped state.

## Results (2026-11-29)

Conditions at the time of the checks (17:24): load average 9.6 (my own build of the test targets just finished), other
programs 12.5 % of all CPU threads, quiet check warning. Correctness runs, not timing; the state of the code is that of the Mac checks (`11d3d483`).

### 1. Correctness

| Check | Mini Ornith | Mini Bolt | Ornith | Bolt |
|---|---|---|---|---|
| widths, 1 slot | 0 of 275 rows | 0 of 275 | 0 of 201 | 0 of 206 |
| widths, 2 slots | 0 of 538 | 0 of 538 | 0 of 404 | 0 of 430 |
| prefill cut invariance | state byte-equal | state byte-equal | state byte-equal | state byte-equal |

- Worst relative deviation from the CPU oracle in the real runs: 9.9e-6; top-1 equal in every step.
- Ornith MTP dump: byte-identical to the one of `5b0750e0`.
- `ctest -L unit`: 92 of 92 passed. Gates on the branch (`pre-commit run --from-ref`): green; clang-tidy runs on the PC.
- **Finding, explains the Bolt failure at `5b0750e0`**: there mini Bolt's widths check had 113 of 275 rows not
  bit-identical. With `TONA_METAL_ATTN_MULTI=0` or `TONA_METAL_ATTN_GROUP=0` it had 0; `MMA`, `MMA_WIDE`, `MV5`,
  `MVG_SPLIT`, `FUSE_ADD`, `BATCH_MULTI`, `PREFILL_TILED` and `MATH` changed nothing. The multi-token attention
  (`attend_gpart_m`, `MB=4` for Bolt) is not width-identical to the single-token one; this state does not contain it.
  The sweep ran on the mini model with 1 slot.
