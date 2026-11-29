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

### 2. Speed (Mac, at night, idle machine)

- **Scope**: `tona-bench -p P -d 32 -b 1 -r 3` (one warmup and 3 counted rounds), Ornith and Bolt, P = 16,000
  (`--ctx 16384`) and 64,000 (`--ctx 64512`). About 1.2 h.
- **Expectation**: within 5 % below the rates of `5b0750e0` in `2026-11-29-metal-bf16-kv.md` (the same code plus the
  multi-token attention and the add-RMSNorm fusion that are not in this state): Ornith 16K decode 29 to 32 and
  prefill 340 to 365, 64K 20 to 22 and 165 to 175 tok/s; Bolt 16K 17 to 18.5 and 150 to 158, 64K 12 to 13 and 114 to
  121 tok/s. Main has no Metal backend for these models, so there is no arm to compare against.
- **Active tooling**: none; `hw_report.py` and `quiet_check.py` before and after.

## Results (2026-11-29)

Conditions at the time of the checks (17:24): load average 9.6 (my own build of the test targets just finished), other
programs 12.5 % of all CPU threads, quiet check warning. Correctness runs, not timing.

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
