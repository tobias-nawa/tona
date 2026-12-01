# KV split reserve follows the priority (#136)

## Plan (written before the runs)

- Change: `plan_kv_split` (`engine/gpu/mega_alloc.cpp`) reads the VRAM reserve through
  `effective_vram_reserve_mb(priority())` instead of a fixed 1024 MB default, like the slot planner and the VRAM
  governor. At the default priority (balanced) without `TONA_VRAM_RESERVE_MB` the value is 1024 MB, as before
  (`engine/tests/test_kv_pool.cpp`).
- Question: is the change bit-identical at the default priority? Runs: change class C5 checks of
  `tools/select_checks.py` (golden gpu, cpu plan, prefill, prefill dflash, server) and R4 (`scripts/ab.py`,
  `TONA_DETERMINISTIC=1`, the 30K and 130K reference requests against `bench/sha.toml`). Rates are not read; R5 (speed
  before and after) is a separate run.
- Expectation: every golden identical, both SHAs equal to `bench/sha.toml` (`ee58880d3f5b558f`,
  `7d2996546076d1b0`). Any difference is a finding.
- Active tooling: `TONA_DETERMINISTIC=1` for R4, no other `TONA_*`.

## Results (2026-11-30)

Commits `9c25abe4` (first version) and `a226b9d5` (the read moved into `vram_reserve_bytes`, final head); both checks gave the same result on both. `scripts/gpu-status.sh --own --keep-going` (dry run): golden identical for prefill dflash, gpu, cpu
plan, server and prefill, status text `C8: golden identical (...)`, still needed by its own message: pressure series.
R4: `scripts/ab.py --workload server --targets 30000,130000 --env TONA_DETERMINISTIC=1`, same build in both arms, two
rounds: SHA 30000 `ee58880d3f5b558f` and 130000 `7d2996546076d1b0`, both stable, A = B, equal to `bench/sha.toml`.
`test_kv_pool` passes. R5 (speed before and after) is not run.

Test conditions: RX 9060 XT gfx1200 15.9 GiB, 1.75 GiB VRAM held by others, Ryzen 9 9950X, 60.5 GiB RAM, hip
7.16.26385, no `TONA_*` set in the shell; quiet check at the end: warning (VRAM held by others, the system swapping).

Final head `a226b9d5`: `gpu-status.sh` dry run `C8: golden identical (prefill dflash;gpu;cpu plan;server;prefill)`; R4 SHAs again `ee58880d3f5b558f` and `7d2996546076d1b0`, A = B = `bench/sha.toml`. `just lint` and `just test` green.
