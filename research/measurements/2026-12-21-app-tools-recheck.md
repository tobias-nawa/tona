# App tool-calling eval re-run through the recipe, drafter from the catalog (#1296)

Date: 2026-12-21

## Plan (written before the run)

- **Decision served:** (1) `just test-app-tools` must start `qwen4-35b-a3b` with its drafter taken from the model catalog, not from a path in the baseline. (2) Issue #1296 reports `inkling-2-mini` at 19/24 against a floor of 20; the baseline on `main` has since moved to the 28-case set (26/28, floor 25, `2026-12-20-app-tools-eval.md`). Is that level reproducible, with the same failed cases?
- **Scope:** `just --no-deps test-app-tools inkling-2-mini qwen4-35b-a3b`, one deterministic run each (`TONA_DETERMINISTIC=1`, context 16384), 28 cases, HIP backend, `tona-server` built from `main` at 3771db20. The drafter of `qwen4-35b-a3b` comes from `toolchain/models.toml` through `bench/agent/app_tools_launch.py`.
- **Expectation:** both gates pass; the failed cases equal the ones in `2026-12-20-app-tools-eval.md` (inkling-2-mini: `canvas_launch_keypoints_en`, `neg_archive_upload_de`; qwen4-35b-a3b: `weather_puchheim_explicit`, `canvas_db_comparison_table_en`, `neg_archive_upload_de`). Tolerance: none on the failed-case sets, since the run is deterministic.
- **Active tooling:** the recipe, with one GPU job at a time under the shared lock. Quality only; no speed is claimed.

## Result

| Model | Pass | Rate | Floor | Failed cases (outcome) |
|---|---|---|---|---|
| inkling-2-mini | 26/28 | 92.9% | 25 | `canvas_launch_keypoints_en` (wrong tool), `neg_archive_upload_de` (false positive) |
| qwen4-35b-a3b (`--mtp` from the catalog) | 25/28 | 89.3% | 24 | `canvas_db_comparison_table_en` (bad arguments), `neg_archive_upload_de` (false positive), `weather_puchheim_explicit` (false positive) |

Language slips 0 and raw tool leaks 0 for both. Pass counts and failed cases are the same as in `2026-12-20-app-tools-eval.md`, so the recorded baseline is the measured level; no baseline number changes. The server for `qwen4-35b-a3b` started with `--mtp work/models/qwen4-35b-a3b/mtp-Qwen4-35B-A3B-Q8_0.gguf`, the file the catalog entry `mtp-qwen4-35b-a3b-q8_0` names.

The 19/24 in the issue was measured on `7c5f04ad` with the 24-case harness, which sent every chat tool set unchanged. That harness is gone (#1513, #1578), so the two lost cases cannot be replayed; what holds is that the level of the current harness is reproducible with identical failed cases across the 2026-12-20 and 2026-12-21 runs.

### Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 2.22 GiB held by others before the run, 0 % busy before the run
- RAM: 60.5 GiB, 52.7 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.16.26385-0000000
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 6.0, 6.81, 5.19
- CPU use by other programs over 0.5 s: 6.3 % of all threads, swap in use 8.0 GiB
- sandbox: no
- Commit: `3771db20`
-   - warning: other programs use 6.3 % of all CPU threads
-   - warning: 2.22 GiB of 15.9 GiB VRAM are held by others
