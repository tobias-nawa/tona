# App tool-calling eval on 29 cases, baseline raised (#1637)

Date: 2026-12-24

## Plan (written before the run)

- **Decision served:** the eval gained an agent-sized case (13.6k prompt tokens, context 65536) after the baselines were measured on 28 cases, so the minimums were one case looser than intended. Both default models are run once on the 29 cases; if neither shows a new failure, the baseline moves to this run with the same distance as before (minimum one below measured).
- **Scope:** `just --no-deps test-app-tools` (default models `inkling-2-mini`, `qwen4-35b-a3b`), one deterministic run each (`TONA_DETERMINISTIC=1`), context 65536, 29 cases, HIP backend, `tona-server` built from `69f6e51b`. No speed is claimed.
- **Expectation:** the failed cases equal the ones of `2026-12-21-app-tools-recheck.md`, and the agent-sized case passes (27 of 29 for both models, tolerance one case).
- **Active tooling:** the recipe, one GPU job at a time behind the queue.

## Result

| Model | Pass | Rate | Minimum before | Minimum now | Failed cases (outcome) |
|---|---|---|---|---|---|
| inkling-2-mini | 27/29 | 93.1% | 25 | 26 | `canvas_launch_keypoints_en` (wrong tool), `neg_archive_upload_de` (false positive) |
| qwen4-35b-a3b (`--mtp` from the catalog) | 27/29 | 93.1% | 24 | 26 | `canvas_db_comparison_table_en` (bad arguments), `weather_puchheim_explicit` (false positive) |

Language slips 0 and raw tool leaks 0 for both. Every failed case also failed in the 28-case baseline of `2026-12-21-app-tools-recheck.md`. No case that passed there fails now. `qwen4-35b-a3b` passes `neg_archive_upload_de`, which failed in the baseline; the agent-sized case passes for both models. The baseline file records 27 of 29 and a minimum of 26 for both models. `ornith-1.5-35b-a3b` was not run and keeps its 28-case entry.

### Test conditions

- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM
- Backend: HIP, build `69f6e51b`
- Context 65536, `TONA_DETERMINISTIC=1`, one run per model
- `tools/hw_report.py` and `tools/quiet_check.py` were taken separately from the run, while other jobs of the same queue used the card, so their load figures do not describe the run.
