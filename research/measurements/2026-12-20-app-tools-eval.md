# App tool-calling eval after the workspace tool sets (#1513, #1541)

Plan: one deterministic run (`TONA_DETERMINISTIC=1`, context 16384) of `bench/agent/app_tools_eval.py` per model on
the 28 cases (24 full-workspace cases plus 4 empty-workspace cases), with the chat prompt and both tool sets read from
`bench/agent/app_tools_chat.json` (31 and 24 tools). Question: do the new pass floors hold, and does the empty-workspace
set send a model to a tool it does not have? Expectation: each model within 1 case of its earlier rate (24 cases).
Quality only; no speed is claimed. Engine: a `tona-server` build of main on the HIP backend.

| Model | Pass | Rate | Earlier (24 cases) | New floor |
|---|---|---|---|---|
| inkling-2-mini | 26/28 | 92.9% | 21/24, 87.5% | 25 |
| qwen4-35b-a3b (`--mtp` drafter) | 25/28 | 89.3% | 21/24, 87.5% | 24 |
| ornith-1.5-35b-a3b | 24/28 | 85.7% | 20/24, 83.3% | 23 |

Language slips 0 and raw tool leaks 0 for all three.

First run, before the schema fix: the transcript widget's `source` field named `list_sources`, which the
empty-workspace set leaves out. ornith-1.5-35b-a3b called `list_sources` in both "What is in my sources?" cases. After
the field stopped naming the tool (a Go test now checks that no sent schema names a left-out tool), no model called a
tool it was not given; ornith-1.5-35b-a3b answers those two cases with `list_canvas`, a read-only call the case counts
as a false positive.

Failed cases after the fix:

- inkling-2-mini: `canvas_launch_keypoints_en` (wrong tool), `neg_archive_upload_de` (called `list_sources`).
- qwen4-35b-a3b: `weather_puchheim_explicit` (false positive), `canvas_db_comparison_table_en` and
  `neg_archive_upload_de` (arguments).
- ornith-1.5-35b-a3b: `inline_chart_temps_de` and its empty-workspace copy (series missing), both
  `empty_sources_question` cases (`list_canvas`).

The recipe `just test-app-tools` did not start qwen4-35b-a3b (`a qwen4exp model needs one of --dflash and --mtp`);
the baseline now lists `server_args` per model and the recipe passes them.

### Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.58 GiB held by others before the run, 1 % busy before the run
- RAM: 60.5 GiB, 48.7 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.1.52802-9999
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 9.42, 12.47, 10.86
- CPU use by other programs over 0.5 s: 13.0 % of all threads, swap in use 8.0 GiB
- sandbox: no
- Commit: `9818a7e8` (dirty tree)
