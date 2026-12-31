# CUDA prefill layer check of Ornith, Coder and Bolt (#1641), 2026-12-24

Question: does the layer check of the prefill (`tona-check --layers prefill`, run by `tools/backend_mini_check.py`) give a
verdict on the CUDA minis, and does it find a fault that is planted in the attention of one layer type?

## Plan (written before the run)

- Scope: the minis of Ornith, Coder and Bolt, one run of `backend_mini_check.py --backend cuda --only ornith,coder,bolt`.
  One run per model is enough: the verdict compares layers inside one run (floor and worst layer), not two runs.
- Expectation: clean layers within 1.25 times the floor (the median over linear layers); a scale of 1.1 on the queries lifts
  the non-linear (attention) layers by more than 1.3 times and no linear layer.
- Tooling active: the build of the checked commit and the card queue; the check sets `TONA_CUDA_PREFILL_MIN=1`.

## Test conditions

- Card: RTX 5060 Ti 16 GB (sm_120); build d751bed6.
- `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` ran around the check (run 19:28:13 to 19:29:51 UTC).
  Before: quiet_check warned that other programs used 5.8% of all CPU threads (a build of ours); at the card start it was
  ok. After: ok, 0.0% other CPU use, load average 2.87, 8.81, 24.81.
- hw_report: AMD EPYC 7B13, 122 cores / 122 threads; NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM (0.51 GiB held by others
  before, 0.0 after); RAM 396.4 GiB, 190.0 GiB available; Ubuntu 22.04.5, kernel 6.8.0-59-generic; driver 580.196.07,
  CUDA 13.0; no `TONA_*` set. The commit line reads `unknown` (the farm tree has no git metadata); the build id comes from
  the build's COMMIT file.

## Result

| Model | Floor | Worst clean layer | Layers lifted by the 1.1 scale (more than 1.3 times) | Verdict |
|---|---|---|---|---|
| Ornith | 1.2e-2 | 1.07 times the floor | 3, 7 | ok |
| Coder | 1.2e-2 | 1.02 times the floor | 3, 7, 11 | ok |
| Bolt | 1.3e-2 | 1.04 times the floor | 4 | ok |

The lifted layers are the attention layers of each model and no linear layer is among them, so the red proof holds on all
three. The decode pass has no layer verdict on CUDA, as designed. The first run (without switches) ended as failed only because of the line "ornith: MTP switch ... picks DIFFER", a separate
check that is not part of this verdict. The rerun with `TONA_MTP_DYN=0` gives the same layer verdicts (same floors, same
lifted layers) and "picks equal" on the MTP switch of Ornith and of the Coder (96 head passes without and 96 after the
switch, no entry with h = 0, snapshot bytes equal); the script ends with "identical on 3 of 3 models". So the picks differ
only with the dynamic head rows on.

## Decision

The check stays in `backend_mini_check.py` for CUDA with the same limits as on AMD (1.25 and 1.3). The floors are those of the
minis and are not tuned.
