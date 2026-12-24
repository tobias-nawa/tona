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
- `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` were not run: the machine was loaded by other jobs of the
  farm. The verdict compares layers inside one run and does not depend on speed.

## Result

| Model | Floor | Worst clean layer | Layers lifted by the 1.1 scale (more than 1.3 times) | Verdict |
|---|---|---|---|---|
| Ornith | 1.2e-2 | 1.07 times the floor | 3, 7 | ok |
| Coder | 1.2e-2 | 1.02 times the floor | 3, 7, 11 | ok |
| Bolt | 1.3e-2 | 1.04 times the floor | 4 | ok |

The lifted layers are the attention layers of each model and no linear layer is among them, so the red proof holds on all
three. The decode pass has no layer verdict on CUDA, as designed. The whole script ended with a failure only because of the
line "ornith: MTP switch ... picks DIFFER", a separate check that is not part of this file; a second run with
`TONA_MTP_DYN=0` is pending and goes into the report of that check.

## Decision

The check stays in `backend_mini_check.py` for CUDA with the same limits as on AMD (1.25 and 1.3). The floors are those of the
minis and are not tuned.
