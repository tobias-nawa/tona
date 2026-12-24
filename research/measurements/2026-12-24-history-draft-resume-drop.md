# History drafts that resume after an inserted or changed span: drop record (#1640)

Date: 2026-12-24

Decision: not in rc.9. The gain is real and small, and the code sits on the decode path. The code stays on the branch
`feat/rc9-drafts`.

## Plan (written before the run)

- **PROOF:** does `TONA_SUFFIX_RESUME=1` raise decode speed (tokens per second, never ms per pass, since the drafts
  change the pass width) on edit turns, keep short answers not slower than 0.5%, and give the same text at temperature 0
  in `TONA_DETERMINISTIC=1`? Pass: lower 95% bound of the edit gain above 1.00 and mean at least +2%, short answers not
  slower than 0.5% by interval. Drop: upper bound below 1.02.
- **NOT BIGGER:** 8 edit prompts per pair (insert a block, change a line, delete three comment lines, rename an
  identifier, two each), 30 short prompts at 256 tokens, two prompts for equal text. A second pair only if the first
  interval lies across a line. A set with scattered changes (6 files) only after the first result.
- **STOP:** a verdict script after each pair; the runner checks after every request.
- **Expectation:** edit decode +2 to 10% (offline counts: 3.25 to 3.44 tokens per pass on foreign edit calls, +22% history
  share, `2026-12-22-history-draft-resume-offline.md`).
- Model Ornith 1.5 35B Q4_K_M, greedy, one request at a time, Lookback off, paired off/on over the same prompt, one server
  start per arm, no `TONA_DETERMINISTIC` for speed.

## Result

| Set | Pairs | Mean ratio on/off (tokens per second) | 95% interval | Text |
|---|---:|---:|---|---|
| Single change per file | 15 of 16 comparable | 1.004 | 0.9975 to 1.0104 | equal in 15 of 16 (one pair of different answers excluded) |
| Several scattered changes, equal text | 8 | 1.015 | 1.011 to 1.019 | equal; 4 of 12 pairs wrote different text and are left out |
| Short answers (30 prompts, 2 pairs) | 60 | 0.9975 | 0.9918 to 1.0031 | 55 of 60 equal (float divergence between runs) |
| Equal text with `TONA_DETERMINISTIC=1` | 2 | n/a | n/a | same sha in both prompts |

Per pass: the baseline (resume off) is at 7.67 tokens per pass on the single-change edits, with resume 7.63; the decode
rate is 260.8 and 261.4 tokens per second. With at most 8 tokens per pass the history draft finds the copy again within
4 tokens after one change, so there is no room left. The renames that touch many places gain 3%. The scattered-change set
gains 1% to 2.4% on every comparable prompt (10 of 10 positive).

## Open point

Renames in many places: the replies ran to the 4,096-token limit in both arms, at 3.05 and 2.72 tokens per pass, and
the two arms wrote different text, so the ratio is not comparable (0.85 to 1.45). That is where a later attempt starts:
find why the copy breaks there (many changes close together, text reordered) with the per-pass trace, not with another
speed run.

Not covered: CUDA and Metal (host code only), short answers beyond 60 replies (a loss of up to 0.8% cannot be excluded
by the interval), and models other than Ornith.

## Test conditions (A4b, 2026-12-24)

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.1 GiB held by others before the run, 0 % busy before the run
- RAM: 60.5 GiB, 45.1 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.16.26385-0000000
- TONA_* variables: none set in the shell; the arms set `TONA_LOOKBACK=off` and `TONA_SUFFIX_RESUME=1` for the on arm
- Load average (1, 5, 15 min) before: 4.39, 11.41, 12.98; other programs 0.1 % of all threads
- Commit: `00ee9de5` (the same code as `6bb8474f`)
- Quiet check before (2026-12-24 00:57:20) and after (2026-12-24 01:07:45): warning, exit 1 (1.1 GiB of 15.9 GiB VRAM held by the desktop); no other warning
