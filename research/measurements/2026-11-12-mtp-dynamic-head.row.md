date: 2026-11-12
question: Does a low-rank scorer that picks exact head rows outside a 16,000-id static list (`TONA_MTP_SCORER`, now default) raise decode with the MTP drafter (#125)?
setup: main 1f17a93 as base, this branch rebased; fixed depth 7 (20 arms), adaptive `ab.py` `set` (7 arms against the base, 3 to 6 rounds), `short` deterministic 6 rounds with `TONA_MTP_SCORER=0`, goldens
result: on main 1f17a93: decode code +1.51 % [+0.31, +2.71], text +1.67 % [+0.78, +2.56] (tokens per pass code 4.672 -> 4.704, text 2.726 -> 2.790); Markdown-weighted 24K list text -4.6 %, dropped; SHAs with `TONA_MTP_SCORER=0` identical, sampled server goldens differ with the default (other draft head)
file: research/measurements/2026-11-12-mtp-dynamic-head.md
