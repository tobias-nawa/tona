date: 2026-11-14
question: Which commits slowed deterministic decode by -5.65 % in the scale run (#43, rule 1)?
setup: `scripts/ab.py` `b6dd` against bisect builds, `TONA_DETERMINISTIC=1`, `mid`, 2 rounds per step, 9 steps over 27 merges, plus production mode and a scorer-off ablation, load log per start
result: production **decode**@30000 **+2.23 %** [+1.42, +3.04] (not slower); deterministic **decode**@30000: tip -6.19 % [-7.00, -5.38] = **#125 scorer (4585043) -3.25 %** (tokens per pass 2.93 -> 2.80, scorer off -0.16 %) + **#130 Q6_K_T decoder (3517701) -3.2 %** (same tokens per pass, pass slower, k_mega code +4.7 %, cause ungeprueft); prefill +1.2 %
file: research/measurements/2026-11-14-pc-det-decode-bisect.md
