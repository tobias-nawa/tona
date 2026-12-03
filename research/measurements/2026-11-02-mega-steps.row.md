date: 2026-11-02
question: How far can the small steps of the megakernel decode (router, gr.up/down, dn.out, qsa.out, combine, mix, moe.act) still be shortened bit-identically (#101, #37)?
setup: step profile at B=1 (2 runs, csv code, 200 tokens, `IE_BAR_PROF`); `ab.py` main 6be2c3f against the levers, `set` (ctx 32768) and 13,000 tokens, 6 rounds, decode deciding; R4 `IE_DETERMINISTIC=1` mid and long; five goldens; barrier upper bounds with `IE_MEGA_NOBAR_STEPS`
result: **decode** (bench-set code) 88.9 -> 89.8 tok/s (+0.68 %, CI contains 0), text +0.45 % (median; one disturbed round), 13K context +0.42 %; **prefill** unchanged (+0.04 %); pass at B=1 23.7 -> 23.6 ms; text SHAs and expert counts equal, goldens identical; levers 3 (fusion) and 4 (router) dropped by measurement
file: research/measurements/2026-11-02-mega-steps.md
