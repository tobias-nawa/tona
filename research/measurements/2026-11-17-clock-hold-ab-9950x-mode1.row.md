date: 2026-11-17
question: Does the clock hold (`TONA_CLOCK_HOLD=1`, spin on the spare queue) keep the queue effect of 2026-11-12 and leave decode alone (#161)?
setup: `scripts/ab.py` A unset against B hold, workload short, 2 rounds of at most 4, production mode, 9950X
result: **prefill**@2000 -0.11 % [-0.68, +0.46] equal; prefill@2000:write -0.37 %, **decode** -0.42 % and -0.10 % (CIs open, inside the expectation)
file: research/measurements/2026-11-17-clock-hold-ab-9950x-mode1.md
