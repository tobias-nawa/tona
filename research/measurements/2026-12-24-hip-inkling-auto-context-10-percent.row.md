date: 2026-12-24
question: Does the automatic context of Inkling 2 Mini cost a short chat more than 10% decode speed against the 65,536 context on a 16 GB AMD card with 12 GiB left free?
setup: Inkling 2 Mini IQ3_S with the drafter, RX 9060 XT (HIP) with 12.0 GiB held free, build 68cb8e4a, order A B B A, three chats of about 2K prompt tokens each, two runs (loaded and quiet machine)
result: **decode** loses 9.0% (+-3 points) with the automatic context against 65,536 on the quiet machine (62.70 against 68.93 tok/s) and 11.7% under a load average near 29; the plan predicts 10.0%
file: research/measurements/2026-12-24-hip-inkling-auto-context-10-percent.md
