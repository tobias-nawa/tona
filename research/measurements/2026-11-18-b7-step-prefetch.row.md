date: 2026-11-18
question: Does prefetching the next step descriptor (`s_prefetch_data`, MegaOp 184 bytes) in the verify kernel shorten the step loop (#163, B2)? Rejected
setup: `ab.py` short, set, A the build before, B the prefetch, 9950X; two variants (builtin on `ops + o + 1`, 6 rounds; inline asm on the current pointer, 4 rounds)
result: **decode** slower in both: -1.0 to -1.4 % (variant 1), -0.9 to -1.9 % (variant 2, except decode@2000 +0.3 %); prefill equal; SHAs equal; reverted
file: research/measurements/2026-11-18-b7-step-prefetch.md
