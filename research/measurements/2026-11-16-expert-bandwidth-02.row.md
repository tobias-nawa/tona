date: 2026-11-16
question: Does the expert matvec get faster in verify passes with bit-identical output (#160: sign masks by arithmetic, prefetch before x staging)?
setup: width curve `tona-hip-gen --batch-bench 400` W 1/2/4/8, 3 rounds A B, logits hash; `scripts/ab.py` base against sign-mask build, workload short, 6 rounds, early stopping
result: sign masks (IQ2_S, IQ3_S): pass -0.02 / -0.18 / -0.27 / +0.03 ms at W1/2/4/8 (IQ2_S only), hashes equal; server decode (verify passes with the MTP drafter) +0.16 % [-0.19, +0.51] equal, code request +0.10 % undecided, SHAs equal: kept, inside server noise; prefetch before x staging: +0.2 to +0.9 ms (inline) and +1.8 to +2.6 ms (noinline) per pass, dropped
file: research/measurements/2026-11-16-expert-bandwidth.md
