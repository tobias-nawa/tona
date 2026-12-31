date: 2026-12-23
question: Inkling 2 Mini on HIP (#1640): how much of a 20,000-token prefill is host-RAM reads of experts, and what does the always-on pick counter cost in decode?
setup: RX 9060 XT, `tona-server` with DSpark, automatic context (71 of 128 outer experts per layer in VRAM) against `--ctx 65536` (all resident), one prompt of 20,317 tokens, per-chunk DIAG; counter cost ABBA over 4 starts, 12 request pairs, no drafter; code head `711f3c4e`, machine not quiet
result: host reads 1,729 MB per chunk at about 43 GB/s (link 49 to 53), 6 to 7 % of prefill, a ring saves 0 to 2.4 % (calculated): dropped; at 12 GB/s the share would be about 25 to 30 % (estimate, not measured); counter cost without drafter -0.5 % ms per pass, interval [-1.1 %, +0.07 %] (with drafter the pass count differs, not used); output bit-equal, also on the server path with the drafter
file: research/measurements/2026-12-23-hip-inkling-host-reads-prefill.md
