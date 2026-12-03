date: 2026-11-02
question: Which golden checks does a change need (#89)? `tools/select_checks.py` on the last 15 merges of main, and two `gpu-status.sh` runs
setup: build graph of `work/build/merged`; no rates
result: Golden time over 15 merges 7572 s selected against 8203 s before (631 s saved: only the merge that changed `gpu-status.sh`); 10 of 15 change `engine/CMakeLists.txt`, which selects everything; graph and `#include` closure agree (147 of `ie-gpu-gen`, 181 of `ie-server`); the all-golden run takes 628 s (the five checks, server 107 s); runs: scripts only skips all five, a header in `engine/backends/hip/` runs all five, identical
file: research/measurements/2026-11-02-select-checks.md
