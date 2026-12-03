date: 2026-11-11
question: Mac (M1 Max, #108 M0): how long may a command buffer wait on a CPU event before macOS aborts it, and does the GPU accept work afterwards?
setup: `bench/mac/timeout` (waits of 2.5 to 7 s rising, stop at the first abort; probes on the same and a new queue), **one run** (provokes a timeout; released by the maintainer); AC power, GPU idle
result: 4.5 s completes, **5 s aborted at 5.002 s** (`kIOGPUCommandBufferCallbackErrorTimeout`, not `accessRevoked`); both queues accept work right after the abort
file: research/measurements/2026-11-11-mac-timeout.md
