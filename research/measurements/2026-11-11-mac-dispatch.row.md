date: 2026-11-11
question: Mac (M1 Max, #107): what does a dependent Metal dispatch, an ICB dispatch and a command buffer round trip cost?
setup: `bench/mac/dispatch` (1,000 dependent one-threadgroup dispatches per command buffer, 20 samples; 500 round trips), 3 runs; AC power, load 16 (provisional)
result: **~1.7 to 2.0 µs per dependent dispatch** (one encoder, encoder each and ICB alike); command buffer round trip **170 µs** median, p99 290 to 325; pipelined command buffers 23 µs each; 1,000 steps per token = ~2 ms of a 15.3 ms pass
file: research/measurements/2026-11-11-mac-dispatch.md
