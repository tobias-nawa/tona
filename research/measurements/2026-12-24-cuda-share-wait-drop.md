# TONA_SHARE_WAIT on CUDA: not ported (computed, #1638)

Date: 2026-12-24

Decision: not ported to CUDA and not needed on Metal. `TONA_SHARE_WAIT` is a HIP megakernel setting. The CUDA backend
already overlaps the shared expert with the host wait, and the HIP gain is below the keep threshold.

## What the setting does

The shared expert (gate, up, down of the model's always-on expert) does not depend on the routing. In the HIP megakernel
every block waits at `host.wait` while the CPU plans the routed experts. With `TONA_SHARE_WAIT=1` (the default) all blocks
except block 0 compute the shared expert during that wait (`runtime/mega_build_bufs.cpp`, `kernels/mega_kernel.h`);
`TONA_SHARE_WAIT=0` computes it in `moe.gate_up` after the wait. It concerns one expert of the model, not experts shared
between parallel conversations.

## HIP measurement (research/measurements/2026-10-24-misses.md)

Throughput test B = 4, real experts, 2 runs each: 37.56 / 37.67 ms per pass without, 37.47 / 37.47 ms with. Gain 0.09 to
0.20 ms of 37.6 ms, 0.24% to 0.5%. Below the 2% bar of the keep threshold and bit-identical either way.

## CUDA

The CUDA decode graph has no barrier that holds the compute units: the layer forks the shared expert onto a second
stream before the routed experts for Ornith (`Runner::fork_layer_sh`, `encode_layer_sh`, qwen35moe/runner.cu) and joins
it before `k_moe_combine`, and the lookahead router runs on a third stream (`lookahead.h`). Ornith therefore already runs
the shared expert beside the host plan and the routed experts. The Coder (qwen4exp/q4_runner.cu) runs it in order on
the one stream, so it has the situation HIP had before the setting; the same ceiling applies to it. The only possible
gain is the part of the shared expert that still lies on the critical path after the fork, and the HIP number bounds it:
the shared expert of a layer is a few percent of the layer's time, and HIP recovered 0.24% of the pass with the whole
of it.

Computed ceiling on CUDA: below 0.5% of a pass, with the stream version already in place. Next step if a profile ever
shows the join waiting on `ev_sh_done_`: give the side stream a higher priority (`cudaStreamCreateWithPriority`); no
measurement was taken because the ceiling is below the keep threshold.

Searched on 2026-12-24 in the repository only (no new paper involved); found nothing newer than the October note.
