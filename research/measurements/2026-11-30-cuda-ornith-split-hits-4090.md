# Hit experts before the promoted copies on the Ornith offload engine (RTX 4090, 2026-11-30)

Third port of lever 1 (`2026-11-30-cuda-coder-offload-4090.md`, `2026-11-30-cuda-bolt-split-hits-4090.md`): `offload.cu` `plan_layer` records `n_hit_work`, waits only
for earlier fills before the hit kernels, `wait_promoted` before the promoted range; `runner.cu` runs the experts of a layer over a range of the work list. The
gate and up kernels read `xq`, so the quantized activations go to their own buffers (`exp_aq`, `exp_am`), as in the Coder. `TONA_CUDA_SPLIT_HITS=0` restores the old order.

## Plan

Ornith (Q4_K_M, 21.7 GB, hash-checked) offloaded with `TONA_VRAM_GB=14`, server, code task (256 tokens, temperature 0), plain and MTP, 3 rounds x (off, on) interleaved,
1 cold and 3 warm requests per start. Expectation: between the Bolt (1 to 2 %) and the Coder (5 %); one output SHA in every request.

## Result (warm requests, decode tok/s; raw `work/results/rtx4090vm/2026-11-30-persistent/ornith_split_server.txt`)

| mode | off | on | gain |
|---|---|---|---|
| plain | mean 135.2 (134.7 to 135.6) | mean 139.4 (138.2 to 141.4) | +3.1 % |
| MTP | mean 189.7 (176.8 to 197.5) | mean 203.1 (201.6 to 205.0) | +7.0 % |

One output SHA (`364facf3aabd63f4`) in all 36 requests of both settings and modes. `tona-check --widths 42 --ref 4` (deterministic, `TONA_CUDA_CPU_KEEP=0`, `TONA_VRAM_GB=14`):
top-1 4 of 4, 0 of 20 rows not bit-identical, same deviation to the CPU reference (3.4e-2) with and without the split. The calibration chose to promote every miss in all starts
(`cpu 0.27 to 0.37 ms` per call under steal, copy 0.10 ms per expert).
