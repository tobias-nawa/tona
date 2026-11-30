# Hit experts before the promoted copies on the Bolt offload engine (RTX 4090, 2026-11-30)

Port of lever 1 of `2026-11-30-cuda-coder-offload-4090.md` to `nh_seq.cu` and `nh_runner.cu` (`TONA_CUDA_SPLIT_HITS`, default on): `plan_layer` records
`n_hit_work` and waits only for the fills of earlier passes before the hit kernels; `wait_promoted` before the promoted range. The expert part of a layer runs over a
range of the work list (up kernels read `xl_xq`, so the squared activations go to `xq` at the item offset without a conflict; no extra buffers).

## Plan

Bolt offloaded (`TONA_VRAM_GB=14`), server decode, code task (256 tokens, temperature 0), plain and dflash, 3 rounds x (off, on) interleaved, 1 cold and 3 warm requests per start;
expectation: smaller gain than the Coder (experts copy in 0.05 ms against 0.10 ms), 1 to 3 %; output SHA equal for every request (bit-identical by construction).

## Result (warm requests, decode tok/s; raw `work/results/rtx4090vm/2026-11-30-persistent/bolt_split_server.txt`)

| mode | off | on | gain |
|---|---|---|---|
| plain | mean 90.5 (88.7 to 91.5) | mean 92.0 (91.9 to 92.2) | +1.7 % |
| dflash | mean 163.0 (152.9 to 168.6) | mean 165.0 (159.1 to 171.0) | +1.2 % |

One output SHA (`a202f4927e9a2874`) in all 24 requests of both settings and both modes. The startup calibration measured `cpu 0.25 to 0.44 ms` per call
under steal and promoted every miss in all starts. Below the 2 % mark in the mean, positive in both modes, spread of the off setting larger than of the on setting.
