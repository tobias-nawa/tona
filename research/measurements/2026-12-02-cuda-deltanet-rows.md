# DeltaNet state update over several blocks per V head on the CUDA backend (#40)

Question: does the split of the DeltaNet state update (`k_deltanet_128_rows` plus `k_dn_norm_gate_128`, 2, 4 or 8 blocks per V head
instead of one) keep its gain on the current layout of main, and is its output bit-identical to the one-block kernel?
Decision served: ship the split as the default (`TONA_DN_SPLIT=1` selects the one-block kernel) when the output is bit-identical in
the unit test and in the engines, and the Ornith MTP decode gains within the tolerance of the earlier result.

## Plan (written before the run)

| Item | Plan |
|---|---|
| Arms | A = `TONA_DN_SPLIT=1` (the one-block kernel of main, same binary), B = auto split (smallest of 1, 2, 4 that gives two blocks per SM: Ornith 32 V heads and Coder 48 on 36 SMs) |
| Exactness | `test_cuda_deltanet` (state and output bytes, NB 1..8, state-only and full, silu and sigmoid gate, splits 2, 4, 8); `TONA_DETERMINISTIC=1` server token SHA (code workload) of Ornith and Coder, A against B |
| Speed | `tona-server` code workload through `bench_server.py`, Ornith and Coder, MTP on and off, 3 rounds, arm order alternating (AB, BA, AB), 1 cold + 5 warm requests per start, `TONA_DETERMINISTIC=0`; decode tok/s median per cell |
| Expectation | Ornith MTP +2.6 %, Ornith plain 0 %, Coder MTP +0.6 %, Coder plain 0 % (earlier branch, same card; the gain is the bench pass time of width 2 to 8, -0.25 ms at width 4); tolerance 2 points |
| Size | the effect is 2.6 % at 15 samples per cell with a spread of 1.5 % between min and max of a cell; 3 rounds x 2 models x 2 modes x 2 arms x about 2 min = about 50 min on one GPU, the smallest that was enough before |
| Active tooling | none; bench and server on GPU 0 with the other GPU idle |

