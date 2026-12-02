# Inkling-2-Mini IQ3_S on llama.cpp, RTX 5060 Ti 16 GB (yardstick for the CUDA path, #49)

llama.cpp is a yardstick only: it never blocks a decision.

## Plan (written before the run)

| Item | Value |
|---|---|
| Question | What decode and prefill rate does llama.cpp reach on this model on the 16 GB CUDA class? |
| Scope | `llama-bench`, all layers on the GPU, prefill (prompt 512 and 2048 tokens) and decode (128 tokens), 3 repetitions per cell, GPU 0, nothing else running on the GPU or the CPU cores of the run |
| Expectation | Decode 65 to 110 tok/s at short context, from the 109 passes/s bandwidth ceiling of `research/76-inkling-port.md` times a factor 0.6 to 1.0 (llama.cpp has no drafter in this run); prefill: no estimate, first measurement |
| Tolerance | A result below 50 tok/s decode or above 109 is a finding to explain, not noise |
| Active tooling | none (no profiler, no diagnostics, no test switches, no environment variables set) |
| Build | llama.cpp release b12828 (commit 2881150, first release with the tau fix #33186), CUDA, architecture 120, Release |
| Model | `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, 11,425,259,648 bytes, SHA-256 equals the pin in `toolchain/models.toml` (8a351537...2aa4cb) |
| Host | EPYC 7742 (64 cores, 128 threads), 2x RTX 5060 Ti 16 GB (`sm_120`), GPU 0 for timing |

Quiet check: the machine is rented and runs no other workload of the project; the process list of the host held only
platform services and this run before it started (summed, no program names).

## Result

`llama-bench` b12828, all 99 layers on the GPU (the file is 10.63 GiB, 26.07 B parameters), 3 repetitions, mean and
standard deviation:

| Test | tok/s |
|---|---|
| Prefill, 512 tokens | 1929.81 +- 14.31 |
| Prefill, 2048 tokens | 1773.41 +- 6.54 |
| Decode, 128 tokens (no drafter) | 77.46 +- 0.18 |

Against the plan: decode 77.46 is inside the expected 65 to 110 tok/s; it is 0.71 of the 109 passes/s weight-bytes
ceiling of `research/76-inkling-port.md` (decode at short context, one token per pass). The spread is small (0.2 %).

Conditions: the load average at the start was 5.9 (1 min) because the llama.cpp build had just finished; the run itself
used one core of the host and the GPU. Not repeated on a fully idle host, so the figures are a yardstick with that
caveat. The unit of one repetition is one `llama-bench` test; the run is one process, not three interleaved rounds.
Raw output stays on the rented machine (`bench1.md`); the table above is the aggregate.
