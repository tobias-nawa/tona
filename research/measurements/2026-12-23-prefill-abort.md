# A client that leaves in the middle of a long prompt: the wait of the next request (#1638)

## Plan

- **Question**: When a client closes its connection during a long prompt, how long does the next small request wait, and
  does it get the same answer as on a fresh server?
- **Method**: one `tona-server` per model and per build (`TONA_DETERMINISTIC=1`, context 49,152, one slot). A fresh
  small request ("Name one prime number above 100.", temperature 0) gives the reference text and time. Then a streaming
  request with a prompt of about 30,000 tokens is sent and its connection is closed after 2 s. The small request follows
  at once; its wait until the answer is the result. "Before" is the build of 468fbc89, "after" is the build of
  a3a8c69b (abort at every chunk boundary), "with probe" is d3630cbf (the server also probes the connection every
  500 ms; the 5 s ping alone noticed the leaver before).
- **Expectation**: before, the wait is the rest of the prompt (tens of seconds to minutes); after, a few seconds, bound
  by the 5 s ping; with the probe, under 1 s.
- **Workload**: the research notes of this repository joined to 30,000 tokens; the small request has 12 answer tokens
  (200 for Inkling, so that its text is not only the thinking).
- **Active tooling**: `TONA_DETERMINISTIC=1`, ROCm build of the engine; the card was shared with other jobs of the
  maintainers, one job at a time on it.

## Results

Wait of the next request in seconds, one run each. These are waits, not rates, and the machines were not quiet (see the
test conditions), so only the order of magnitude is claimed. All answers equal the answer of the fresh server; the log
of every run has no failed request.

### AMD Radeon RX 9060 XT, `TONA_DETERMINISTIC=1` (all numbers of this table are deterministic mode, which no user runs)

| Model | Prompt tokens | Before | After | With probe | Fresh server | Request after that |
|---|---|---|---|---|---|---|
| Inkling 2 Mini (IQ3_S) | 30,146 | 553.6 | 3.5 | 1.9 | 2.1 | 0.19 |
| Ornith 1.5 35B (Q4_K_M) | 30,213 | 5.95 | 3.3 | 0.28 | 0.37 | 0.09 |
| Ministral 3 14B (Q4_K_M) | 30,225 | 17.7 | 3.7 | - | - | 0.33 |
| Qwen3.8 Flash Next (IQ1_M, MTP) | 30,213 | 12.2 | 3.3 | 0.5 | 0.63 | 0.15 |

The "with probe" row of Inkling runs with 200 answer tokens, so its fresh time (2.1 s) is the time of that longer answer
and the wait after the leaver (1.9 s) is the same work. Ministral was not run again with the probe. The
deterministic mode computes with one slot and no overlap, which is why 553.6 s is far above what a user sees.

### AMD Radeon RX 9060 XT, normal mode (the mode of a user)

Same workload (30,146 prompt tokens, client leaves after 2 s, 200 answer tokens), no `TONA_DETERMINISTIC`, one run each.
"Before" is the build of 468fbc89, "after" the build of d3630cbf (abort and probe). The machine was not quiet: other
jobs of the maintainers built and ran on it, so these are waits.

| Model | Before | After | Fresh server | Request after that |
|---|---|---|---|---|
| Inkling 2 Mini | 14.55 | 2.12 | 1.71 | 1.35 |

### AMD Radeon RX 9060 XT, normal mode, with the DSpark drafter (as the setup starts Inkling)

The server of the table above runs without a drafter when none is named. This repeat starts it with `--dflash` and the
DSpark drafter file that `toolchain/models.toml` names for the model, so the command line is the one of the setup. Same workload and builds, one run each, `ABORT_NORMAL=1`; the card was shared (waits, not
rates).

| Model | Prompt tokens | Before | After | Fresh server | Request after that |
|---|---|---|---|---|---|
| Inkling 2 Mini, drafter | 30,146 | 14.15 | 1.72 | 1.31 | 0.95 |

Both answers equal the answer of the fresh server; no failed request in either log.

### NVIDIA GeForce RTX 5060 Ti, normal mode (the mode of a user) (the mode of a user)

| Model | Prompt tokens | Client leaves after | Before | After |
|---|---|---|---|---|
| Inkling 2 Mini | 59,585 | 5 s | 40.2 | 0.66 |
| Ornith 1.5 35B | 60,585 | - | - | 1.24 |

Run by the CUDA worker with the engine of the abort branch; the Ornith row has no "before" in the notes of that run.

### Mac (M1 Max), `TONA_DETERMINISTIC=1`, before the faster probe

| Model | Prompt tokens | Before | After |
|---|---|---|---|
| Inkling 2 Mini | about 30,000 | 343.2 | 7.1 |
| Ornith 1.5 35B | about 30,000 | 87.2 | 2.3 |

The Mac and NVIDIA rows were measured by other workers of the maintainers on the commits named in the pull request
text; their raw logs are not in this file. Not measured: Windows.

The wait of the "after" column is the 5 s ping: a client that left at 2 s is noticed at 5 s and the backend stops at its
next chunk. With the probe the server notices within 500 ms.

### What was checked besides the waits

- The abort leaves the slot clean: the next request got the text of a fresh server in every run, and a checkpoint that
  was being written in pieces ends with the abort (unit tests `pieces_job`, `prefill_layer_yield`).
- `tona-check` int4 NLL of the 2,965 values of the Inkling probe text is byte-identical to the build before
  (sha256 begins `d3fe9b898009e661`); the abort does not change numbers.

### Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 0.91 GiB held by others before the run
- RAM: 60.5 GiB
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.1.52802-9999
- Quiet check: not ok during the runs (other jobs of the maintainers shared the machine and the card, load average
  above 15); the waits above differ from run to run by more than the rates of a quiet machine would.
