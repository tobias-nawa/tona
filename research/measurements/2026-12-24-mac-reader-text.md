# Page reader text model on Metal (MinerU 2.5 Pro, Q8_0 text, F16 tower on the CPU)

## Plan

- Scope: `tona-reader-metal` (engine/backends/metal/tools) on one crop of `bench/vision/images/hard-dense-page.png`
  (900 x 300 from the top left, raw RGB), prompt `\nText Recognition:`, at most 200 new tokens, 8 CPU threads.
  Each round reads the crop on the CPU path, then with the Metal text model (tower on the CPU), and compares the
  texts. 3 rounds, about 25 s each, 2 minutes in all.
- Expectation, from the development runs of the same day: texts equal in every round (exit 0); 377 prompt tokens
  (352 of the image), 99 new; the text model on the GPU 0.80 s for 100 calls (+-15%); request 7.0 s on the GPU path
  and 8.8 s on the CPU path (+-10%), the difference being the text model's share (the tower runs on the CPU in both).
- Active tooling: none; default switches, a fresh HOME under work/tmp, model files of revision f58cafd5 (SHA-256 as
  in the Hub API).

## Conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: no toolkit found
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 3.93, 4.55, 9.82
- CPU use by other programs over 0.5 s: 15.0 % of all threads
- sandbox: no
- Commit: `d488d6ce9` (dirty tree)
- Battery: 100%, on AC power

Quiet check before and after: warning both times (other programs 13.1% and 17.2% of all CPU threads, load average 4.01 and 6.53); the run went ahead with that load, as the CPU path's times show it.

## Results

| Round | Texts | CPU path request | Metal path request | Text model on the GPU (100 calls) |
|---|---|---|---|---|
| 1 | equal | 8.62 s | 7.11 s | 0.801 s |
| 2 | equal | 8.76 s | 7.07 s | 0.812 s |
| 3 | equal | 8.74 s | 7.16 s | 0.810 s |

377 prompt tokens (352 of the image), 99 new tokens in every round.

## Reading against the plan

- Texts equal in 3 of 3 rounds, as expected.
- Text model 0.80 to 0.81 s for 100 calls (one prompt pass of 377 rows, 99 decode steps), inside the expected 0.80 s
  +-15%. A decode step is about 6.5 ms; the GPU time of one step is 5.9 ms, 0.23 ms per layer (one development run
  with GPU timestamps).
- Requests 7.07 to 7.16 s on the Metal path, 8.62 to 8.76 s on the CPU path, inside +-10%. Both spend about 6.2 s in
  the tower on the CPU, which is the next part to move.
- During development, GEMMs for the decode steps took 1.2 ms per layer at one row (31 ms per step): the GEMM grid has a
  threadgroup per 64 output rows, so the 128-row k and v products ran on 2 threadgroups. Decode passes (at most one row
  per sequence) now take the mat-vec kernels of the chat models, prompt passes the GEMMs.
