# Page reader tower on Metal (MinerU 2.5 Pro, F16 tower, Q8_0 text)

## Plan

- Scope: `tona-reader-metal` (engine/backends/metal/tools) on two images from `bench/vision/images/hard-dense-page.png`
  (raw RGB): the 900 x 300 crop of the text-model run of the same day (1,408 patches), and the whole page, 1700 x 760
  (6,588 patches). Prompt `\nText Recognition:`, at most 200 (crop) and 400 (page) new tokens, 8 CPU threads. Each
  round reads the image on the CPU path, then on the Metal path (tower and text model on the GPU, resident placement),
  and compares the texts. 3 rounds per image: crop about 12 s, page about 85 s each, about 5 minutes in all.
- Expectation, from the development runs of the same day: texts equal in every round (exit 0). Crop: tower 0.73 s
  (+-15%), request 1.55 s (+-15%) against 7.1 s with the tower on the CPU (2026-12-24-mac-reader-text.md). Page: tower
  4.9 s (+-10%), request about 10 s (+-10%), CPU path 69 s (+-10%). Tower rows against the oracle: relative L2 about
  6e-4 (F16 attention, as on HIP and CUDA).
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
- Load average (1, 5, 15 min): 3.36, 6.33, 6.88
- CPU use by other programs over 0.5 s: 7.3 % of all threads
- sandbox: no
- Commit: `5c190b925` (dirty tree)
- Battery: 100%, on AC power

Quiet check before and after: warning both times (load average 3.36 and 6.06, other programs 5.3% of all CPU threads
before); the run went ahead with that load. The CPU path's times match the text-model run of the same day.

## Results

| Image | Round | Texts | CPU path request | Metal path request | Tower on the GPU | Text model on the GPU |
|---|---|---|---|---|---|---|
| crop | 1 | equal | 8.75 s | 1.42 s | 0.596 s | 0.796 s (100 calls) |
| crop | 2 | equal | 8.75 s | 1.42 s | 0.599 s | 0.797 s |
| crop | 3 | equal | 8.81 s | 1.42 s | 0.602 s | 0.796 s |
| page | 1 | equal | 67.76 s | 9.96 s | 4.887 s | 5.002 s (240 calls) |
| page | 2 | equal | 68.28 s | 9.94 s | 4.883 s | 4.983 s |
| page | 3 | equal | 68.08 s | 9.95 s | 4.881 s | 4.998 s |

Crop: 377 prompt tokens (352 of the image), 99 new. Page: 1,672 prompt tokens (1,647 of the image), 239 new. Tower
rows against the oracle: relative L2 6.078e-04 in every round (worst row 4.9e-03).

## Reading against the plan

- Texts and page times as expected. Crop request 1.42 s instead of 7.1 s with the tower on the CPU: 5.0 times faster;
  page 9.95 s instead of 68 s: 6.8 times.
- Finding: the crop tower takes 0.60 s, under the expected 0.62 to 0.84 s. The expectation came from a development
  run before the last two attention changes (softmax on all 32 lanes, K and V staged as half4), which brought the page
  tower from 8.0 to 4.9 s in single development runs.
- The streamed placement (forced in a development build) gave the same rows (same L2) with the crop
  tower at 0.84 s instead of 0.73 s, before the attention changes; it was not part of this run.

## Limits

The page tower splits into 1.85 s outside the attention (development run with the attention skipped) and about
3.0 s of attention. Outside the attention, 8.3 TFLOP of matrix products (32 layers, 6,588 patches) run at about
4.5 TFLOPS. The attention (4 n^2 E per layer, 7.1 TFLOP) runs at about 2.4 TFLOPS. At the F16 rate of the GEMMs it
would take about 1.6 s, so the page tower could reach about 3.4 s. Next step: K tiles of 48 keys with P written over
the scores (threadgroup memory of 32 KB), which halves the fixed costs per key tile.
