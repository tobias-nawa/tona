# Tower placement D2: resident in VRAM against streamed from host memory (plan, not run) (#46)

## Plan

Status: planned only. The run needs a quiet machine (`python3 tools/quiet_check.py` green before and after) and the whole GPU.

- Question: does keeping the Ornith tower (883 MB BF16) resident in VRAM pay for what it costs, or is streaming it layer by layer from pinned host memory
  (the default) as fast? Decision: resident only if the encode time of a typical image (230 to 480 tokens) drops by more than 10 % of the
  image request's wall time and the VRAM given up (883 MB) costs no expert slots of the reference model; otherwise streamed stays.
- Scope: `tona-server` Ornith 1.5 35B (Q4_K_M, context 32,768), images of `bench/vision/` (`run_tona.py`), both placements, greedy, `max_tokens` 1.
  Per placement: 1 warm-up round and 5 measured rounds of the 20 images (encode phase and request wall time from `/status`), then the 1,224-token page alone, 5 runs.
  Text-only control: `scripts/ab.py` decode and prefill of a text prompt of 4,096 tokens, A = streamed, B = resident, 3 rounds A/B/A/B (rule 1: text must not get slower).
- Expectation: streamed encode 0.4 s plus the layer transfers; the tower is 883 MB over PCIe at the measured link rate (about 50 ms if not overlapped with compute);
  expected difference resident against streamed 0 to 60 ms per image (tolerance: 30 ms noise). Source: `2026-11-29-vision-hip-encoder.md` (0.40 s encode, resident placement)
  and the PCIe rate in `docs/backends/reference-platform.md`.
- Active tooling: none (no `TONA_DIAG`, no profiler); `--load-log` of `scripts/ab.py` on.
- Duration: about 40 minutes with the model load of each placement.

## Result

Not run.
