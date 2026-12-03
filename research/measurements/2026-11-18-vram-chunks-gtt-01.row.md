date: 2026-11-18
question: Does a GTT margin of 3072 MiB instead of 1024 (`TONA_GTT_MARGIN_MB`, 2.4 GB of pins move from GTT to registered userptr) change tokens, decode or prefill (#166)?
setup: same runs as above, arm B `TONA_GTT_MARGIN_MB=3072`
result: tokens identical (SHAs, 30K equals main's reference); **decode** +0.1 to +0.3 %, **prefill** equal, no CI reaches -1 %; the eviction risk of userptr under pressure is not tested (no balloon test)
file: research/measurements/2026-11-18-vram-chunks-gtt.md
