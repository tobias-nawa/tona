date: 2026-10-29
question: Does IndexCache (share the block selection across QSA layers, #73) pay off in decode, and what does it cost in quality?
setup: `IE_IDX_SHARE` in the decode program, prefill unchanged; quality: 4,096 tail tokens through the megakernel after 32K / 128K prefill, py / cpp / sh, paired against 12 indexers; speed: server, MTP, `--ctx 262144`, 3 rounds against main
result: decode pass time after 128K / 250K: main 52.1 / 61.5 ms; 8 full layers 49.9 / 56.2 ms (-4.2 % / -8.6 %), 6 full 46.5 / 52.8 ms (-10.6 % / -14.1 %); 8 full passes the quality rule (Δ-log p within ±0.008 nats on six texts), 6 full does not (cpp +0.005); retrieval 128K 24/24; default unchanged
file: research/measurements/2026-10-29-indexcache.md
