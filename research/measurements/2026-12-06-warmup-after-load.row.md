date: 2026-12-06
question: Does the rebased post-load warm-up (#153, PR #168) pass server golden and remove first-request 2K prefill cold starts on current main?
setup: ab.py server 2000:200, ctx 262144, RX 9060 XT (gfx1200), Coder IQ1_M + MTP Q8_0, A TONA_WARMUP=0 vs B default (8 production + 3 TONA_DETERMINISTIC=1 rounds); scripts/golden-server.sh (34 outputs)
result: **Prefill** 2K first request median 1,278.6 to 1,583.1 tok/s (+23.8 %, deterministic 1,297.9 to 1,627.1, +25.4 %); **decode** equal (median 70.1 vs 70.4 tok/s); warm-up +1.00 s (0.94-1.04 s), 0 stashed; 34/34 server golden files and all A/B SHAs (`c6f21bbc824ba71d`) 100 % byte-identical; quiet check warning (1.3 GiB VRAM baseline, transient host swap in round 1)
file: 2026-12-06-warmup-after-load.md
