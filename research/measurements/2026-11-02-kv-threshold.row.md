date: 2026-11-02
question: From which KV size is the KV in pinned RAM equal or better than in VRAM, for decode and prefill (#82)?
setup: server MTP, one build (main 0620741), A `IE_KV_HOST=0` against B `=1`; `ab.py` `server,bench-set` at ctx 16384 (4 rounds), 32768 (4), 49152 (4), 70000 (2), prompts 2000 to 64000, 600 decode tokens, `IE_DIAG=1`; `IE_DETERMINISTIC=1` 2 rounds per ctx
result: RAM against VRAM: **decode** equal at 16384, +0.9 to +1.2 % at 32768, +1 to +2 % at 49152, +2.3 to +3.7 % at 70000 (set code +3.1 %, text +3.3 % at 70000); **prefill** of 6-16K new tokens -1 to -2 % (32768 to 70000), 13K+ new tokens +0.2 to +4 %, unstaged 2000 +0.7 to +1.7 %; slots VRAM 82 / 77 / 71 / 65, RAM 88 / 87 / 87 / 86; SHAs equal in all runs; threshold stays 1 GiB
file: research/measurements/2026-11-02-kv-threshold.md
