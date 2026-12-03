date: 2026-11-18
question: Longer A/B of chunked slot buffers (`TONA_SLOTS_CHUNKED=1`) against default: is the decode cost below 0.5 % (#166, r3)?
setup: `scripts/ab.py` same build both arms, short and set, 8 rounds alternating, exclusive queue
result: tokens identical (SHA); **decode** B vs A: @2000 -0.06 % [-0.25, +0.13], @2000:write -0.05 % [-0.58, +0.49], set code -0.05 % [-0.51, +0.40], set text -0.11 % [-0.61, +0.39]; **prefill** +0.13 % and +0.04 %. CI edges miss -0.5 % by 0.01 to 0.11 points (one low first round); point estimates about a tenth of r1's
file: research/measurements/2026-11-18-vram-chunks-gtt-r3.md
