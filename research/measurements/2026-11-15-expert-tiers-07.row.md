date: 2026-11-16
question: What does the VRAM governor cost idle, and does it shrink and regrow without changing tokens (#148)?
setup: `scripts/ab.py` A default, B `TONA_VRAM_GOVERNOR=1`, 58 GB class, 3 rounds; fake-free trace (free 3000 / 300 MiB / 3000), 300-token decode loop, governor off against on
result: **decode** code -0.9 %, text -1.0 %, 2K +1.3 %; **prefill** 2K write -0.3 %; trace: 4 generations (1.97 GB) given back in 0.8 s and taken back 120 s after the pressure ended, decode -3.5 % while shrunk, -0.2 % whole; tokens identical in 83 requests and in deterministic mode
file: research/measurements/2026-11-15-expert-tiers.md
