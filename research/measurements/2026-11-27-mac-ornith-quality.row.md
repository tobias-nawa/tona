date: 2026-11-27
question: Mac (M1 Max 32 GB, #75): does the half MMA mat-vec of Ornith's prefill passes keep the quality of the exact f32 path?
setup: `tona-width-nll` (A passes of 1 token, B passes of 8 with `TONA_METAL_MMA=1`), code, shell, text, 10,000 tokens each planned; `scripts/nll-compare.py`
result: code −0.0001 [−0.0022, +0.0019], shell +0.0014 [−0.0009, +0.0038], text (2,185 tokens, run hit its timeout) +0.0001 [−0.0061, +0.0058] nats; KL 0.0035 to 0.0067, top-1 98.1 / 97.7 / 95.7 %: pass
file: research/measurements/2026-11-27-mac-ornith-quality.md
