date: 2026-11-18
question: Does the LDS-only workgroup barrier (`lds_sync`, 77 sites of the megakernel op headers, fattn tile, prefill attention and GEMMs) change decode or prefill speed (#163, B7)?
setup: `ab.py` short, set, mid, 6 rounds, A the build before, B the change, 9950X
result: **prefill** at 30K +0.96 % [+0.46, +1.46] (decided), at 2K +1.15 %; **decode** +0.3 to +0.75 % (undecided, no metric below 0); SHAs of A and B equal, goldens identical
file: research/measurements/2026-11-18-b7-lds-barriers.md
