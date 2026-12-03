date: 2026-10-27
question: Does the code cleanup cost speed? (old `main`, cleanup base, plus megakernel device split)
setup: bench-decode (DFlash2), bench-set + lang (server, MTP), 3 interleaved rounds
result: base = old: decode code 89.4, text 64.8, prefill 1,753 (MTP); DFlash2 csv 92.4, rust 81.0, explain 58.4. Device split: code 87.7 (−1.9 %), text 64.1, DFlash2 −1 %: back to rework
file: 2026-10-27-refactor-speed
