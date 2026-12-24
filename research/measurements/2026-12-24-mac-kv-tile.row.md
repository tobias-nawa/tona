date: 2026-12-24
question: Mac (M1 Max 32 GB): what does one dequantized KV tile per threadgroup give the int8 decode attention of Ministral 3 and the int8/int4 global visits of Inkling 2 Mini?
setup: Apple M1 Max, 32 GiB, macOS 27; Ministral 3 14B Q4_K_M, Inkling 2 Mini IQ3_S without drafter; tona-bench -d 128, build 30862a9dc against the tile, 4K 3 rounds (Ministral two pairs, both orders), 64K one round
result: **decode** Ministral 25.75/25.61 to 26.74/26.55 tok/s at 4K (+3.7%), 8.88 to 10.94 at 64K (+23%); Inkling 24.37 to 25.02 at 4K (+2.7%), 13.70 to 15.72 at 64K (+15%); **prefill** unchanged within 0.2%; outputs bit-identical
file: research/measurements/2026-12-24-mac-kv-tile.md
