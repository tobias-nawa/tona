date: 2026-12-23
question: Mac (M1 Max 32 GB): do the Ministral-specific Metal decode kernels still beat the shared mat-vec path, at any pass width?
setup: Apple M1 Max, 32 GiB, macOS 27; Ministral 3 14B Q4_K_M; `tona-bench -p 2048 -d 64 -b N -r 3` for N = 1 to 8 in normal and deterministic mode; `scripts/ab.py` server workload, A `e2b8f744` against B with the shared path, 4000:256 and 16000:256, 3 alternating pairs; `tona-width-nll` on code and shell; quiet check warning (other programs 8% to 10%)
result: pass time at N = 1 / 2 / 3 / 4 38.4 / 86.5 / 321.4 / 427.7 ms against 36.6 / 70.6 / 98.5 / 116.6 ms (normal mode), equal from N = 5; server decode 4K 25.0 against 26.0 tok/s (+4.74%, interval +3.52 to +5.96), 16K 17.3 against 18.8 tok/s (+8.89%, +8.28 to +9.51); prefill 4K +0.06%, 16K -2.96% from a 6 s stall every sixth server start in both arms; quality pass (delta -log p at most 0.0002 nats); kernels removed
file: research/measurements/2026-12-23-mac-ministral-generic-mv-ab.md
