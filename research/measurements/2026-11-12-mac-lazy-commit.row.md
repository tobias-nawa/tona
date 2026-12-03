date: 2026-11-12
question: Mac (M1 Max, #108): what does replaying only the DeltaNet recurrence after a partial commit bring, instead of a second whole pass?
setup: `scripts/ab.py --workload set` (bench-set, ctx 32768), A `e6a556c` without / B with the change, 2 rounds AB BA (decided), DM + MTP-164; AC power, load 3.1 before (measured anyway), run's own GPU tail after
result: decode code **27.8 -> 30.8 tok/s (+10.6 % [+8.8, +12.4])**, text **20.0 -> 23.7 (+18.8 %)**; first ab.py run on macOS
file: research/measurements/2026-11-12-mac-lazy-commit.md
