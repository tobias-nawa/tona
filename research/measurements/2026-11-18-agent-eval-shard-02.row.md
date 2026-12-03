date: 2026-11-18
question: Does the old Coder shard (09-29) or the pinned one (10-19) solve more C# (.NET) exercises (#165, per-language installer recommendation)?
setup: `bench/agent/run.py compare --suites csharp`, exercism/csharp, 100 exercises (143 valid), 4 attempts, same build and seed, quality run, no timing claim
result: old 58/100 (19 on the first try), new 82/100 (51 on the first try), 56 both / 2 only old / 26 only new; new minus old +24.0 points [+14.8, +33.2], exact McNemar p < 0.001: new better; resolves 15 points
file: research/measurements/2026-11-18-agent-eval-shard.md
