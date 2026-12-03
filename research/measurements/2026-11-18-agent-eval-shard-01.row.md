date: 2026-11-18
question: Does the old Coder shard (09-29) solve more real agentic tasks than the pinned one (10-19), paired (#165, a guard, not a ranking)?
setup: `bench/agent/run.py compare`, same build, one run per arm, sampling as the model card, SWE-bench Verified 17 (mini-swe-agent, official grading), Exercism polyglot 72 (4 attempts), tool-call JSON 32; quality run, no timing claim
result: old against new: SWE 8/17 against 12/17 (+23.5 points, p 0.29, weak: 6 both, 2 only old, 6 only new); polyglot 33/72 against 32/72 (-1.4, p 1.0); json 32/32 both; all suites 73/121 against 76/121 (+2.5, p 0.68). Per language (old / new): JavaScript 18/27 / 18/27, Python 12/18 / 13/18, Go 3/17 / 1/17, Rust 0/10 / 0/10: no difference seen in any. SWE loop/timeout stops: old 1/17, new 0/17. Resolves 15 points (polyglot), 43 (SWE); no night 2
file: research/measurements/2026-11-18-agent-eval-shard.md
