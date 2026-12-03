date: 2026-11-16
question: Does the 512-expert Flash-Next (ISTA GSQ-RCO Q2_0) replace the Coder as the 64 GB recommendation on agent quality (#146)?
setup: BFCL multi-turn 52 cases (T 0.001, parser fix #147) and 17 SWE-bench Verified tasks (mini-swe-agent, step limit 100, ctx 262144, T 1.0), `TONA_RAM_GB=58`, MTP head of the Coder, 1 pass per case, paired with the Coder's numbers (#147, #145); DM BFCL re-run with the fixed parser
result: BFCL **17/52** against the Coder's 25/52 (gap 8, threshold 5); SWE **6/17** against 12/17 (gap 6, threshold 2); MTP **tokens per pass** 5.15 / 5.28 (BFCL / SWE) against 5.3 / about 4.9 for the Coder: no dedicated head needed; DM BFCL 4/52 (3/52 before the fix): the model, not the parser; Coder stays the recommendation; one pass per case, spread unknown
file: research/measurements/2026-11-15-pc-flash-next-512-agent.md
