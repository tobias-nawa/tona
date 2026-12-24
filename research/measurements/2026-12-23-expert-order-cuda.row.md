date: 2026-12-23
question: CUDA: do the most picked Inkling experts kept in VRAM change a token or the decode speed against index order (#1636)?
setup: RTX 5060 Ti (15.9 GiB, 4 GiB held), EPYC 7B13, CUDA 13.0, driver 580.196.07; Inkling 2 Mini IQ3_S, request 262,144, 92 slots (int4 KV) and 84 slots (int8 KV) of 128; bits deterministic, 6,755 and 27,558 token prompts; speed int8 with the drafter, 8 prompts of 300 tokens, order A B B A, HOLD
result: reply shas equal in all three pairs; decode 25.28 to 33.10 tok/s (+31.0%, per prompt +21.4% to +35.4%), ms per pass -24.3%; start-to-start spread under 1%; replies equal in 6 of 8 prompts, the others differ in one start only (drafted decode mode, not the order)
file: research/measurements/2026-12-23-expert-order.md
