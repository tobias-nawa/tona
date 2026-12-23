date: 2026-12-23
question: Mac (M1 Max 32 GB): does a conversation saved at a stop come back after a restart with the same answer, and what happens with 0.2 GB of free RAM?
setup: Apple M1 Max, 32 GiB, macOS 27; build 649d5ef2; Ornith Q4_K_M, Inkling 2 Mini IQ3_S with DSpark, Ministral 3 14B Q4_K_M; about 10K tokens, SIGTERM, restart, next turn; deterministic; reference with the state at the prompt end; quiet check warning before (other programs 7.5%), ok after
result: stop 0.3 / 0.4 / 1.1 s, saved 0.2 / 0.3 / 0.8 GB; after the restart 8,392 / 9,830 / 8,134 tokens reused, from the SSD in 79 / 106 / 252 ms, answers equal; with 0.2 GB free Ornith and Ministral restore from the mapping, Inkling recomputes and says why (copied state 183 MB, room 95 MB; it needs about 0.37 GB free)
file: research/measurements/2026-12-23-mac-ssd-stop-restart.md
