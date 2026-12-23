date: 2026-12-23
question: Mac (M1 Max 32 GB): does a conversation that the RAM stash refuses still reach the SSD when a new one takes its slot, and does the stash copy at a 2 GB reserve disturb the machine?
setup: Apple M1 Max, 32 GiB, macOS 27; Inkling 2 Mini IQ3_S with DSpark, --ctx 262144, deterministic, TONA_PROMPT_CACHE; 16K and 80K prompts, one start per build; reserve 2 GB (test switch) and the default 6.9 GB; builds 3e3401ca, c5da67ed, c5da67ed+6e3cc745, 649d5ef2; quiet check warning (other programs 6% to 14%)
result: at reserve 2 GB every build stashes (16K 64 to 99 ms, 80K 228 to 248 ms), swapouts +0, pressure normal, next turn decode unchanged; at the default reserve the refused conversation was lost before the fix (next turn 15,204 tokens computed in 125.9 s, 80K 1,793.7 s) and comes back from the SSD with it (15,191 reused, 193 ms; write 350 ms)
file: research/measurements/2026-12-23-mac-displaced-chat-ssd.md
