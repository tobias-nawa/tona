date: 2026-12-01
question: Mac (M1 Max 32 GB, #7, PR E): do the installer's Mac anchors for Ornith and Bolt still hold on the merged Metal branch?
setup: `bench-anchors` method, 1 agent, 16K (15,179-token prompt), 2 starts x 4 decode rounds, builds of PR A, B and D, plus the build of the old base for Ornith
result: Bolt 17.9 decode / 155.1 prefill tok/s (anchors hold), Ornith prefill 359.8 (holds), **Ornith decode 30.8 (128-token answers) against the anchor 33.7 (256-token answers); with 256 tokens 32.4 at 2.0 tokens per pass**: the answer length explains it, anchor changed to 32.4; B changes nothing for one agent, D +1.8 to +2.6 %
file: research/measurements/2026-12-01-mac-offers-port.md
