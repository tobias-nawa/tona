date: 2026-12-23
question: Does a conversation that was alive at a graceful stop come back after the restart without a prefill, and does a matching SSD file restore below the transient floor (#1644)?
setup: RX 9060 XT (`gfx1200`, 15.9 GiB), Ryzen 9 9950X, 60.5 GiB RAM, Fedora 44; two turns, `SIGTERM`, restart, third turn; control without a stop; low RAM forced to 0.2 and 1.2 GB; Inkling 2 Mini int4 with DSpark, Ministral 3 14B, Ornith 1.5; one run per model, `cc832293`
result: first token of turn 3 after the restart with 8.4K to 11K tokens reused: Inkling 0.66 s (no stop 0.36 s, cold 4.1 s), Ministral 0.57 s (0.46 s, 6.1 s), Ornith 0.41 s (0.16 s, 2.7 s); save 0.1 to 0.5 s, stop 0.4 to 0.7 s; at 0.2 GB free Ministral reuses 10,893 tokens in 0.66 s against 5.99 s cold (0 reused before the fix); Inkling needs 1.2 GB free (copy 492 MB, 0.58 s)
file: research/measurements/2026-12-23-hip-stop-save.md
