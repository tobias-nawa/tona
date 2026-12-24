date: 2026-12-23
question: Does the exact rule of the automatic context of Inkling 2 Mini on a 16 GB Radeon predict the measured decode time against a start with nearly all experts resident (limit 2.9%)?
setup: RX 9060 XT (`gfx1200`, 15.9 GiB, 1.1 GiB held by others), Ryzen 9 9950X, 60.5 GiB RAM, Fedora 44; four starts (two reference at 180,000 requested, two auto at 262,144 requested), 2 to 8 prompts, drafter on, one sequence; the machine was not quiet (quiet_check warning before and after), commit `471b6beb`
result: auto chose 248,374 and 248,227 positions (92 of 128 experts per outer layer in VRAM); ms per pass 33.26 against 32.66 for the reference, +1.84% (standard error 0.44), predicted +2.7%; spread between starts 1.2% and -0.5%
file: research/measurements/2026-12-23-hip-auto-context-proof.md
