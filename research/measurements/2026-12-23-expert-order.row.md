date: 2026-12-23
question: Do the most picked Inkling experts, kept in VRAM from a shipped profile, lower the cost of experts that stay in host RAM compared with the first n by index (#1636)?
setup: RX 9060 XT (`gfx1200`, 15.9 GiB), Ryzen 9 9950X, Fedora 44; Inkling 2 Mini IQ3_S with the DSpark drafter, packed 4-bit rows, 8 prompts of about 1,300 tokens, 300 tokens each; other programs held 1.66 GiB of VRAM
result: decode with 71 of 128 outer experts resident at request 262,144: 5.3% less time per pass (36.1 ms to 34.2 ms, mean of 8 prompts), decode tok/s +6.6%; automatic context 230,210 against 158,988 positions at -0.4% time per pass; share of picks on the 34 missing experts 0.111 on held-out text against 0.267 by index; reply sha equal with experts missing and with all resident
file: research/measurements/2026-12-23-expert-order.md
