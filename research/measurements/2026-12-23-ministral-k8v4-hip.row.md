date: 2026-12-23
question: Does packed K8V4 keep needles and decode speed for Ministral 3 on HIP, so that it can be the default there (#1636)?
setup: RX 9060 XT (`gfx1200`, 15.9 GiB), Ryzen 9 9950X, Fedora 44; Ministral 3 14B Instruct, int8 rows against K8V4, 60,000-token needle texts (3 texts, 120 questions per arm), 2,000 / 16,000 / 32,000-token speed prompts with 300 decoded, 3 rounds; other programs held 1.66 GiB of VRAM
result: needles 120 of 120 in both arms; decode +5.7% at 2,000 tokens, +0.5% at 16,000, -0.1% at 32,000; prefill +5.1%, -0.8%, +1.2%; planned context 83,676 against 65,081 positions
file: research/measurements/2026-12-23-ministral-k8v4-hip.md
