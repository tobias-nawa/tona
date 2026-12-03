date: 2026-11-15
question: Does `hipMemUnmap` stall a running kernel, what does it cost idle, and does remapping at the same address corrupt data (#148, micro, no pressure)?
setup: `bench/micro/vmm_stall.hip`, 1 GiB of own VRAM, 32 MiB chunks, spinning kernel stand-in, one run
result: unmap idle 0.007 ms per chunk, **blocks the host until the device is idle** (50 ms with a 60 ms kernel), kernel gap 0.03 ms; remap same address with a new handle **wrong in 29 of 400**, fresh address and same handle 0 of 400
file: research/measurements/2026-11-15-expert-tiers.md
