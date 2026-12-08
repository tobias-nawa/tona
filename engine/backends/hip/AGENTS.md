# AGENTS.md: HIP backend

Read the root [AGENTS.md](../../../AGENTS.md) first.

## Platform

`gfx1200` (RDNA4, RX 9060 XT) is the tuned `hip-gfx1200` profile on Linux ROCm; release multi-arch builds target
`TONA_HIP_ARCHS="gfx1101;gfx1200;gfx1201"` (RX 7700/7800 XT, RX 9060 XT, RX 9070/XT; see
[docs/hardware/pc-16gb-vram.md](../../../docs/hardware/pc-16gb-vram.md)). The probe needs `/dev/kfd` and a GPU of the
build's targets in the KFD topology (`platform/device_probe.h`). Windows ships CPU and NVIDIA CUDA only (no Windows AMD
HIP backend in v1.0.0).

## Safety

The megakernel waits on the CPU inside the kernel. Never call a blocking HIP function while it waits; a hung kernel
triggers a GPU reset that takes the desktop with it. Waits pause the kernel after 100 ms (`TONA_MEGA_YIELD_MS`).
Every GPU job goes through `scripts/gpu_queue.py` ([docs/contribute/shared-machine.md](../../../docs/contribute/shared-machine.md)).

## Layout and models

- `runtime/` (host side of the megakernel, including Stepped Dynamic `KvPool` in `runtime/mega_kv_dyn.cpp`, `#353`),
  `kernels/` (model-neutral device code), `platform/` (KFD, PCIe, GTT, CU mask), `vision/`, `probe/` (test-only
  kernels), `tools/` (`tona-hip-*`), `tests/`.
- `models/` implements all seven HIP models:
  - `models/qwen35moe/` (Ornith 1.5 35B-A3B + embedded MTP)
  - `models/qwen4exp/` (Coder IQ1_M + external MTP)
  - `models/nemotron_h/` (Nemotron 3.5 Bolt 74B-A9B + LiLiCorr)
  - `models/inkling/` (Inkling 2 Mini IQ3_S + DSpark `dflash` + zero-copy MoE host-RAM expert offload for 8/12 GB GPUs, `#368`)
  - `models/ministral3/` (Ministral 3 14B Instruct, `#357`)
  - `models/kolibri1/` (Kolibri 1.1)
  - `models/granite_docling/` (Granite Docling V2 vision OCR)

## Checks

Kernel identity: `scripts/isa-diff.py` against the merge base. Tokens: `TONA_DETERMINISTIC=1`. Golden:
`scripts/gpu-status.sh --post` (`tona-hip-gen`, `tona-server`).

## Do not

- include another backend or another model module (layers gate);
- add a switch over `ArchId` outside the model registration.
