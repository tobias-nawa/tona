# AGENTS.md: HIP backend

Read the root [AGENTS.md](../../../AGENTS.md) first.

## Platform

gfx1200 (RDNA4) is the tuned profile; `TONA_HIP_ARCHS` lists the build targets (gfx1201 builds, see
[docs/hardware/pc-16gb-vram.md](../../../docs/hardware/pc-16gb-vram.md)). The probe needs `/dev/kfd` and a GPU of the
build's targets in the KFD topology (`platform/device_probe.h`).

## Safety

The megakernel waits on the CPU inside the kernel. Never call a blocking HIP function while it waits; a hung kernel
triggers a GPU reset that takes the desktop with it. Waits pause the kernel after 100 ms (`TONA_MEGA_YIELD_MS`).
Every GPU job goes through `scripts/gpu_queue.py` ([docs/contribute/shared-machine.md](../../../docs/contribute/shared-machine.md)).

## Layout

`runtime/` (host side of the megakernel), `kernels/` (model-neutral device code), `platform/` (KFD, PCIe, GTT, CU
mask), `models/<arch>/` (program, buffers, layers, model kernels), `probe/` (test-only kernels), `tools/`
(`tona-hip-*`), `tests/`.

## Checks

Kernel identity: `scripts/isa-diff.py` against the merge base. Tokens: `TONA_DETERMINISTIC=1`. Golden:
`scripts/gpu-status.sh --post` (`tona-hip-gen`, `tona-server`).

## Do not

- include another backend or another model module (layers gate);
- add a switch over `ArchId` outside the model registration.
