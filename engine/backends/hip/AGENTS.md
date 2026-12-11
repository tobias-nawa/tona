# AGENTS.md: HIP backend

Read the root [AGENTS.md](../../../AGENTS.md) first.

## Platform

`gfx1200` (RDNA4, RX 9060 XT) is the tuned `hip-gfx1200` profile on Linux ROCm; release multi-arch builds target
`TONA_HIP_ARCHS="gfx1101;gfx1200;gfx1201"` (RX 7700/7800 XT, RX 9060 XT, RX 9070/XT; release platform slugs
`linux-x86_64-hip` and `windows-x86_64-hip`; see [docs/hardware/pc-16gb-vram.md](../../../docs/hardware/pc-16gb-vram.md)).
On Linux, the probe reads `/dev/kfd` and checks the KFD topology (`platform/device_probe.h`). On Windows, AMD HIP builds
against ROCm 7.2.1 (`scripts/ci-windows-toolchain.ps1 -Hip`) and runs on the Adrenalin HIP runtime.

## Build and registration

- Unified build lives in `engine/backends/hip/CMakeLists.txt` (with host unit tests in `unit_tests.cmake`).
  `tona-hip-bench` builds from shared `engine/apps/tona_backend_bench.cpp`.
- Statically registered as `"hip"` (alias `"hip-gfx1200"`) for text and vision in the unified modality registry
  (`engine/core/registry.h` via `register.cpp`).
- HIP backends override `Backend::needs_warm_up()` to `true` so `tona-server` runs a short warm-up pass before serving
  traffic.

## Safety

The megakernel waits on the CPU inside the kernel. Never call a blocking HIP function while it waits; a hung kernel
triggers a GPU reset that takes the desktop with it. Waits pause the kernel after 100 ms (`TONA_MEGA_YIELD_MS`).
Every GPU job goes through `scripts/gpu_queue.py` ([docs/contribute/shared-machine.md](../../../docs/contribute/shared-machine.md)).

## Layout and models

- `runtime/` (host side of the megakernel, including Stepped Dynamic `KvPool` in `runtime/mega_kv_dyn.cpp` and idle VRAM
  housekeeping in `runtime/mega_vram.cpp` + `platform/vram_tick_logic.h` using `engine/core/memory/` primitives such as
  `vram_reserve.h`, `vram_governor.h`, and `vram_monitor.h`), `kernels/` (model-neutral device code), `platform/` (KFD,
  PCIe, GTT, CU mask), `vision/`, `probe/` (test-only kernels), `tools/` (`tona-hip-*`), `tests/`.
- `models/` implements all seven HIP models:
  - `models/qwen35moe/` (Ornith 1.5 35B-A3B + embedded MTP)
  - `models/qwen4exp/` (Coder IQ1_M + external MTP)
  - `models/nemotron_h/` (Nemotron 3.5 Bolt 74B-A9B + LiLiCorr)
  - `models/inkling/` (Inkling 2 Mini IQ3_S + DSpark `dflash` + zero-copy MoE host-RAM expert offload for 8/12 GB GPUs, `#368`)
  - `models/ministral3/` (Ministral 3 14B Instruct, `#357`)
  - `models/kolibri1/` (Bienenelfe 1.1)
  - `models/granite_docling/` (Granite Docling V2 vision OCR)

## Checks

Kernel identity: `scripts/isa-diff.py` against the merge base. Tokens: `TONA_DETERMINISTIC=1`. Golden:
`scripts/gpu-status.sh --post` (`tona-hip-gen`, `tona-server`).

## Do not

- include another backend or another model module (layers gate);
- add a switch over `ArchId` outside the model registration.
