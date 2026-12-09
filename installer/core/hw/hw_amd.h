// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Supported AMD discrete GPUs (RDNA3 gfx1101, RDNA4 gfx1200/gfx1201): PCI device IDs mapped to GFX target,
// memory bandwidth (GB/s), and compute units. Shared by Windows DXGI detection (hw_win32.cpp), Linux card names
// (hw.cpp), and the HIP installer module (modules/hip_gfx1200.cpp).
// PCI device IDs: Linux kernel drivers/gpu/drm/amd/amdgpu/amdgpu_drv.c.
// Bandwidth and CUs: RX 9060 XT measured (research/measurements/2026-10-22-micro); other cards from AMD product specs.
#pragma once

#include <cstdint>
#include <string>

namespace tona::install {

struct AmdGpuSpec {
    uint32_t pci_device;
    const char* arch;
    const char* name;
    double gbs;
    double units;
};

constexpr AmdGpuSpec kAmdGpuSpecs[] = {
    {0x7590, "gfx1200", "Radeon RX 9060 XT", 315, 32},         // measured 315 GB/s, 32 CUs
    {0x7550, "gfx1201", "Radeon RX 9070 / 9070 XT", 640, 64},  // 640 GB/s GDDR6, 64 CUs
    {0x7551, "gfx1201", "Radeon AI PRO R9700", 640, 64},       // 640 GB/s GDDR6, 64 CUs
    {0x747e, "gfx1101", "Radeon RX 7800 XT", 624, 60},         // 624 GB/s GDDR6, 60 CUs (also RX 7700 XT SKU)
    {0x7470, "gfx1101", "Radeon PRO W7700", 432, 54},          // 432 GB/s GDDR6, 54 CUs (Navi 32 workstation)
    {0x7460, "gfx1101", "Radeon PRO V710", 448, 54},           // PF: 28 GB GDDR6, 224-bit, 448 GB/s, 54 CUs
    {0x7461, "gfx1101", "Radeon PRO V710", 448, 54},           // MxGPU VF: 28 GB GDDR6, 224-bit, 448 GB/s, 54 CUs
};

inline const AmdGpuSpec* find_amd_gpu_spec(uint32_t pci_device) {
    for (const AmdGpuSpec& s : kAmdGpuSpecs)
        if (s.pci_device == pci_device) return &s;
    return nullptr;
}

inline std::string amd_arch_for_device(uint32_t pci_device) {
    const AmdGpuSpec* s = find_amd_gpu_spec(pci_device);
    return s ? s->arch : std::string{};
}

}  // namespace tona::install
