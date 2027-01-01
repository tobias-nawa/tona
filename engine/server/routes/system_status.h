// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// GPU and RAM numbers for /status and scheduler co-residency planning.
#pragma once

#include <cstdint>
#include <filesystem>

#include "models/chat/chat.h"

namespace tona::server {

struct GpuStatus {
    double vram_used = -1.0;
    double vram_total = -1.0;
    double busy = -1.0;
    double power_w = -1e-6;
    double power_cap_w = -1e-6;
    double sclk_mhz = -1e-6;
    double temp_c = -1e-3;
    double temp_junction_c = -1e-3;
    bool unified = false;
};

#if defined(__linux__)
// Reads AMD DRM sysfs GPU metrics under drm_root (e.g. /sys/class/drm); returns true when VRAM > 0 is found.
bool read_amd_sysfs_from(const std::filesystem::path& drm_root, GpuStatus& out);
#endif

// Picks the primary GPU between two probes (larger reported VRAM wins; falls back to whichever succeeded).
GpuStatus pick_primary_gpu(const GpuStatus& a, bool has_a, const GpuStatus& b, bool has_b);

// Formats GPU and RAM telemetry into the /status and /tona/v1/capabilities JSON payload.
json format_system_status(const GpuStatus& gpu, uint64_t ram_total, uint64_t ram_avail);

// Queries the primary GPU (AMD sysfs or NVIDIA NVML on Linux, DXGI + PDH on Windows, unified on macOS) and host RAM.
json system_status();

}  // namespace tona::server
