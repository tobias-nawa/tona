// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The one place that reads the memory of the card (tools/gates/hip_mem_info.py allows hipMemGetInfo only here).
#include "backends/hip/platform/vram_sysfs.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>

#include "backends/hip/kernels/forward_util.h"
#include "backends/hip/platform/sysfs_vram.h"
#ifdef _WIN32
#include "base/vram_win32.h"
#endif

namespace tona::gpu {

namespace {

#ifndef _WIN32
int64_t read_counter(const std::filesystem::path& path) {
    std::ifstream in(path);
    long long v = -1;
    return (in >> v) ? v : -1;
}

// The amdgpu counters of the card HIP runs on, matched by its PCI address (never "the card with the most memory":
// a second card or an iGPU would be read instead). False when the card or a counter cannot be found.
bool read_amdgpu_counters(int64_t& total, int64_t& used) {
    int dev = 0;
    char pci[64] = {};
    if (hipGetDevice(&dev) != hipSuccess || hipDeviceGetPCIBusId(pci, sizeof(pci), dev) != hipSuccess) return false;
    const auto card = find_drm_card_by_pci(pci);
    if (!card) return false;
    total = read_counter(*card / "device" / "mem_info_vram_total");
    used = read_counter(*card / "device" / "mem_info_vram_used");
    return total > 0 && used >= 0;
}
#endif

#ifdef _WIN32
// Dedicated memory in use on the card HIP runs on, by all processes: the adapter counter found by the LUID that the HIP
// runtime reports for the device (base/vram_in_use.h explains why not DXGI or hipMemGetInfo). nullopt when unknown.
std::optional<int64_t> windows_vram_in_use() {
    int dev = 0;
    hipDeviceProp_t prop{};
    if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess) return std::nullopt;
    unsigned char luid[8];
    std::memcpy(luid, prop.luid, sizeof luid);
    base::AdapterId id;
    id.name = prop.name;
    char pci[64] = {};
    if (hipDeviceGetPCIBusId(pci, sizeof(pci), dev) == hipSuccess) id.pci_bus = pci;
    // A LUID of zero means the runtime did not fill it; then the adapter is found by its name
    const bool has_luid = std::any_of(std::begin(luid), std::end(luid), [](unsigned char b) { return b != 0; });
    return base::dedicated_vram_in_use(has_luid ? base::with_luid_bytes(id, luid) : id);
}
#endif

}  // namespace

VramSysfs vram_info_sysfs() {
    size_t hip_free = 0, hip_total = 0;
    HIPCHECK(hipMemGetInfo(&hip_free, &hip_total));
    VramSysfs out{static_cast<int64_t>(hip_total), static_cast<int64_t>(hip_total - hip_free),
                  static_cast<int64_t>(hip_free)};
#ifndef _WIN32
    // hipMemGetInfo counts only this process: the desktop and other programs are missing from its free figure.
    // The result never exceeds it, so a wrong counter cannot give more than HIP itself allows.
    int64_t total = 0, used = 0;
    if (read_amdgpu_counters(total, used)) {
        out.free = std::min(out.free, std::max<int64_t>(0, total - used));
        out.total = total;
        out.used = total - out.free;
    } else {
        static bool said = false;
        if (!said) {
            said = true;
            std::fprintf(stderr,
                         "VRAM: the amdgpu counters of the card are not readable; the figures are hipMemGetInfo's, "
                         "which do not count other programs\n");
        }
    }
#endif
#ifdef _WIN32
    // Windows has no amdgpu counters in sysfs and hipMemGetInfo is not known to count other programs; the adapter
    // performance counter does. The free figure never exceeds HIP's own, so a wrong counter cannot give more than HIP
    // allows; unknown (logged by the reader) leaves hipMemGetInfo's figures.
    if (const auto used = windows_vram_in_use()) {
        out.free = std::min(out.free, std::max<int64_t>(0, out.total - *used));
        out.used = out.total - out.free;
    }
#endif
    return out;
}

int64_t vram_free_sysfs() { return vram_info_sysfs().free; }

}  // namespace tona::gpu
