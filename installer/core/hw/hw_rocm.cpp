// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// AMD GPU detection via rocminfo for WSL2 where /sys/bus/pci and /sys/class/drm are absent.
#include "core/hw/hw_rocm.h"

#if !defined(__APPLE__) && !defined(_WIN32)
#include <unistd.h>
#endif

#include <string>

#include "core/sys.h"

namespace tona::install {

namespace {

bool has_amd_gpu(const std::vector<Gpu>& gpus, const parse::RocmRow& row) {
    for (const Gpu& g : gpus) {
        if (g.vendor != "AMD") continue;
        if (!row.arch.empty() && g.arch == row.arch) return true;
        if (row.pci_device != 0 && g.pci_device == row.pci_device) return true;
    }
    return false;
}

std::string find_rocminfo() {
    if (const auto p = which("rocminfo")) return *p;
#if !defined(__APPLE__) && !defined(_WIN32)
    constexpr const char* kOptRocm = "/opt/rocm/bin/rocminfo";
    if (access(kOptRocm, X_OK) == 0) return kOptRocm;
#endif
    return {};
}

}  // namespace

void apply_rocm_rows(std::vector<Gpu>& gpus, const std::vector<parse::RocmRow>& rows) {
    for (const parse::RocmRow& row : rows) {
        if (row.arch.empty() || has_amd_gpu(gpus, row)) continue;
        Gpu g;
        g.pci_vendor = 0x1002;
        g.pci_device = row.pci_device;
        g.vendor = "AMD";
        g.name = row.name;
        g.arch = row.arch;
        g.vram_total = row.vram_bytes;
        // Same discrete/integrated threshold as hw.cpp: below 4 GiB counts as integrated.
        g.integrated = g.vram_total > 0 && g.vram_total < (4LL << 30);
        gpus.push_back(std::move(g));
    }
}

void detect_rocm(Hardware& h) {
    const std::string cmd = find_rocminfo();
    if (cmd.empty()) return;
    const RunResult r = run_process({cmd});
    if (r.status != 0) return;
    apply_rocm_rows(h.gpus, parse::rocm_rows(r.out));
}

}  // namespace tona::install
