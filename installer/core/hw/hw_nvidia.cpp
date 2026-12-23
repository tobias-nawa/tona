// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// NVIDIA cards from nvidia-smi: name, memory, compute capability, PCI device id. Linux (cards found in sysfs get
// their memory here) and Windows (no sysfs: every row is a card) share it.
#include "core/hw/hw_nvidia.h"

#if !defined(__APPLE__) && !defined(_WIN32)
#include <unistd.h>
#endif

#include <string>

#include "core/hw.h"
#include "core/parse.h"
#include "core/sys.h"

namespace tona::install {

namespace {

std::string find_nvidia_smi() {
    if (const auto p = which("nvidia-smi")) return *p;
#if !defined(__APPLE__) && !defined(_WIN32)
    // WSL2 mounts the Windows NVIDIA driver utilities under /usr/lib/wsl/lib, which may be absent from non-login PATH.
    constexpr const char* kWslSmi = "/usr/lib/wsl/lib/nvidia-smi";
    if (access(kWslSmi, X_OK) == 0) return kWslSmi;
#endif
    return {};
}

}  // namespace

void apply_nvidia_rows(std::vector<Gpu>& gpus, const std::vector<parse::NvidiaRow>& rows, bool add_missing) {
    for (const parse::NvidiaRow& row : rows) {
        Gpu* g = nullptr;
        for (Gpu& x : gpus)
            if (x.vendor == "NVIDIA" && !x.vram_total) {
                g = &x;
                break;
            }
        if (!g) {
            if (!add_missing) continue;
            gpus.emplace_back();
            g = &gpus.back();
            g->pci_vendor = 0x10de, g->vendor = "NVIDIA";
        }
        g->name = row.name, g->vram_total = row.total_mib << 20, g->vram_used = row.used_mib << 20;
        g->arch = row.arch;
        if (row.pci_device) g->pci_device = row.pci_device;
#ifndef _WIN32
        g->headless = row.headless;  // Windows always has the display driver watchdog on the card
#endif
    }
}

void detect_nvidia(Hardware& h, bool add_missing) {
    const std::string smi = find_nvidia_smi();
    if (smi.empty()) return;
    RunResult r = run_process({smi, parse::kNvidiaQueryFlag, parse::kNvidiaFormatFlag});
    if (r.status != 0)
        r = run_process({smi, parse::kNvidiaQueryOldFlag, parse::kNvidiaFormatFlag});  // driver without compute_cap
    if (r.status != 0) return;
    apply_nvidia_rows(h.gpus, parse::nvidia_rows(r.out), add_missing);
}

}  // namespace tona::install
