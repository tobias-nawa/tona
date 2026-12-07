// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// NVIDIA cards from nvidia-smi: name, memory, compute capability, PCI device id. Linux (cards found in sysfs get
// their memory here) and Windows (no sysfs: every row is a card) share it.
#include "core/hw/hw_nvidia.h"

#include <string>

#include "core/hw.h"
#include "core/parse.h"
#include "core/sys.h"

namespace tona::install {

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
    }
}

void detect_nvidia(Hardware& h, bool add_missing) {
    if (!which("nvidia-smi")) return;
    RunResult r = run(parse::kNvidiaQuery);
    if (r.status != 0) r = run(parse::kNvidiaQueryOld);  // a driver that does not know compute_cap
    if (r.status != 0) return;
    apply_nvidia_rows(h.gpus, parse::nvidia_rows(r.out), add_missing);
}

}  // namespace tona::install
