// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// NVIDIA cards from nvidia-smi: name, memory, compute capability, PCI device id. Linux (cards found in sysfs get
// their memory here) and Windows (no sysfs: every row is a card) share it.
#include "core/hw/hw_nvidia.h"

#if !defined(__APPLE__) && !defined(_WIN32)
#include <unistd.h>
#endif

#include <algorithm>
#include <cstdio>
#include <sstream>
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
        g->vram_used_unknown = false;  // the sysfs card of NVIDIA has no used-memory file; the row measured it
        g->arch = row.arch;
        if (row.pci_device) g->pci_device = row.pci_device;
#ifndef _WIN32
        g->headless = row.headless;  // Windows always has the display driver watchdog on the card
#endif
    }
}

// Output of "--query-gpu=pcie.link.gen.max,pcie.link.width.max": one "4, 16" line per card, nothing else counts
void apply_link_rows(std::vector<Gpu>& gpus, const std::string& csv) {
    std::istringstream in(csv);
    size_t next = 0;
    for (std::string line; std::getline(in, line);) {
        int gen = 0, width = 0;
        char tail = 0;
        if (std::sscanf(line.c_str(), "%d, %d %c", &gen, &width, &tail) != 2 || gen < 1 || gen > 9 || width < 1 ||
            width > 32)
            return;
        while (next < gpus.size() && gpus[next].vendor != "NVIDIA") next++;
        if (next == gpus.size()) return;
        gpus[next].pcie_gen = gen, gpus[next].pcie_width = width;
        next++;
    }
}

void apply_reserved_rows(std::vector<Gpu>& gpus, const std::string& reserved_csv, const std::string& free_csv) {
    const auto numbers = [](const std::string& csv) {
        std::vector<int64_t> v;
        std::istringstream in(csv);
        for (std::string line; std::getline(in, line);) {
            char tail = 0;
            long long n = 0;
            if (std::sscanf(line.c_str(), "%lld %c", &n, &tail) != 1 || n < 0) return std::vector<int64_t>{};
            v.push_back(n);
        }
        return v;
    };
    const std::vector<int64_t> reserved = numbers(reserved_csv), free_mib = numbers(free_csv);
    size_t next = 0;
    for (Gpu& g : gpus) {
        if (g.vendor != "NVIDIA") continue;
        const size_t i = next++;
        if (i < reserved.size())
            g.vram_reserved = reserved[i] << 20;
        else if (reserved.empty() && i < free_mib.size() && g.vram_total > 0)
            g.vram_reserved = std::max<int64_t>(0, g.vram_total - g.vram_used - (free_mib[i] << 20));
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
    // the slot's link, for the rate at which the card reads host memory (core/pcie_rate.h); an older driver may not
    // know the fields: then the rate stays unknown
    r = run_process({smi, "--query-gpu=pcie.link.gen.max,pcie.link.width.max", parse::kNvidiaFormatFlag});
    if (r.status == 0) apply_link_rows(h.gpus, r.out);
    // what the driver keeps of the card before any program runs: the idle card is the total less this
    const RunResult res = run_process({smi, "--query-gpu=memory.reserved", parse::kNvidiaFormatFlag});
    const RunResult fre = run_process({smi, "--query-gpu=memory.free", parse::kNvidiaFormatFlag});
    apply_reserved_rows(h.gpus, res.status == 0 ? res.out : "", fre.status == 0 ? fre.out : "");
}

}  // namespace tona::install
