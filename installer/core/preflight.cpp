// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/preflight.h"

#include <format>

#include "core/describe.h"
#include "core/report.h"
#include "core/room.h"
#include "core/space.h"
#include "core/win/vcredist.h"

namespace tona::install {

namespace {

constexpr double kMinRamGb = 16.0;
constexpr int64_t kMinDiskBytes = 25'000'000'000LL;

const Gpu* primary_gpu(const Hardware& h, const Module* module) {
    if (module)
        if (const Gpu* picked = module->pick(h)) return picked;
    const Gpu* best = nullptr;
    for (const Gpu& g : h.gpus)
        if (!g.integrated && (!best || g.vram_total > best->vram_total)) best = &g;
    return best ? best : (h.gpus.empty() ? nullptr : &h.gpus.front());
}

std::string short_gpu_name(const Gpu* g) {
    if (!g) return "no GPU detected";
    const std::string name = g->name.empty() ? g->arch : g->name;
    return name.starts_with(g->vendor) ? name : g->vendor + " " + name;
}

bool has_discrete_amd_gpu(const Hardware& h) {
    for (const Gpu& g : h.gpus)
        if (g.vendor == "AMD" && !g.integrated) return true;
    return false;
}

PreflightItem gpu_item(const Hardware& h, const Module* module, const SupportNotice& sup) {
    const Gpu* g = primary_gpu(h, module);
    if (module && module->name() == "cpu") return {"GPU & driver", "CPU mode (" + sup.label + ")", true};
    if (module) return {"GPU & driver", short_gpu_name(g) + " (" + sup.label + ")", true};
    return {"GPU & driver", short_gpu_name(g) + " (" + sup.label + ")", false};
}

PreflightItem runtime_item(const Hardware& h, const Module* module, bool vc_runtime_ok) {
    if (h.os == "windows") {
        const std::string detail = vc_runtime_ok ? "Visual C++ Redistributable installed"
                                                 : "Visual C++ Redistributable missing (setup installs it)";
        return {"VC++ runtime", detail, vc_runtime_ok};
    }
    if (h.os == "macos") return {"Runtime", "Metal runtime ready", true};
    if (h.wsl) {
        const std::string detail =
            h.dxg_access ? "/dev/dxg ready (WSL2 experimental)" : "/dev/dxg missing (run wsl --update)";
        return {"GPU access", detail, h.dxg_access};
    }
    const bool needs_kfd = module ? module->name().starts_with("hip") : has_discrete_amd_gpu(h);
    if (needs_kfd) {
        const std::string detail = h.kfd_access ? "/dev/kfd readable" : "/dev/kfd not readable (join render group)";
        return {"GPU access", detail, h.kfd_access};
    }
    return {"Runtime", "system runtime ready", true};
}

PreflightItem port_item(int port, PortState state) {
    if (state == PortState::Busy) return {"Local port", std::format("port {} in use", port), false};
    if (state == PortState::Ours) return {"Local port", std::format("port {} (Tona running)", port), true};
    return {"Local port", std::format("port {} free", port), true};
}

SupportNotice hip_support(const Hardware& h, bool pc_mem_ok) {
    if (!pc_mem_ok)
        return {SupportLevel::Untested, "untested", "AMD HIP backend matches, below 8 GB VRAM / 16 GB RAM."};
    if (h.wsl) return {SupportLevel::Experimental, "experimental", "AMD Radeon HIP backend on WSL2."};
    if (h.os == "linux") return {SupportLevel::Supported, "supported", "AMD Radeon HIP backend on Linux."};
    if (h.os == "windows") return {SupportLevel::Supported, "supported", "AMD Radeon HIP backend on Windows."};
    return {SupportLevel::Untested, "untested", "AMD HIP backend matches on an untested OS."};
}

}  // namespace

SupportNotice hardware_support(const Hardware& h, const Module* module, const HwMatch& match) {
    if (!module)
        return {SupportLevel::NotSupported, "not supported", "No tested GPU backend matches this machine yet."};
    const std::string& name = module->name();
    const bool pc_mem_ok = match.budget.vram_gb >= 7.5 && match.budget.ram_gb >= 15.0;
    const bool mac_mem_ok = match.budget.ram_gb >= 15.0;
    if (name == "hip-gfx1200") return hip_support(h, pc_mem_ok);
    if (name == "metal") {
        if (mac_mem_ok) return {SupportLevel::Supported, "supported", "Apple Silicon Metal backend."};
        return {SupportLevel::Untested, "untested", "Apple Silicon backend matches, below 16 GB unified memory."};
    }
    if (name == "cuda") {
        if (h.wsl && pc_mem_ok) return {SupportLevel::Experimental, "experimental", "NVIDIA CUDA backend on WSL2."};
        if (pc_mem_ok) return {SupportLevel::Supported, "supported", "NVIDIA CUDA backend (RTX 30/40/50 series)."};
        return {SupportLevel::Untested, "untested", "NVIDIA CUDA backend matches, below 8 GB VRAM / 16 GB RAM."};
    }
    if (name == "cpu")
        return {SupportLevel::Experimental, "experimental", "CPU-only backend is experimental and slower than GPU."};
    return {SupportLevel::Untested, "untested", "This hardware backend is untested."};
}

std::vector<PreflightItem> preflight_checks(const PreflightInput& in) {
    if (!in.hw) return {};
    const Hardware& h = *in.hw;
    const SupportNotice sup = hardware_support(h, in.module, in.match);
    const double ram_gb = nominal_ram_gb(h);
    const bool ram_ok = ram_gb >= kMinRamGb;
    const bool disk_ok = h.disk_free >= kMinDiskBytes;
    return {
        gpu_item(h, in.module, sup),
        {"Memory", ram_ok ? std::format("{:.0f} GB RAM", ram_gb) : std::format("{:.0f} GB RAM (16 GB+ needed)", ram_gb),
         ram_ok},
        {"Free disk", size_text(static_cast<double>(h.disk_free)) + (disk_ok ? " free" : " free (25 GB+ needed)"),
         disk_ok},
        runtime_item(h, in.module, in.vc_runtime_ok),
        port_item(in.port, in.port_state),
    };
}

std::vector<PreflightItem> preflight_checks(const Hardware& h, const Module* module, const HwMatch& match, int port) {
    PreflightInput in;
    in.hw = &h;
    in.module = module;
    in.match = match;
    in.port = port;
    in.port_state = probe_port(port);
    in.vc_runtime_ok = vc_runtime_present();
    return preflight_checks(in);
}

bool preflight_all_ok(const std::vector<PreflightItem>& items) {
    for (const PreflightItem& item : items)
        if (!item.ok) return false;
    return !items.empty();
}

}  // namespace tona::install
