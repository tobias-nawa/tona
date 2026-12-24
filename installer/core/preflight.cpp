// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/preflight.h"

#include <algorithm>
#include <format>
#include <optional>

#include "core/describe.h"
#include "core/report.h"
#include "core/room.h"
#include "core/space.h"

namespace tona::install {

namespace {

constexpr double kMinRamGb = 16.0;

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

// The check of the access to the GPU, where the system has one to give: /dev/dxg under WSL2, /dev/kfd for AMD on Linux.
// Windows and macOS bring their own runtime and there is nothing to ask, so no row says "ready" without a test.
std::optional<PreflightItem> access_item(const Hardware& h, const Module* module) {
    if (h.os == "windows" || h.os == "macos") return std::nullopt;
    if (h.wsl) {
        const std::string detail = h.dxg_access ? "/dev/dxg ready (WSL2 experimental)" : "/dev/dxg not readable";
        return PreflightItem{"GPU access", detail, h.dxg_access};
    }
    const bool needs_kfd = module ? module->name().starts_with("hip") : has_discrete_amd_gpu(h);
    if (needs_kfd) {
        const std::string detail = h.kfd_access ? "/dev/kfd readable" : "/dev/kfd not readable";
        return PreflightItem{"GPU access", detail, h.kfd_access};
    }
    return std::nullopt;
}

PreflightItem port_item(int port, PortState state) {
    if (state == PortState::Busy) return {"Local port", std::format("port {} in use", port), false};
    if (state == PortState::Silent)
        return {"Local port", std::format("port {} in use, no answer (a busy Tona server or another program)", port),
                false};
    if (state == PortState::Ours) return {"Local port", std::format("port {} (Tona running)", port), true};
    return {"Local port", std::format("port {} free", port), true};
}

SupportNotice hip_support(const Hardware& h, bool pc_mem_ok) {
    if (!pc_mem_ok)
        return {SupportLevel::Untested, "untested",
                "AMD Radeon graphics card, with less than 8 GB graphics memory or 16 GB RAM."};
    if (h.wsl) return {SupportLevel::Experimental, "experimental", "AMD Radeon graphics card on WSL2."};
    if (h.os == "linux") return {SupportLevel::Supported, "supported", "AMD Radeon graphics card on Linux."};
    if (h.os == "windows") return {SupportLevel::Supported, "supported", "AMD Radeon graphics card on Windows."};
    return {SupportLevel::Untested, "untested", "AMD Radeon graphics card on an untested system."};
}

}  // namespace

SupportNotice hardware_support(const Hardware& h, const Module* module, const HwMatch& match) {
    if (!module)
        return {SupportLevel::NotSupported, "not supported",
                h.gpus.empty() ? "No graphics card found." : "Tona does not support this graphics card yet."};
    const std::string& name = module->name();
    const bool pc_mem_ok = match.budget.vram_gb >= 7.5 && match.budget.ram_gb >= 15.0;
    const bool mac_mem_ok = match.budget.ram_gb >= 15.0;
    if (name == "hip-gfx1200") return hip_support(h, pc_mem_ok);
    if (name == "metal") {
        if (mac_mem_ok) return {SupportLevel::Supported, "supported", "Apple silicon."};
        return {SupportLevel::Untested, "untested", "Apple silicon with less than 16 GB memory."};
    }
    if (name == "cuda") {
        if (h.wsl && pc_mem_ok) return {SupportLevel::Experimental, "experimental", "NVIDIA graphics card on WSL2."};
        if (pc_mem_ok) return {SupportLevel::Supported, "supported", "NVIDIA graphics card (RTX 30, 40 or 50 series)."};
        return {SupportLevel::Untested, "untested",
                "NVIDIA graphics card, with less than 8 GB graphics memory or 16 GB RAM."};
    }
    if (name == "cpu")
        return {SupportLevel::Experimental, "experimental",
                "CPU only, which is experimental and slower than a graphics card."};
    return {SupportLevel::Untested, "untested", "This hardware is untested."};
}

bool enough_disk(const Hardware& h, uint64_t download_bytes) {
    return download_bytes == 0 || static_cast<uint64_t>(std::max<int64_t>(0, h.disk_free)) >= disk_need(download_bytes);
}

std::string gpu_access_fix(const Hardware& h, const Module* module) {
    const std::optional<PreflightItem> item = access_item(h, module);
    if (!item || item->ok) return "";
    return h.wsl ? kDxgFix : kKfdFix;
}

std::string vram_limit_note(const Gpu* g, double limit_gb, double need_gb, bool user_limit) {
    if (g) {
        const double total = static_cast<double>(g->vram_total) / 1e9, used = static_cast<double>(g->vram_used) / 1e9;
        // Busy: other programs hold memory (the desktop alone holds a few hundred MB) and the idle card would do
        if (used > 0.3 && total >= need_gb)
            return std::format(
                "{} by another program ({:.1f} GB of {:.0f} GB used). The model needs {:.1f} GB: close "
                "that program, then run tona setup again.",
                kBusyCardPrefix, used, nominal_vram_gb(static_cast<uint64_t>(g->vram_total)), need_gb);
    }
    if (!user_limit)
        return std::format("Only {:.1f} GB of graphics memory are free for the model, at least {:.1f} GB needed",
                           std::max(0.0, limit_gb), need_gb);  // a small card minus the reserve is below zero
    return std::format("VRAM limit {:.1f} GB too small, at least {:.1f} GB needed", limit_gb, need_gb);
}

bool enough_ram(const Hardware& h) { return nominal_ram_gb(h) >= kMinRamGb; }

std::vector<PreflightItem> preflight_checks(const PreflightInput& in) {
    if (!in.hw) return {};
    const Hardware& h = *in.hw;
    const SupportNotice sup = hardware_support(h, in.module, in.match);
    const double ram_gb = nominal_ram_gb(h);
    const bool ram_ok = enough_ram(h);
    const bool disk_ok = enough_disk(h, in.download_bytes);
    const uint64_t free_bytes = static_cast<uint64_t>(std::max<int64_t>(0, h.disk_free));
    std::vector<PreflightItem> items = {
        gpu_item(h, in.module, sup),
        {"Memory", ram_ok ? std::format("{:.0f} GB RAM", ram_gb) : std::format("{:.0f} GB RAM (16 GB+ needed)", ram_gb),
         ram_ok},
        {"Free disk",
         disk_ok ? size_text(static_cast<double>(free_bytes)) + " free" : disk_need_text(in.download_bytes, free_bytes),
         disk_ok},
    };
    if (const std::optional<PreflightItem> access = access_item(h, in.module)) items.push_back(*access);
    items.push_back(port_item(in.port, in.port_state));
    return items;
}

std::vector<PreflightItem> preflight_checks(const Hardware& h, const Module* module, const HwMatch& match, int port,
                                            uint64_t download_bytes) {
    PreflightInput in;
    in.download_bytes = download_bytes;
    in.hw = &h;
    in.module = module;
    in.match = match;
    in.port = port;
    in.port_state = probe_port(port);
    return preflight_checks(in);
}

bool preflight_all_ok(const std::vector<PreflightItem>& items) {
    for (const PreflightItem& item : items)
        if (!item.ok) return false;
    return !items.empty();
}

}  // namespace tona::install
