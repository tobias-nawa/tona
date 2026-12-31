// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Module of the CUDA backend (engine/backends/cuda/): NVIDIA GPUs with compute capability 8.0 or newer, built for
// sm_80, sm_86, sm_89 and sm_120. Speeds are scaled from the measured RTX 4090 24 GiB suite
// (research/measurements/2026-12-02-v1-rtx4090-suite.md).
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <format>
#include <iterator>

#include "core/context_plan.h"
#include "core/flow.h"
#include "core/model_memory.h"
#include "core/module.h"
#include "core/pcie_rate.h"
#include "core/preflight.h"
#include "core/release/pkgs.h"
#include "core/setup/kv_plan.h"
#include "core/speed.h"
#include "core/sys.h"

namespace tona::install {

namespace {

constexpr double GB = 1e9;
// Lowest compute capability the build targets (TONA_CUDA_ARCHS default "80;86;89;120")
constexpr int kMinSm = 80;
// Hard floor allows 8 GB GPUs (~6.0-6.5 GB free after desktop) running Inkling/Ornith with host expert offload
constexpr double kMinVramGb = 5.5;

// Measured RTX 4090 24 GiB anchors (2026-12-07 RTX 4090 final sweep + 2026-12-02 Coder suite, 4K and 16K medians)
struct CudaAnchor {
    const char* model;
    double decode, prefill, prefill_16k, tokens_per_pass;
    uint32_t context_tokens;
    Traffic traffic;
};
constexpr CudaAnchor CUDA_ANCHORS[] = {
    {"coder-iq1_m", 182.5, 2198.0, 0.0, 3.2, 4096, {3.52, 0.98, 25.2, 0}},
    {"ornith-1.5-35b-a3b", 390.8, 11200.0, 10148.0, 2.2, 4096, {1.17, 0.64, 20.5, 34e3}},
    {"qwen4-35b-a3b", 265.8, 6517.0, 6097.0, 2.3, 4096, {2.10, 0.64, 18.1, 20e3}},
    {"nemotron-bolt-74b-a9b-24gb", 333.3, 5820.0, 5632.0, 3.2, 4096, {4.97, 0.30, 17.05, 13e3}},
    {"inkling-2-mini-iq3_s", 159.8, 6551.0, 6275.0, 1.6, 4096, {1.50, 0.62, 9.93, 24e3}},
    {"bienenelfe-1.1-iq2_xs", 309.9, 4867.0, 4377.0, 1.0, 4096, {1.54, 0.35, 19.8, 20e3}},
    {"bienenelfe-1.1-q4_k_m", 31.8, 77.2, 0.0, 1.0, 4096, {2.00, 0.70, 43.50, 20e3}},
    {"ministral-3-14b", 99.7, 6088.0, 5162.0, 1.0, 4096, {8.24, 0.0, 0.0, 160e3}},
};

Anchor cuda_anchor_of(const CudaAnchor& a) {
    Anchor r;
    // RTX 4090 24 GiB (1008 GB/s, 128 SMs), 49 GiB RAM, NVMe
    r.machine = {1008.0, 128.0, 17.0, 42.0, 72.0, 2.65, 1.0, 1.0};
    r.decode = a.decode, r.prefill = a.prefill, r.context_tokens = a.context_tokens;
    r.label = "RTX 4090 24 GB";
    r.tokens_per_pass = a.tokens_per_pass;
    if (a.prefill > 0) r.prefill_anchors.push_back({a.context_tokens, a.prefill});
    if (a.prefill_16k > 0) r.prefill_anchors.push_back({16384, a.prefill_16k});
    return r;
}

// "sm89" and newer (Ada, Hopper, Blackwell) have FP8 tensor cores; the number is the compute capability without the dot
bool has_fp8_cores(const std::string& arch) {
    constexpr int kFirstFp8 = 89;
    if (arch.size() < 3 || !arch.starts_with("sm")) return false;
    int cc = 0;
    const char* end = arch.data() + arch.size();
    const auto [stop, ec] = std::from_chars(arch.data() + 2, end, cc);  // digits only: "sm90a" reads 90
    (void)stop;
    return ec == std::errc{} && cc >= kFirstFp8;
}

double cuda_gpu_gbs(const Gpu* g) {
    if (!g) return 0;
    if (g->vram_total >= 22 * GB) return 1008.0;  // 24 GB+ flagship (RTX 3090 / 4090 / 5090 class)
    if (g->vram_total >= 15 * GB) return 504.0;   // 16 GB class (RTX 4080 / 5060 Ti / 5070 Ti)
    if (g->vram_total >= 10 * GB) return 360.0;   // 12 GB class (RTX 3060 / 4070 / 4070 Ti)
    return 288.0;                                 // 8 GB class (RTX 4060 / 3070)
}

double cuda_gpu_units(const Gpu* g) {
    if (!g) return 0;
    if (g->vram_total >= 22 * GB) return 128.0;
    if (g->vram_total >= 15 * GB) return 64.0;
    if (g->vram_total >= 10 * GB) return 48.0;
    return 32.0;
}

// "sm120" -> 120, 0 for anything else
int sm_of(const std::string& arch) {
    if (!arch.starts_with("sm")) return 0;
    char* end = nullptr;
    const long v = std::strtol(arch.c_str() + 2, &end, 10);
    return *end == '\0' && v > 0 ? static_cast<int>(v) : 0;
}

class CudaNvidia final : public Module {
public:
    std::string name() const override { return "cuda"; }
    std::string title() const override { return "NVIDIA CUDA (RTX 30 / 40 / 50 series)"; }

    // Windows and Linux both have signed CUDA releases (windows-x86_64-cuda, linux-x86_64-cuda,
    // engine/update/manifest.h). Prefer the supported NVIDIA discrete GPU with the most VRAM.
    const Gpu* pick(const Hardware& h) const override {
        if (h.os != "windows" && h.os != "linux") return nullptr;
        const Gpu* best = nullptr;
        for (const Gpu& g : h.gpus)
            if (g.vendor == "NVIDIA" && !g.integrated && sm_of(g.arch) >= kMinSm &&
                (!best || g.vram_total > best->vram_total))
                best = &g;
        return best;
    }

    Settings recommend(const Hardware& h) const override {
        Settings s;
        s.backend = "cuda";
        s.model = primary_model(default_selection(budget_of(h)));
        // RAM: what the engine's own reserve rule leaves for the system and the desktop
        s.ram_gb = engine_ram_limit_gb(h.ram_total / GB, s.priority);
        // VRAM: what is free now; no limit is written, the engine takes the free memory at its start less its reserve
        if (const Gpu* g = pick(h)) {
            s.vram_gb =
                std::floor(std::max<int64_t>(0, g->vram_total - g->vram_used - g->vram_reserved) / GB * 10) / 10;
            s.vram_total_gb = static_cast<double>(g->vram_total) / GB;
            s.vram_used_gb = static_cast<double>(std::max<int64_t>(0, g->vram_used)) / GB;
            s.vram_reserved_gb = static_cast<double>(g->vram_reserved) / GB;
            s.vram_headless = g->headless;
            s.gpu_gbs = cuda_gpu_gbs(g);
            s.gpu_fp8 = has_fp8_cores(g->arch);
            s.host_link_gbs = pcie_bytes_per_s(g->pcie_gen, g->pcie_width) / 1e9;
        }
        s.drafter = default_drafter(s.model, s);
        s.seqs = fit_agents("cuda", idle_card(s), s.ram_gb >= kTwoAgentRamGb ? 2 : 1);
        s.ctx = auto_context(s);
        s.prompt_cache_gb = h.disk_free > 150 * GB ? 16 : 4;
        return s;
    }

    // Conversations per model: Inkling and Ministral run one (core/memory/kv_rows.h)
    int max_agents_of(const std::string& model) const override { return kv_max_agents("cuda", model); }

    // The cache of every agent sits in graphics memory next to the weights (until the KV split of the CUDA backend):
    // the largest context the card holds while the experts keep the slots the engine needs (core/setup/kv_plan.h)
    int auto_context(const Settings& s) const override { return plan_kv_context("cuda", s); }

    Estimate estimate(const Hardware& h, const Settings& s, const std::string& model) const override {
        Estimate e;
        e.model = model;
        const auto* a = std::find_if(std::begin(CUDA_ANCHORS), std::end(CUDA_ANCHORS),
                                     [&](const CudaAnchor& x) { return model == x.model; });
        if (a == std::end(CUDA_ANCHORS)) {
            e.setup = "this model has no measured speed on the CUDA backend yet";
            return e;
        }
        const Gpu* g = pick(h);
        const auto& mem = model_memory_of(model);
        Machine m;
        m.gpu_gbs = cuda_gpu_gbs(g);
        m.units = cuda_gpu_units(g);
        const double room = s.vram_gb - engine_reserve_gb(s) - mem.vram_base_gb - (s.seqs - 1) * mem.vram_seq_gb;
        m.fast_gb = std::max(0.0, room), m.short_gb = std::max(0.0, -room);
        // the cache is in graphics memory here, so it takes no RAM; the context plan keeps its share of the card small
        m.ram_gb = std::max(0.0, s.ram_gb - mem.ram_overhead_gb());
        m.ram_gbs = h.ram_gbs;
        m.drive_gbs = h.disk_speed.measured ? h.disk_speed.seq_mb_s / 1000.0 : 2.6;
        const bool same_class = g && g->vram_total >= 22 * GB && h.ram_total >= 45 * GB;
        project(cuda_anchor_of(*a), m, a->traffic, same_class, e);
        project_load(cuda_anchor_of(*a), m, a->traffic, {s.seqs, static_cast<double>(s.ctx)}, e);
        return e;
    }

    std::vector<Note> check(const Hardware& h, const Settings& s) const override {
        std::vector<Note> n;
        const Gpu* g = pick(h);
        if (!g) n.push_back({true, "no supported NVIDIA GPU (RTX 30 / 40 / 50 series) found"});
        if (h.wsl && !h.dxg_access) n.push_back({true, std::string("no access to /dev/dxg: ") + kDxgFix});
        if (!h.avx2) n.push_back({true, "this CPU has no AVX2 (x86-64-v3 required): " + h.cpu});
        const auto& mem = model_memory_of(s);
        const double need = std::min(kMinVramGb + std::max(0, s.seqs - 1) * mem.vram_seq_gb, mem.vram_min_gb(s.seqs));
        if (g && s.vram_gb - engine_reserve_gb(s) < need)
            n.push_back({true, vram_limit_note(g, s.vram_gb - engine_reserve_gb(s), need, s.vram_limit)});
        if (s.vram_dropped) n.push_back({false, kVramDecidedNote});
        if (const std::string use = desktop_use_note(s); !use.empty()) n.push_back({false, use});
        if (mem.experts_gb > 0 && s.ram_gb < 20)
            n.push_back({false, "below 20 GB RAM the model is read from the drive while it answers: much slower"});
        else if (mem.experts_gb > 0 && s.ram_gb < mem.pin_all_gb())
            n.push_back({false, std::format("below a RAM limit of ~{:.0f} GB part of the model is read from the drive: "
                                            "slower",
                                            mem.pin_all_gb())});
        for (Note& x : kv_context_notes("cuda", s)) n.push_back(std::move(x));
        if (s.ram_gb * GB > h.ram_total - 2 * GB) n.push_back({true, kRamForSystemNote});
        return n;
    }

    std::vector<Package> packages(const Hardware& h) const override {
        Package smi = Package{.id = "nvidia-smi",
                              .purpose = "the NVIDIA driver (the engine needs its CUDA runtime)",
                              .hint = "install the current NVIDIA driver from nvidia.com/drivers"};
        if (h.wsl) {
            // WSL2 mounts the Windows NVIDIA driver utilities under /usr/lib/wsl/lib, often absent from non-login PATH
            smi.alt = {"/usr/lib/wsl/lib/nvidia-smi"};
            smi.hint = "install the latest NVIDIA driver on Windows and run wsl --update";
            Package dxg = Package{.id = "/dev/dxg",
                                  .purpose = "WSL2 GPU passthrough device",
                                  .hint = "run wsl --update on Windows and install the latest Windows GPU driver"};
            dxg.found = h.dxg_access;
            return {dxg, smi};
        }
        return {smi};
    }

    // A release brings the binaries; nothing is built or fetched before
    std::vector<Step> toolchain(const std::string&) const override { return {}; }
};

}  // namespace

const Module& cuda_nvidia_module() {
    static const CudaNvidia m;
    return m;
}

}  // namespace tona::install
