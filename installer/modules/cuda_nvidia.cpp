// Module of the CUDA backend (engine/backends/cuda/): NVIDIA GPUs with compute capability 8.0 or newer, built for
// sm_80, sm_89 and sm_120. Tier 3 (experimental): the backend runs the models, but no speed is measured on a machine
// of the offer data's anchor, so the module gives no estimate (docs/backends/cuda.md).
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <format>

#include "core/context_plan.h"
#include "core/module.h"
#include "core/pkgs.h"
#include "core/speed.h"
#include "core/sys.h"

namespace tona::install {

namespace {

constexpr double GB = 1e9;
// The same models, the same int8 KV cache and the same expert pinning as the reference backend (the engine plans RAM
// in backend/budget.h for every backend); unverified on CUDA beyond the bit-exact cross-check
// (engine/backends/cuda/AGENTS.md): KV bytes per position and context (0.23 GB at 16K), the RAM at which all experts of
// the Coder stay pinned
constexpr double KV_BYTES_PER_POS = 0.23e9 / 16384;
constexpr double PIN_ALL_GB = 31.6;
// VRAM before the expert slots: dense weights, KV, buffers and prefill workspace of the Coder (research of the backend:
// 16 GB card, 113 slots without MTP); 10 slots are the least (experts per token)
constexpr double VRAM_BASE_GB = 6.3, VRAM_SLOT_GB = 0.0982, VRAM_SEQ_GB = 0.422;
// Lowest compute capability the build targets (TONA_CUDA_ARCHS default "80;89;120")
constexpr int kMinSm = 80;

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
    std::string title() const override {
        return "NVIDIA CUDA (compute capability 8.0 and newer), experimental backend";
    }

    // Only on Windows: that is the platform with a CUDA release (windows-x86_64-cuda, engine/update/manifest.h). The
    // Linux release brings the HIP backend only, so an NVIDIA GPU there gets no offer it could not run.
    const Gpu* pick(const Hardware& h) const override {
        if (h.os != "windows") return nullptr;
        for (const Gpu& g : h.gpus)
            if (g.vendor == "NVIDIA" && !g.integrated && sm_of(g.arch) >= kMinSm) return &g;
        return nullptr;
    }

    Settings recommend(const Hardware& h) const override {
        Settings s;
        // RAM: everything except 6 GB for system and desktop (as on the reference backend)
        s.ram_gb = std::max(8.0, std::floor(h.ram_total / GB - 6));
        // VRAM: what is free now (the desktop already holds its share) minus a 0.64 GB reserve
        if (const Gpu* g = pick(h)) s.vram_gb = std::floor((g->vram_total - g->vram_used) / GB * 10 - 6.4) / 10;
        s.seqs = s.ram_gb >= 24 ? 2 : 1;
        s.ctx = auto_context(s);
        s.prompt_cache_gb = h.disk_free > 150 * GB ? 16 : 4;
        // Windows has no shell profile to edit and no ~/.local/bin: the folder of the command is current/bin (the
        // user adds it to PATH, docs/use/windows.md)
        s.shell = false;
        return s;
    }

    int auto_context(const Settings& s) const override {
        return plan_context({s.ram_gb, PIN_ALL_GB, KV_BYTES_PER_POS, s.seqs});
    }

    Estimate estimate(const Hardware&, const Settings&, const std::string& model) const override {
        Estimate e;
        e.model = model;
        e.setup = "no speed is measured on the CUDA backend yet";
        return e;
    }

    std::vector<Note> check(const Hardware& h, const Settings& s) const override {
        std::vector<Note> n;
        const Gpu* g = pick(h);
        if (!g) n.push_back({true, "no NVIDIA GPU with compute capability 8.0 or newer found"});
        if (!h.avx2) n.push_back({true, "this CPU has no AVX2 (x86-64-v3 required): " + h.cpu});
        const double need = VRAM_BASE_GB + 10 * VRAM_SLOT_GB + (s.seqs - 1) * VRAM_SEQ_GB;
        if (g && s.vram_gb < need)
            n.push_back(
                {true, std::format("VRAM limit {:.1f} GB too small, at least {:.1f} GB needed", s.vram_gb, need)});
        if (s.ram_gb < 20)
            n.push_back({false, "below 20 GB RAM most experts come from the drive: much slower"});
        else if (s.ram_gb < PIN_ALL_GB)
            n.push_back({false, "below a RAM limit of ~32 GB the experts do not fit pinned in RAM: slower"});
        if (s.ram_gb * GB > h.ram_total - 2 * GB)
            n.push_back({true, "RAM limit above installed RAM minus 2 GB: the system gets no room"});
        return n;
    }

    std::vector<Package> packages(const Hardware&) const override {
        Package smi = Package{.id = "nvidia-smi",
                              .purpose = "the NVIDIA driver (the engine needs its CUDA runtime)",
                              .hint = "install the current NVIDIA driver from nvidia.com/drivers"};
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
