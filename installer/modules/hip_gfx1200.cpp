// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Module of the HIP backend: RX 7700/7800 XT (gfx1101) and RX 9060/9070/R9700 (gfx1200/gfx1201) with HIP.
// Speeds are the rates on the models' cards in the offer data (measured on the reference PC,
// docs/backends/hip-rx9060xt.md), scaled to this machine by the bandwidth model of core/speed.h.
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>

#include "core/context_plan.h"
#include "core/describe.h"
#include "core/flow.h"
#include "core/hw/hw_amd.h"
#include "core/memory/kv_rows.h"
#include "core/model_memory.h"
#include "core/module.h"
#include "core/preflight.h"
#include "core/release/pkgs.h"
#include "core/setup/kv_plan.h"
#include "core/speed.h"
#include "core/sys.h"

namespace fs = std::filesystem;

namespace tona::install {

namespace {

constexpr double GB = 1e9;
// KV bytes read per token and position for the two models whose KV size is not in the code: fitted to their measured
// decode at 2K and 64K context (data/modeldb/offer.json rates, one agent): the extra seconds per position times the
// card's 315 GB/s. Ornith (1/114.3 -> 1/64.7 s over 62,000 positions) gives 34 KB, Bolt (1/40.1 -> 1/36.3) 13 KB.
constexpr double KV_ORNITH = 34e3, KV_BOLT = 13e3;
// The Coder: its decode is flat from 2K to 64K (70.6, 67.8, 74.1 tok/s, same file) and on the Mac from 2K to 16K, so
// the 14 KB of cache per position are not read in full (sparse attention); no read cost until a measurement shows one.
// The cache size still takes RAM (kv_ram_gb).
constexpr double KV_READ_CODER = 0;
// Extra VRAM per additional concurrent conversation (measured with TONA_VRAM_LOG=1)
constexpr double VRAM_SEQ_GB = 0.422;
// Hard floor allows 8 GB GPUs (~6.0-6.5 GB free after desktop) running Inkling/Ornith with host expert offload
constexpr double kMinVramGb = 5.5;

// The setup of every rate on the models' cards (docs/backends/hip-rx9060xt.md), named here once
constexpr const char* MEASURED_SETUP = "RX 9060 XT 16 GB, Ryzen 9 9950X, 64 GB DDR5-6000";

// vram_gb recommend() gives the 16 GB reference PC (its free memory), so its estimate matches the card's rate
constexpr double REFERENCE_VRAM_LIMIT_GB = 15.5;

// Below the RAM limit at which the engine pins all experts (backend/budget.h; model_memory.h pin_all_gb) they come
// through the page cache. Measured on the Coder, decode code and prefill at 31.5 GB against 58 GB: 53.5 / 89.2 and
// 772 / 1741 (research/measurements/2026-10-27-ram-limit.md). The bandwidth model does not see this step.
constexpr double UNPINNED_DECODE = 0.6, UNPINNED_PREFILL = 0.44;
// RAM left for experts on the reference PC when its rate was measured: 58 GB limit, 7.4 GB KV (2 conversations at
// 256K), 6.4 GB of overhead (the measurement date's value, kept as measured)
constexpr double REFERENCE_RAM_FOR_EXPERTS_GB = 44;

constexpr double REFERENCE_VRAM_GB = 15;  // the 16 GB card's size class
constexpr double REFERENCE_RAM_GBS = 72;  // docs/backends/hip-rx9060xt.md: 72 GB/s read, both CCDs
// The reference PC's drive in the unit of the setup's probe (DiskSpeed::seq_mb_s, sequential 1 MiB reads, which this
// backend uses): the 2653 MB/s of DISK_POINTS below. Unverified: that the measurement file of the point ran the setup's
// own probe; the estimate test on the reference hardware (tests/test_flow.cpp) holds the anchor to its own rate.
constexpr double REFERENCE_DRIVE_GBS = 2.65;

// Bytes per token of the models Tona runs here. Coder: docs/backends/hip-rx9060xt.md (3.52 GB dense, 480 experts
// of 2.046 MB per pass, 12,288 experts). The others from their parameter counts (data/modeldb/models/*.json) and file
// size with one bit width for all weights (unverified: the tensor types per layer). Ornith: 36 B weights, 3 B active,
// 8 of 256 experts, so experts 34.1 B and the rest 1.9 B; at 4.82 bit/weight (21.7 GB) that is dense 1.17 GB, experts
// 20.5 GB, 0.64 GB read. Bolt: 74 B, 9 B active, 9 of 512 experts at 2.06 bit/weight: experts 66.2 B = 17.05 GB of its
// 22.0 GB, dense 4.97 GB, 0.30 GB read.
// Measured single-agent accepted tokens/pass (`tpp`) with the default drafter (Issue #4 for Coder MTP; 2026-12-07
// RX 9060 XT final sweep E2E/w1 ratios for Ornith, Qwen4, Bolt, Inkling; 1.0 for models without a drafter).
struct ModelBytes {
    const char* id;
    Traffic traffic;
    double tokens_per_pass;
};
constexpr ModelBytes MODEL_BYTES[] = {
    {"coder-iq1_m", {3.52, 0.98, 25.2, KV_READ_CODER}, 3.2},
    {"ornith-1.5-35b-a3b", {1.17, 0.64, 20.5, KV_ORNITH}, 2.0},
    {"qwen4-35b-a3b", {2.10, 0.64, 18.1, 20e3}, 2.1},
    {"nemotron-bolt-74b-a9b-24gb", {4.97, 0.30, 17.05, KV_BOLT}, 2.8},
    {"inkling-2-mini-iq3_s", {1.50, 0.62, 9.93, 24e3}, 1.8},
    {"bienenelfe-1.1-iq2_xs", {1.54, 0.35, 19.8, 20e3}, 1.0},
    {"bienenelfe-1.1-q4_k_m", {2.00, 0.70, 43.50, 20e3}, 1.0},
    {"ministral-3-14b", {8.24, 0.0, 0.0, 160e3}, 1.0},
};
constexpr const char* CURVE_MODEL = "coder-iq1_m";  // the model the pin step above was measured with

// Drives, emulated with IOReadBandwidthMax (research/measurements/2026-10-27-ram-limit.md): sequential MB/s and the
// server start in s with all experts pinned (58 GB limit) and without (26 GB).
struct DiskPoint {
    double seq_mb_s, load_pinned_s, load_unpinned_s;
};
constexpr DiskPoint DISK_POINTS[] = {
    {87, 821, 444},    // HDD
    {552, 62, 34},     // SATA-SSD
    {2653, 23, 10.5},  // NVMe of the reference PC
};
constexpr double HDD_MAX_MB_S = 300;  // below this a drive is too slow for experts without pins

// Sequential MB/s: measured, else by drive kind (fresh install without a large file)
double disk_mb_s(const Hardware& h) {
    if (h.disk_speed.measured) return h.disk_speed.seq_mb_s;
    return h.disk.kind == "hdd" ? 90 : h.disk.kind == "ssd" ? 550 : 2600;
}

// Logarithmic in MB/s between the points, the first or last point outside them.
double disk_at(double mb_s, double DiskPoint::* f) {
    const auto& P = DISK_POINTS;
    if (mb_s <= P[0].seq_mb_s) return P[0].*f;
    for (size_t i = 1; i < std::size(P); i++)
        if (mb_s <= P[i].seq_mb_s) {
            const double t = std::log(mb_s / P[i - 1].seq_mb_s) / std::log(P[i].seq_mb_s / P[i - 1].seq_mb_s);
            return P[i - 1].*f + t * (P[i].*f - P[i - 1].*f);
        }
    return P[std::size(P) - 1].*f;
}

// RAM at which this model's experts are all pinned: its experts plus the engine's terms (model_memory.h)
double pin_all_gb(const std::string& model) { return model_memory_of(model).pin_all_gb(); }

// RAM the KV cache of all agents takes: the row of the model (core/memory/kv_rows.h); none for a model whose cache sits
// in graphics memory (Inkling, Ministral)
double kv_ram_gb(const Settings& s, const std::string& model) {
    const auto& row = kvrows::row_for(kvrows::model_of(model), kvrows::Backend::Hip);
    if (row.placement == kvrows::Placement::Vram) return 0;
    return s.ctx * kv_bytes_per_pos("hip", model, s.drafter) * s.seqs / GB;
}

const AmdGpuSpec* gpu_spec(const Gpu* g) {
    if (!g) return nullptr;
    if (const AmdGpuSpec* s = find_amd_gpu_spec(g->pci_device)) return s;
    if (g->pci_device == 0) {
        if (g->arch == "gfx1200") return &kAmdGpuSpecs[0];
        if (g->arch == "gfx1201") return &kAmdGpuSpecs[1];
        if (g->arch == "gfx1101") return &kAmdGpuSpecs[3];
    }
    return nullptr;
}

// What the speed model reads from this machine under these settings (speed.h)
Machine machine_of(const Hardware& h, const Settings& s, const Gpu* g, const std::string& model) {
    Machine m;
    if (const AmdGpuSpec* spec = gpu_spec(g)) m.gpu_gbs = spec->gbs, m.units = spec->units;
    const auto& mem = model_memory_of(model);
    const double room = s.vram_gb - engine_reserve_gb(s) - mem.vram_base_gb - (s.seqs - 1) * VRAM_SEQ_GB;
    m.fast_gb = std::max(0.0, room), m.short_gb = std::max(0.0, -room);
    m.ram_gb = std::max(0.0, s.ram_gb - kv_ram_gb(s, model) - mem.ram_overhead_gb());
    m.ram_gbs = h.ram_gbs;
    m.drive_gbs = disk_mb_s(h) / 1000;
    return m;
}

Anchor reference_anchor(const offer::ModelCard& card, const offer::Rate& r, const ModelBytes& bytes) {
    Anchor a;
    const double ref_fast = std::max(0.0, REFERENCE_VRAM_LIMIT_GB - engine_reserve_gb(Settings{}) -
                                              model_memory_of(bytes.id).vram_base_gb - VRAM_SEQ_GB);
    a.machine = {315, 32, ref_fast, REFERENCE_RAM_FOR_EXPERTS_GB, REFERENCE_RAM_GBS, REFERENCE_DRIVE_GBS, 1, 1};
    a.decode = r.decode_tps.value_or(0), a.prefill = r.prefill_tps.value_or(0), a.context_tokens = r.context_tokens;
    a.label = MEASURED_SETUP;
    a.tokens_per_pass = bytes.tokens_per_pass;
    // Collect full-tile (>= 4K, 1-agent) RX 9060 XT prefill rates and any measured multi-agent decode rates from
    // offer.json (skipping CUDA RTX rows and tiny 512p tiles).
    for (const offer::Rate& pt : card.rates) {
        if (pt.note.contains("RTX")) continue;
        if (pt.agents == 1 && pt.context_tokens >= 4096 && pt.prefill_tps && *pt.prefill_tps > 0)
            a.prefill_anchors.push_back({pt.context_tokens, *pt.prefill_tps});
        if (pt.agents > 1 && pt.decode_tps && *pt.decode_tps > 0)
            a.agent_anchors.push_back({pt.agents, pt.context_tokens, *pt.decode_tps, 0.0});
    }
    return a;
}

// Same GPU and memory size, as much RAM as the reference and within 20% of its bandwidth (an unknown bandwidth
// widens the range instead)
bool reference_class(const Hardware& h, const Gpu& g) {
    const bool ram_bw = h.ram_gbs <= 0 || (h.ram_gbs > 0.8 * REFERENCE_RAM_GBS && h.ram_gbs < 1.25 * REFERENCE_RAM_GBS);
    return g.pci_device == kAmdGpuSpecs[0].pci_device && g.vram_total / GB > REFERENCE_VRAM_GB &&
           h.ram_total > 60 * GB && ram_bw;
}

bool supported_hip_arch(const std::string& arch) { return arch == "gfx1200" || arch == "gfx1201" || arch == "gfx1101"; }

void check_cpu(const Hardware& h, std::vector<Note>& n) {
    if (!h.avx2)
        n.push_back({true, "this CPU has no AVX2 (x86-64-v3 required): " + h.cpu});
    else if (!h.avx512 || !h.avx512_vnni)
        n.push_back({false, "no AVX-512 VNNI on this CPU (" + h.cpu + "): CPU experts use the slower AVX2 path"});
}

void check_gpu_access(const Hardware& h, std::vector<Note>& n) {
    if (h.os != "linux") return;
    if (h.wsl) {
        if (!h.dxg_access) n.push_back({true, std::string("no access to /dev/dxg: ") + kDxgFix});
        return;
    }
    if (!h.kfd_access) n.push_back({true, std::string("no access to /dev/kfd: ") + kKfdFix});
}

void check_experts(const Hardware& h, const Settings& s, const ModelMemoryProfile& mem, std::vector<Note>& n) {
    if (mem.experts_gb <= 0) return;
    const double pin_gb = mem.pin_all_gb();
    if (s.ram_gb < 20)
        n.push_back({false,
                     "below 20 GB RAM the model is read from the drive while it answers: much slower (measured "
                     "from 20 GB)"});
    else if (s.ram_gb < pin_gb)
        n.push_back({false, std::format("below a RAM limit of ~{:.0f} GB part of the model is read from the drive: "
                                        "about 40 % slower than from {:.0f} GB",
                                        pin_gb, pin_gb)});
    if (kv_ram_gb(s, s.model) > 0.25 * s.ram_gb)
        n.push_back(
            {false, std::format("KV cache {:.1f} GB for {} agents with {}K context takes much RAM from the experts",
                                kv_ram_gb(s, s.model), s.seqs, s.ctx / 1024)});
    const double mb_s = disk_mb_s(h);
    if (mb_s >= HDD_MAX_MB_S) return;
    if (s.ram_gb < pin_gb)
        n.push_back({true, std::format("drive too slow ({:.0f} MB/s): below a RAM limit of ~{:.0f} GB the experts "
                                       "come from the drive, measured below 0.1 tok/s. Put the model on an SSD "
                                       "or add RAM",
                                       mb_s, pin_gb)});
    else
        n.push_back({false,
                     "slow drive: the start takes ~14 minutes (all experts are read), then full "
                     "speed"});
}

class HipGfx1200 final : public Module {
public:
    std::string name() const override { return "hip-gfx1200"; }
    std::string alias() const override { return "hip"; }
    std::string title() const override { return "AMD RDNA3/RDNA4 (gfx1101/gfx1200/gfx1201), HIP"; }

    const Gpu* pick(const Hardware& h) const override {
        if (h.os != "linux" && h.os != "windows") return nullptr;
        const Gpu* best = nullptr;
        for (const Gpu& g : h.gpus)
            if (g.vendor == "AMD" && supported_hip_arch(g.arch) && !g.integrated &&
                (!best || g.vram_total > best->vram_total))
                best = &g;
        return best;
    }

    // Inkling and Ministral run two sequences (regions of one cache, core/memory/kv_regions.h), Bolt with its drafter
    // one: more agents queue; the numbers are in core/memory/kv_rows.h
    int max_agents_of(const std::string& model) const override { return kv_max_agents("hip", model); }

    Settings recommend(const Hardware& h) const override {
        Settings s;
        s.backend = "hip";
        s.model = primary_model(default_selection(budget_of(h)));
        // RAM: what the engine's own reserve rule leaves for the system and the desktop
        s.ram_gb = engine_ram_limit_gb(h.ram_total / GB, s.priority);
        // VRAM: what is free now; no limit is written, the engine takes the free memory at its start less its reserve
        if (const Gpu* g = pick(h)) {
            s.vram_gb = std::floor(std::max<int64_t>(0, g->vram_total - g->vram_used) / GB * 10) / 10;
            s.vram_total_gb = static_cast<double>(g->vram_total) / GB;
            s.vram_used_gb = static_cast<double>(std::max<int64_t>(0, g->vram_used)) / GB;
            if (const AmdGpuSpec* spec = gpu_spec(g)) s.gpu_gbs = spec->gbs;
        }
        s.drafter = default_drafter(s.model, s);
        s.seqs = fit_agents("hip", idle_card(s), s.ram_gb >= kTwoAgentRamGb ? 2 : 1);
        s.seqs = agents_within_speed_loss(h, s);
        s.ctx = auto_context(s);
        s.prompt_cache_gb = h.disk_free > 150 * GB ? 16 : 4;
        return s;
    }

    // Decode rate under the settings with the context the plan gives them
    double decode_of(const Hardware& h, Settings t) const {
        t.ctx = auto_context(t);
        const Range r = estimate(h, t, t.model).decode;
        return 0.5 * (r.lo + r.hi);
    }

    // The agents of the default: fewer while a lone chat would lose more than kContextLossShare of its speed against
    // one agent (the share the CUDA start rule uses); the context rule above has already kept every agent usable
    int agents_within_speed_loss(const Hardware& h, const Settings& s) const {
        Settings t = s;
        t.seqs = 1;
        const double alone = decode_of(h, t);
        for (t.seqs = s.seqs; t.seqs > 1; t.seqs--)
            if (decode_of(h, t) >= (1.0 - kContextLossShare) * alone) break;
        return t.seqs;
    }

    // Experts first (every GB of KV cache is a GB less for pinned experts, decode 0.6x without them), then the
    // largest context for all agents in the RAM that is left
    int auto_context(const Settings& s) const override { return plan_kv_context("hip", s); }

    Estimate estimate(const Hardware& h, const Settings& s, const std::string& model) const override {
        Estimate e;
        e.model = model;
        const offer::ModelCard* card = offer::model_card(model);
        const offer::Rate* r = card ? card->rate_at(kListContext) : nullptr;
        const auto* bytes = std::find_if(std::begin(MODEL_BYTES), std::end(MODEL_BYTES),
                                         [&](const ModelBytes& x) { return model == x.id; });
        if (model == "bienenelfe-1.1-q4_k_m" || !r || !r->decode_tps || bytes == std::end(MODEL_BYTES)) {
            e.setup = "this model has no measured speed on the HIP backend yet";
            return e;
        }
        const Gpu* g = pick(h);
        Machine m = machine_of(h, s, g, model);
        const bool unpinned = model == CURVE_MODEL && s.ram_gb - kv_ram_gb(s, model) < pin_all_gb(model);
        if (unpinned) m.decode_factor = UNPINNED_DECODE, m.prefill_factor = UNPINNED_PREFILL;
        const Anchor a = reference_anchor(*card, *r, *bytes);
        project(a, m, bytes->traffic, g && reference_class(h, *g), e);
        project_load(a, m, bytes->traffic, {std::min(s.seqs, max_agents_of(model)), static_cast<double>(s.ctx)}, e);
        const double mb_s = disk_mb_s(h);
        e.pinned = s.ram_gb - kv_ram_gb(s, model) >= pin_all_gb(model);
        const bool pinned = e.pinned;
        e.load_s = disk_at(mb_s, pinned ? &DiskPoint::load_pinned_s : &DiskPoint::load_unpinned_s);
        return e;
    }

    std::vector<Note> check(const Hardware& h, const Settings& s) const override {
        std::vector<Note> n;
        if (!pick(h)) n.push_back({true, "no supported AMD RDNA3/RDNA4 GPU (gfx1101/gfx1200/gfx1201) found"});
        check_cpu(h, n);
        check_gpu_access(h, n);
        const auto& mem = model_memory_of(s);
        const double need = std::min(kMinVramGb + std::max(0, s.seqs - 1) * mem.vram_seq_gb, mem.vram_min_gb(s.seqs));
        if (s.vram_gb - engine_reserve_gb(s) < need)
            n.push_back({true, vram_limit_note(pick(h), s.vram_gb - engine_reserve_gb(s), need, s.vram_limit)});
        if (s.vram_dropped) n.push_back({false, kVramDecidedNote});
        if (const std::string use = desktop_use_note(s); !use.empty()) n.push_back({false, use});
        check_experts(h, s, mem, n);
        for (Note& x : kv_context_notes("hip", s)) n.push_back(std::move(x));
        if (s.ram_gb * GB > h.ram_total - 2 * GB) n.push_back({true, kRamForSystemNote});
        return n;
    }

    std::vector<Package> packages(const Hardware& h) const override {
        if (h.os != "linux") return {};
        if (h.wsl) {
            Package dxg = Package{.id = "/dev/dxg",
                                  .purpose = "WSL2 GPU passthrough device",
                                  .hint = "run wsl --update on Windows and install the latest Windows GPU driver"};
            dxg.found = h.dxg_access;
            return {dxg};
        }
        Package kfd = Package{.id = "/dev/kfd",
                              .purpose = "access to the GPU (group render)",
                              .hint = "sudo usermod -aG render $USER, then log in again"};
        kfd.found = h.kfd_access;
        return {kfd};
    }

    std::vector<Step> toolchain(const std::string& repo) const override {
        return {{"Fetch and verify ROCm 10.1 into work/ (scripts/setup.sh, ~7 GB, no root)",
                 "scripts/setup.sh",
                 fs::exists(fs::path(repo) / "work/rocm-10.1/bin/python"),
                 {}}};
    }
};

}  // namespace

const Module& hip_gfx1200_module() {
    static const HipGfx1200 m;
    return m;
}

}  // namespace tona::install
