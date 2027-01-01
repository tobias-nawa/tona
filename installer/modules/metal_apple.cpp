// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Module of the Metal backend: Apple silicon Macs. Recommendations come from measurements on an M1 Max 32 GB
// (research/measurements/2026-11-12-mac-dmt-server-ab.md, 2026-11-11-mac-decode-attn.md); the speeds are those
// measurements scaled to other chips by the bandwidth model of core/speed.h.
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <format>
#include <iterator>
#include <string>

#include "core/catalog.h"
#include "core/context_plan.h"
#include "core/flow.h"
#include "core/memory/kv_rows.h"
#include "core/model_memory.h"
#include "core/module.h"
#include "core/release/pkgs.h"
#include "core/room.h"
#include "core/setup/kv_plan.h"
#include "core/setup/second_chat_plan.h"
#include "core/setup/unified_second_chat.h"
#include "core/speed.h"
#include "core/sys.h"

namespace tona::install {

namespace {

constexpr double GB = 1e9;
// Minimum unified memory to run the smallest offered Mac models (Ministral 3 14B 8.2 GB, Inkling 2 Mini 11.4 GB):
// allows 16 GB and 24 GB Macs while still blocking 8 GB Macs. 32 GiB remains the M1 Max anchor reference class.
constexpr double kAnchorRamGb = 32 * 1.073741824;
constexpr double kMinRamGb = 15.0;
constexpr double kMinGpuGb = 10.0;
// Conversations at once that the Mac recommends and counts as measured. One: more than one shrinks the expert arena
// of every start (research/measurements/2026-11-28-mac-multi-decode.md: Coder 14.6 to 13.2 GB at two). Raising this to
// the PC default (2) is the one line to change once `scripts/ab.py` with TONA_SEQS=2 against 1 passes on the Mac; the
// page limit (kMaxAgents) already allows four.
constexpr int kMeasuredSeqs = 1;
// Measured on the M1 Max 32 GB, server with --ctx 32768. coder-dmt-164 with the MTP-164 drafter: bench-set decode
// (medians of 6 rounds: code 35.1, text 26.2), prefill of a 2048-token prompt 224.8 tok/s. coder-iq1_m with
// mtp-q8_0, the start the release installs: decode 17.9 tok/s at 2K and 16K of code, prefill 136.2 tok/s at 16K, all
// 6 starts within 10 % of the median (research/measurements/2026-11-26-mac-release-rates.md). `fixed_gb`: GPU working
// set the experts do not get (dense weights, KV, buffers): coder-iq1_m 26.8 GB working set less the 10.8 GB expert
// budget of that start (same file); coder-dmt-164 keeps its 17 GB of experts resident (unverified: no start log of
// the split). Bytes per token as the Coder's (docs/backends/hip-rx9060xt.md), dmt-164 with its 17 GB of experts.
// Effective KV read cost per position on Metal (FP16 KV, 2026-12-02-mac-metal-fp16-kv.md and
// 2026-12-07-final-sweep-m1max.md): Ornith 22.5 KB/pos reproduces 62.7 -> 52.1 tok/s (+0.5%); Bolt 42 KB/pos accounts
// for ALU-bound Metal attention and reproduces both the 2026-12-07 512p->16K sweep (24.1 -> 21.4 tok/s) and the
// 3-anchor FP16 data (20.9 @ 3.4K -> 18.1 @ 16K -> 12.9 @ 64K) within 10%; Inkling 24 KB/pos matches 26.5 -> 22.4.
constexpr double KV_READ_ORNITH = 22528.0, KV_READ_BOLT = 42e3;
struct MacAnchor {
    const char* model;
    double decode, prefill, prefill_16k, tokens_per_pass;
    uint32_t context_tokens;
    double fixed_gb;
    Traffic traffic;
};
constexpr MacAnchor ANCHORS[] = {
    {"coder-dmt-164", 35.1, 224.8, 0.0, 2.5, 32768, 9.8, {3.52, 0.98, 17.0, 0}},
    {"coder-iq1_m", 17.9, 136.2, 0.0, 2.5, 16000, 16.0, {3.52, 0.98, 25.2, 0}},
    {"ornith-1.5-35b-a3b", 62.7, 617.3, 501.8, 1.6, 4096, 2.6, {1.17, 0.64, 20.5, KV_READ_ORNITH}},
    {"qwen4-35b-a3b", 49.6, 422.3, 0.0, 1.6, 4096, 4.2, {2.10, 0.64, 18.1, 20e3}},
    {"nemotron-bolt-74b-a9b-24gb", 32.1, 214.3, 202.4, 1.6, 4096, 6.6, {4.97, 0.30, 17.05, KV_READ_BOLT}},
    {"inkling-2-mini-iq3_s", 26.5, 305.3, 279.5, 1.5, 4096, 2.0, {1.50, 0.62, 9.93, 24e3}},
    {"bienenelfe-1.1-iq2_xs", 42.1, 299.8, 270.3, 1.0, 4096, 2.5, {1.54, 0.35, 19.8, 10e3}},
    {"bienenelfe-1.1-q4_k_m", 22.0, 180.0, 0.0, 1.0, 4096, 3.0, {2.00, 0.70, 43.50, 10e3}},
    {"ministral-3-14b", 27.8, 175.5, 132.8, 1.0, 4096, 8.8, {8.24, 0.0, 0.0, 160e3}},
};
constexpr double ANCHOR_VRAM_GB = 26.8;  // the working set of the 32 GB M1 Max, as recommend() sets it

// Apple chips: peak memory bandwidth in GB/s and GPU cores (docs/hardware/mac-chips.md, sources there). Where a chip
// has two bandwidths by GPU core count (M3 Max, M4 Max, M5 Max) the lower one and its core count stand: the name of
// the chip does not tell the variant. The GPU reads 82% of the peak (334 of 409.6 GB/s measured on the M1 Max,
// research/measurements/2026-11-11-mac-bandwidth.md); the other chips are scaled with the same share (unverified).
struct Chip {
    const char* name;
    double peak_gbs, cores;
};
constexpr Chip CHIPS[] = {
    {"Apple M1", 68.3, 8},     {"Apple M1 Pro", 204.8, 16}, {"Apple M1 Max", 409.6, 32}, {"Apple M1 Ultra", 819.2, 64},
    {"Apple M2", 102.4, 10},   {"Apple M2 Pro", 204.8, 19}, {"Apple M2 Max", 409.6, 38}, {"Apple M2 Ultra", 819.2, 76},
    {"Apple M3", 102.4, 10},   {"Apple M3 Pro", 153.6, 18}, {"Apple M3 Max", 307.2, 30}, {"Apple M3 Ultra", 819.3, 80},
    {"Apple M4", 120, 10},     {"Apple M4 Pro", 273, 20},   {"Apple M4 Max", 410, 32},   {"Apple M5", 153, 10},
    {"Apple M5 Pro", 307, 20}, {"Apple M5 Max", 460, 32},
};
constexpr double GPU_READ_SHARE = 0.82;
constexpr const char* ANCHOR_CHIP = "Apple M1 Max";
// Expert reads from the SSD as the setup measures them (disk.cpp, measure_experts: 2 MiB blocks, 16 in flight), on the
// anchor's own M1 Max: 6.7 GB/s (the setup's drive probe on that machine,
// research/measurements/2026-11-27-mac-acceptance.md). The rule: every value of an anchor's machine comes from the same
// probe the setup runs, so the estimate on the anchor's hardware is the anchor's rate. The 13 GB/s of
// research/measurements/2026-11-11-mac-ssd.md came from another test (cached reads, probably) and is not used.
constexpr double SSD_EXPERT_GBS = 6.7;

const Chip* find_chip(const std::string& cpu) {
    const auto* c = std::find_if(std::begin(CHIPS), std::end(CHIPS), [&](const Chip& x) { return cpu == x.name; });
    return c == std::end(CHIPS) ? nullptr : c;
}

// What the speed model reads from this Mac. Unified memory has no RAM tier: the experts the arena misses come from
// the SSD.
Machine machine_of(const Hardware& h, const Settings& s, double fixed_gb) {
    Machine m;
    // `fixed_gb` holds the KV cache of the measured start (one agent, 32K); a larger cache takes the experts' room
    // Per model row of the Metal cache (f32, core/memory/kv_rows.h); the measured start held 32K of one agent
    const double kv_gb =
        (s.ctx * s.seqs - static_cast<double>(kMacAnchorCtx)) * kv_bytes_per_pos("metal", s.model, s.drafter) / GB;
    if (const Chip* c = find_chip(h.cpu)) m.gpu_gbs = c->peak_gbs * GPU_READ_SHARE, m.units = c->cores;
    m.fast_gb = std::max(0.0, s.vram_gb - fixed_gb - kv_gb);
    if (h.disk_speed.expert_mb_s > 0) m.drive_gbs = h.disk_speed.expert_mb_s / 1000;
    return m;
}

Anchor anchor_of(const MacAnchor& a) {
    Hardware h;
    h.cpu = ANCHOR_CHIP;
    Settings s;
    s.vram_gb = ANCHOR_VRAM_GB, s.ctx = kMacAnchorCtx, s.seqs = 1;  // the measured start
    Anchor r;
    r.machine = machine_of(h, s, a.fixed_gb);
    r.machine.drive_gbs = SSD_EXPERT_GBS;
    r.decode = a.decode, r.prefill = a.prefill, r.context_tokens = a.context_tokens;
    r.label = "M1 Max 32 GB";
    r.tokens_per_pass = a.tokens_per_pass;
    if (a.prefill > 0) r.prefill_anchors.push_back({a.context_tokens, a.prefill});
    if (a.prefill_16k > 0) r.prefill_anchors.push_back({16384, a.prefill_16k});
    return r;
}

// GPU working set at which the model keeps its dense weights, buffers, and all experts resident (the KV cache comes on
// top): the measured fixed part plus every expert of the anchor, else the model's own profile.
double resident_gb(const std::string& model) {
    const auto* a =
        std::find_if(std::begin(ANCHORS), std::end(ANCHORS), [&](const MacAnchor& x) { return model == x.model; });
    if (a != std::end(ANCHORS)) return a->fixed_gb + a->traffic.experts_gb;
    const ModelMemoryProfile& mem = model_memory_of(model);
    return mem.vram_base_gb + mem.experts_gb;
}

double kv_row(const Settings& s) { return kv_bytes_per_pos("metal", s.model, s.drafter); }

// The models whose weights stay whole in the GPU, the only ones TONA_RAM_GB does not bind; the arena models (qwen4exp:
// the Coder and Qwen4) are the ones with the indexer's rows in graphics memory (core/memory/kv_rows.h)
bool holds_weights(const Settings& s) {
    const kvrows::Model& m = kvrows::model_of(s.model);
    return m.id == s.model && m.metal.vram_only_bytes == 0 && priority_from_id(s.priority) != Priority::Work;
}

// The room as the engine counts it at its start: the RAM less its reserve, not the RAM share of "desktop"
Settings engine_room(const Settings& s) {
    Settings p = s;
    if (s.ram_total_gb > 0) p.ram_gb = engine_ram_limit_gb(s.ram_total_gb, s.priority);
    return p;
}

// What Tona holds with every agent's context full: weights and buffers, and the cache of the planned context
double full_context_gb(const Settings& s) {
    return resident_gb(s.model) + kv_row(s) * static_cast<double>(s.ctx) * std::max(1, s.seqs) / GB;
}

int macos_major(const Hardware& h) {
    const std::string v = h.distro_name.substr(std::min(h.distro_name.size(), std::string("macOS ").size()));
    return v.empty() || !std::isdigit(static_cast<unsigned char>(v[0])) ? 0 : std::stoi(v);
}

class MetalApple final : public Module {
public:
    std::string name() const override { return "metal"; }
    std::string title() const override { return "Apple silicon (M1 or newer), Metal backend"; }

    const Gpu* pick(const Hardware& h) const override {
        for (const Gpu& g : h.gpus)
            if (h.os == "macos" && g.vendor == "Apple") return &g;
        return nullptr;
    }

    Settings recommend(const Hardware& h) const override {
        Settings s;
        s.backend = "metal";
        const HwBudget budget = budget_of(h);
        s.model = primary_model(default_selection(budget));
        // Where no model keeps a usable context on this Mac, none is recommended: check() says so before any download
        if (s.model.empty() && no_model_note(budget).empty()) {
            s.model = metal_apple_model([](const std::string& id) {
                const CatalogEntry* e = find_entry(id);
                return e && pinned(*e);
            });
        }
        s.ram_gb = engine_ram_limit_gb(h.ram_total / GB, s.priority);
        s.ram_total_gb = h.ram_total / GB;
        if (const Gpu* g = pick(h)) {
            s.vram_gb = std::floor(static_cast<double>(g->vram_total) / GB * 10) / 10;
            s.vram_used_gb = static_cast<double>(std::max<int64_t>(0, g->vram_used)) / GB;  // others' GPU memory now
        }
        s.drafter = default_drafter(s.model, s);
        s.seqs = kMeasuredSeqs;  // limits() below holds what the pages offer
        // The planner's context, as on the other platforms: the KV cache grows on demand (stepped KvPool), so the
        // larger limit reserves nothing up front; a short request keeps the memory and speed of a 32K start
        s.ctx = auto_context(s);
        s.oea = false;  // shared experts of parallel conversations: HIP backend only
        s.prompt_cache_gb = h.disk_free > 150 * GB ? 16 : 4;
        return s;
    }

    // Stepped dynamic KV starts at 16K per slot and grows geometrically on demand, so multi-agent and longer contexts
    // no longer reserve full max_ctx upfront. The Metal server reads no VRAM limit.
    Limits limits() const override { return {kMaxAgents, {}, true, false}; }

    // "auto". The models that keep all their weights in the GPU (all but the Coder and Qwen4, whose experts the arena
    // streams from the SSD) plan in the room the engine checks its start against (unified_room_gb, the RAM less the
    // engine's reserve): the RAM share of "desktop" does not bind them, the engine loads their weights whole.
    // Decision: with priority "work" the share still limits their cache, because that user put the other programs
    // first. The arena models plan in the share, which the arena keeps (arena.mm reads TONA_RAM_GB). Where not even the
    // first step fits, the floor of 32K stays, the context of every Mac measurement.
    int auto_context(const Settings& s) const override {
        if (s.vram_gb <= 0) return plan_context({s.ram_gb, resident_gb(s.model), kv_row(s), s.seqs});
        // nothing fits: the floor stays written, the model is not offered (check() says why) and the engine refuses it
        if (holds_weights(s)) return std::max(kContextFloor, kv_unified_context(engine_room(s), resident_gb(s.model)));
        return plan_context({unified_room_gb(s), resident_gb(s.model), kv_row(s), s.seqs});
    }

    // A model that keeps its weights in the GPU takes its weights, buffers and the cache of the planned context
    // whatever TONA_RAM_GB says: the written value is that, so it claims no limit the engine does not keep
    double written_ram_gb(const Settings& s) const override {
        if (s.vram_gb <= 0 || !holds_weights(s) || s.ctx <= 0) return s.ram_gb;
        return std::ceil(full_context_gb(s) * 10) / 10;
    }

    // The offer data's rates are the reference PC's. The Mac's own measurements, scaled to this chip, are these; a
    // model without one has no estimate.
    Estimate estimate(const Hardware& h, const Settings& s, const std::string& model) const override {
        Estimate e;
        e.model = model;
        const auto* a =
            std::find_if(std::begin(ANCHORS), std::end(ANCHORS), [&](const MacAnchor& x) { return model == x.model; });
        if (a == std::end(ANCHORS)) {
            e.setup = "this model has no measured speed on the Mac";
            return e;
        }
        const bool same_class = h.cpu == ANCHOR_CHIP && h.ram_total >= kAnchorRamGb * GB;
        // The headline is the rate of the measured start (one agent, 32K); only the rate under the settings takes the
        // room that more agents or a longer context hold
        Settings measured = s;
        measured.ctx = kMacAnchorCtx, measured.seqs = 1;
        project(anchor_of(*a), machine_of(h, measured, a->fixed_gb), a->traffic, same_class, e);
        project_load(anchor_of(*a), machine_of(h, s, a->fixed_gb), a->traffic, {s.seqs, static_cast<double>(s.ctx)}, e);
        return e;
    }

    std::vector<Note> check(const Hardware& h, const Settings& s) const override {
        std::vector<Note> n;
        if (!pick(h)) n.push_back({true, "no Apple silicon GPU found; this backend runs only there"});
        if (const int v = macos_major(h); v && v < 15)
            n.push_back({true, std::format("macOS {} is too old: the kernels need Metal 3.2 (macOS 15 or newer)", v)});
        if (h.ram_total < kMinRamGb * GB)
            n.push_back({true, std::format("{:.0f} GB RAM: at least 16 GB unified memory is needed for the Mac models",
                                           h.ram_total / GB)});
        if (const Gpu* g = pick(h); g && g->vram_total / GB < kMinGpuGb)
            n.push_back({true, std::format("GPU working set {:.1f} GB: at least {:.0f} GB needed for the Mac models",
                                           g->vram_total / GB, kMinGpuGb)});
        // Ornith and Bolt run a second conversation by the engine's rule (note below); the others are not measured
        if (s.seqs > kMeasuredSeqs && !unified_stepped_model(s.model))
            n.push_back({false, "more than one conversation is not measured on the Mac"});
        if (const std::string t = second_chat_note("metal", s); !t.empty()) n.push_back({false, t});
        if (s.model.empty())
            if (const std::string why = no_model_note(budget_of(h)); !why.empty()) n.push_back({true, why});
        if (const std::string why = no_coding_note(budget_of(h)); !why.empty()) n.push_back({false, why});
        return n;
    }

    std::vector<Package> packages(const Hardware&) const override { return {}; }

    // A checkout builds the kernels at build time with Apple's Metal toolchain; a release ships the prebuilt library
    std::vector<Step> toolchain(const std::string&) const override {
        return {{"Metal toolchain for building the kernels (Xcode component, ~700 MB)",
                 "xcodebuild -downloadComponent MetalToolchain",
                 run("xcrun --find metal").status == 0,
                 {}}};
    }
};

}  // namespace

double metal_resident_gb(const std::string& model) { return resident_gb(model); }

std::string metal_memory_text(const Settings& s) {
    const kvrows::Model& m = kvrows::model_of(s.model);
    if (s.backend != "metal" || s.vram_gb <= 0 || m.id != s.model || m.metal.vram_only_bytes != 0) return {};
    if (!holds_weights(s)) {
        const double weights = resident_gb(s.model);
        if (weights <= s.ram_gb) return {};
        return std::format(
            "RAM limit        {:g} GB (page cache included)\n                 The model's weights alone take "
            "{:.1f} GB, more than the {:g} GB this priority leaves Tona, so the context stays at {}.\n",
            s.ram_gb, weights, s.ram_gb, context_text(s.ctx));
    }
    // Inkling's cache grows with the conversation (stepped KvPool, models/inkling2/backend.mm); Ornith, Bolt and
    // Ministral allocate the cache of the whole context when they load. Both numbers in GiB, the unit macOS names
    // the RAM in (a 32 GiB Mac reads "32 GB").
    const double gib = 1073741824.0 / 1e9;
    const double takes = full_context_gb(s) / gib, total = s.ram_total_gb / gib;
    const double left = std::max(0.0, total - takes);
    if (s.model.starts_with("inkling-"))
        return std::format(
            "Memory           Tona takes up to about {:.0f} of {:.0f} GB, more as a conversation gets "
            "longer; about {:.0f} GB stay for other programs\n",
            takes, total, left);
    return std::format(
        "Memory           Tona takes about {:.0f} of {:.0f} GB while the model is loaded, about {:.0f} GB "
        "stay for other programs\n",
        takes, total, left);
}

std::string metal_apple_model(const std::function<bool(const std::string&)>& installable) {
    if (installable("coder-dmt-164") && installable(drafter_entry_id("mtp", "coder-dmt-164"))) return "coder-dmt-164";
    for (const offer::ModelCard& c : offer::model_cards())
        if (c.listed && installable(c.id)) return c.id;
    return "";
}

const Module& metal_apple_module() {
    static const MetalApple m;
    return m;
}

}  // namespace tona::install
