// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The gate of the recommendation: on every machine class the setup knows (cards of 6 to 24 GB with 16 to 64 GB of RAM
// on CUDA and HIP, Macs of 16 to 64 GB), the model it recommends gets at least kContextUseful positions from the
// engine's own planner, and where no model does the setup recommends none and says so before any download.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <string>
#include <vector>

#include "backends/metal/host_math.h"
#include "core/context_plan.h"
#include "core/flow.h"
#include "core/memory/priority.h"
#include "core/memory/unified_pool.h"
#include "core/model_memory.h"
#include "core/module.h"
#include "core/setup/kv_plan.h"
#include "core/setup/ministral_geometry.h"
#include "core/space.h"
#include "models/inkling/vram_geometry.h"
#include "models/ministral3/vram_geometry.h"
#include "offer/offer.h"
#include "testing/test_support.h"

namespace in = tona::install;
using namespace tona::test;

namespace {

constexpr int64_t kMiB = 1 << 20;

in::Hardware pc(const char* vendor, double card_gib, double ram_gib) {
    in::Hardware h;
    h.os = "linux", h.cpu_vendor = "AuthenticAMD", h.avx2 = true, h.cores = 16, h.threads = 32, h.ram_gbs = 72;
    h.kfd_access = true, h.disk_free = static_cast<int64_t>(500e9);
    // what a card reports: its size less a few MiB, and a machine's RAM less what the firmware keeps
    h.ram_total = static_cast<int64_t>((ram_gib - 0.4) * 1024) * kMiB;
    in::Gpu g;
    g.vendor = vendor;
    if (g.vendor == "NVIDIA")
        g.name = "NVIDIA GeForce RTX 4070", g.arch = "sm89";
    else
        g.name = "AMD Radeon RX 9060 XT", g.arch = "gfx1200", g.pci_device = 0x7590;
    g.vram_total = static_cast<int64_t>(card_gib * 1024 - 8) * kMiB;
    h.gpus = {g};
    return h;
}

in::Hardware mac(double ram_gib) {
    in::Hardware h;
    h.os = "macos", h.distro_name = "macOS 27.0.1", h.cpu = "Apple M1 Max", h.cpu_vendor = "Apple";
    h.ram_total = static_cast<int64_t>(ram_gib * (1LL << 30)), h.disk_free = static_cast<int64_t>(500e9);
    in::Gpu g;
    g.vendor = "Apple", g.name = "Apple M1 Max", g.arch = "apple-m1-max";
    g.vram_total = h.ram_total / 100 * 78;  // the working set the setup reads (flow.cpp: 78% of the memory)
    h.gpus = {g};
    return h;
}

struct Row {
    std::string machine, model;
    int64_t ctx = 0;
    bool warned = false;
};

Row row_of(const in::Module& m, const in::Hardware& h, std::string machine) {
    const in::Settings s = m.recommend(h);
    Row r{std::move(machine), s.model, in::kv_start_context(s.backend, s), false};
    for (const in::Note& n : m.check(h, s)) r.warned = r.warned || n.warn;
    return r;
}

void test_every_recommendation_fits() {
    std::vector<Row> rows;
    for (const char* vendor : {"NVIDIA", "AMD"}) {
        const in::Module& m = *in::find_module_named(std::string(vendor) == "NVIDIA" ? "cuda" : "hip-gfx1200");
        for (double card : {6.0, 8.0, 10.0, 12.0, 16.0, 24.0})
            for (double ram : {16.0, 32.0, 64.0})
                rows.push_back(row_of(m, pc(vendor, card, ram),
                                      std::format("{} {:.0f} GB card, {:.0f} GB RAM", m.name(), card, ram)));
    }
    for (double ram : {16.0, 18.0, 24.0, 32.0, 64.0})
        rows.push_back(row_of(in::metal_apple_module(), mac(ram), std::format("metal Mac {:.0f} GB", ram)));
    const bool print = std::getenv("TONA_PRINT_TABLE") != nullptr;
    for (const Row& r : rows) {
        if (print)
            std::printf("%-40s %-24s %8lld%s\n", r.machine.c_str(), r.model.empty() ? "(none)" : r.model.c_str(),
                        static_cast<long long>(r.ctx), r.warned ? "  warned" : "");
        // a recommendation keeps a usable context; no recommendation says why, before a download
        if (!r.model.empty())
            EXPECT(r.ctx >= in::kContextUseful);
        else
            EXPECT(r.warned);
    }
}

// Listed models that the file size alone would offer for the task but the pool of the Mac cannot hold
std::string dropped_by_the_pool(const char* task, const in::HwBudget& b) {
    std::string dropped;
    const auto fit = in::fitting_models(task, b);
    for (const tona::offer::ModelCard& c : tona::offer::model_cards()) {
        if (!c.listed || std::find(c.tasks.begin(), c.tasks.end(), task) == c.tasks.end()) continue;
        const uint64_t bytes = in::model_bytes(c.id);
        const bool by_size =
            in::fit_of_size(bytes > 0 ? static_cast<double>(bytes) / 1e9 : c.size_gb(), b) != in::list::Fit::TooLarge;
        if (by_size && std::find(fit.begin(), fit.end(), c.id) == fit.end()) dropped += " " + c.id;
    }
    return dropped;
}

// Every model the setup offers on a Mac keeps kContextUseful positions in the pool of the Mac: Inkling and Ministral by
// the engine's planner, the others by what the pool leaves above the weights they keep resident, counted here once more
// from the Mac's own numbers (the rows of the cache and the anchors), not from the function under test
// A model the Mac is offered gets kContextUseful positions: from the engine's own plan where it has one, else from the
// pool less its resident weights
bool has_room(const std::string& id, const in::HwBudget& b, double pool) {
    if (id == "inkling-2-mini-iq3_s" || id == "ministral-3-14b")
        return in::kv_unified_context(id, in::default_drafter(id), b.vram_gb, b.ram_gb, in::metal_resident_gb(id)) >=
               in::kContextUseful;
    const double kv = in::kv_bytes_per_pos("metal", id, in::default_drafter(id)) * in::kContextUseful / 1e9;
    return in::metal_resident_gb(id) + kv <= pool;
}

void test_every_offered_mac_model_has_room() {
    const bool print = std::getenv("TONA_PRINT_TABLE") != nullptr;
    for (const double ram : {16.0, 18.0, 24.0, 32.0, 64.0}) {
        const in::Hardware h = mac(ram);
        const in::HwBudget b = in::budget_of(h);
        in::Settings room;  // the Mac's room as the setup counts it: an idle desktop beside us, balanced priority
        room.backend = "metal", room.vram_gb = std::floor(b.vram_gb * 1.073741824 * 10) / 10;
        room.ram_gb = in::engine_ram_limit_gb(b.ram_gb * 1.073741824);
        const double pool = in::unified_room_gb(room);
        for (const char* task : {"coding", "knowledge"}) {
            std::string list;
            for (const std::string& id : in::fitting_models(task, b)) {
                list += (list.empty() ? "" : ", ") + id;
                EXPECT(has_room(id, b, pool));
            }
            const std::string dropped = dropped_by_the_pool(task, b);
            if (print)
                std::printf("metal Mac %.0f GB %-9s: %s | dropped by the pool:%s\n", ram, task,
                            list.empty() ? "(none)" : list.c_str(), dropped.empty() ? " none" : dropped.c_str());
        }
    }
}

// The 16 GB Mac, step by step: the pool the engine grants (the smaller of the GPU working set and the RAM less its
// reserve), the weights and cache the planner counts against it, and how the planned context moves with the share of
// the RAM that the GPU may hold (the setup assumes 78%, measured on the 32 GB Mac only)
void test_the_16_gb_mac() {
    const bool print = std::getenv("TONA_PRINT_TABLE") != nullptr;
    const std::string id = "ministral-3-14b";
    const std::string drafter = in::default_drafter(id);
    constexpr double kGiB = 1.073741824;
    for (const double share : {0.60, 2.0 / 3.0, 0.70, 0.75, 0.78, 0.80}) {
        const int ctx = in::kv_unified_context(id, drafter, 16.0 * share, 16.0, in::metal_resident_gb(id));
        const double pos = in::kv_bytes_per_pos("metal", id, drafter);
        if (print)
            std::printf(
                "16 GB Mac, GPU share %.0f%%: working set %.2f GB, Ministral planned %d positions, %.0f B each\n",
                share * 100, 16.0 * share * kGiB, ctx, pos);
        // less memory never gives more context
        if (share > 0.60)
            EXPECT(ctx >= in::kv_unified_context(id, drafter, 16.0 * 0.60, 16.0, in::metal_resident_gb(id)));
    }
    const double base = in::model_memory_of(id).vram_base_gb, reserve = in::engine_reserve_gb(in::Settings{});
    const double ram_limit = in::engine_ram_limit_gb(16.0 * kGiB);
    if (print)
        std::printf("16 GB Mac: RAM limit %.0f GB, weights counted %.2f GB, reserve %.2f GB\n", ram_limit, base,
                    reserve);
    // Inkling: the engine's check (inkling::unified_pool_short, backends/metal/models/inkling2/backend.mm) with the
    // load of 13.9 GB that the refusal text of a 16 GB Mac names, and the planner agrees: no position
    const int64_t pool =
        tona::inkling::unified_pool_bytes(static_cast<int64_t>(16.0 * 0.78 * kGiB * 1e9),
                                          static_cast<int64_t>(16.0 * kGiB * 1e9), static_cast<int64_t>(2.0 * 1e9));
    EXPECT(tona::inkling::unified_pool_short(13900000000, pool));
    EXPECT(in::kv_unified_context("inkling-2-mini-iq3_s", in::default_drafter("inkling-2-mini-iq3_s"), 16.0 * 0.78,
                                  16.0, in::metal_resident_gb("inkling-2-mini-iq3_s")) == 0);
}

// Ministral on the Mac: the context the setup plans, with the others' GPU memory read as 0, 0.49 (an idle desktop) and
// 2 GB, passes the engine's start check without its warning (backends/metal/pool_check.h with the backend's own count,
// models/ministral3/vram_geometry.h, core/memory/unified_pool.h), and one position more breaks the plan's room. The
// engine sees the exact working set and RAM; the setup the values it rounds down. 16 GB: the working set of a 16 GB Mac
// (backends/metal/tests/test_metal_host.cpp, 10,854 MiB); the others 78% of the RAM.
void ministral_plan_passes_the_check(double ram_gib, double others_gb, bool print) {
    const std::string id = "ministral-3-14b";
    constexpr double kGiB = 1073741824.0;
    const auto ram = static_cast<int64_t>(ram_gib * kGiB);
    const int64_t ws = ram_gib == 16.0 ? int64_t{10854} << 20 : ram / 100 * 78;
    in::Settings s;
    s.backend = "metal", s.model = id, s.seqs = 1, s.drafter = "none", s.vram_used_gb = others_gb;
    s.vram_gb = std::floor(static_cast<double>(ws) / kGiB * 1.073741824 * 10) / 10;
    s.ram_gb = in::engine_ram_limit_gb(ram_gib * 1.073741824);
    const int64_t ctx = in::kv_engine_ctx("metal", s, 262144);
    const auto kv_row = static_cast<int64_t>(in::kv_bytes_per_pos("metal", id, "none"));
    const tona::ministral3::MetalLoad engine{in::kMinistralShape, in::kMinistralWeightBytes,
                                             tona::metal::metal_prefill_chunk(static_cast<uint64_t>(ws)), kv_row};
    const int64_t pool = tona::inkling::unified_pool_bytes(
        ws, ram,
        static_cast<int64_t>(tona::backend::effective_ram_reserve_gb(tona::backend::priority(), ram / 1e9) * 1e9));
    const int64_t line = tona::backend::unified_usable_bytes(
        pool, static_cast<int64_t>(others_gb * 1e9), tona::backend::vram_reserve_bytes(tona::backend::priority()));
    const int64_t start = tona::ministral3::metal_needed_bytes(engine, ctx);
    EXPECT(ctx > 0 && start <= line);
    const tona::ministral3::MetalLoad planned{in::kMinistralShape, in::kMinistralWeightBytes,
                                              tona::metal::metal_prefill_chunk(static_cast<uint64_t>(s.vram_gb * 1e9)),
                                              kv_row};
    EXPECT(ctx == 262144 ||
           tona::ministral3::metal_needed_bytes(planned, ctx + 1) > static_cast<int64_t>(in::unified_room_gb(s) * 1e9));
    if (print)
        std::printf("Ministral Mac %.0f GB, others %.2f GB: planned %lld positions, start %.2f GB, line %.2f GB\n",
                    ram_gib, others_gb, static_cast<long long>(ctx), static_cast<double>(start) / 1e9,
                    static_cast<double>(line) / 1e9);
}

void test_ministral_plan_passes_the_check() {
    const bool print = std::getenv("TONA_PRINT_TABLE") != nullptr;
    for (const double ram_gib : {16.0, 18.0, 24.0, 32.0})
        for (const double others_gb : {0.0, 0.49, 2.0}) ministral_plan_passes_the_check(ram_gib, others_gb, print);
}

// Where no model fits, nothing is recommended and the machine page says why in plain words, with what would do
void test_no_model_says_so() {
    const in::Hardware small_mac = mac(8);
    const in::Settings none = in::metal_apple_module().recommend(small_mac);
    EXPECT(none.model.empty());
    const std::string note = in::no_model_note(in::budget_of(small_mac));
    if (std::getenv("TONA_PRINT_TABLE")) std::printf("%s\n", note.c_str());
    EXPECT(note.starts_with("No model fits this machine: with 8 GB of memory") && note.contains("A Mac with "));
    bool warned = false;
    for (const in::Note& n : in::metal_apple_module().check(small_mac, none))
        warned = warned || (n.warn && n.text == note);
    EXPECT(warned);
    const in::Hardware tiny_pc = pc("NVIDIA", 3, 16);
    const in::Settings pc_none = in::find_module_named("cuda")->recommend(tiny_pc);
    EXPECT(pc_none.model.empty());
    // the PC pages say it in the task page (tui_pages.cpp), where its screens are checked
    EXPECT(in::no_model_note(in::budget_of(tiny_pc)).starts_with("No model fits this machine"));
    // a Mac that fits a model gets no such sentence
    EXPECT(in::no_model_note(in::budget_of(mac(16))).empty());
}

}  // namespace

int main() {
    return tona::test::run("recommend_fits", [&] {
        test_every_recommendation_fits();
        test_every_offered_mac_model_has_room();
        test_the_16_gb_mac();
        test_ministral_plan_passes_the_check();
        test_no_model_says_so();
    });
}
