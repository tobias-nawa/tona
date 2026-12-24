// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The setup never shows a context above what a Metal start with TONA_CTX_AUTO=1 builds on an idle desktop
// (backends/metal/auto_ctx.h): for Ornith and Bolt, the models the start lowers by trial builds, on Macs of 16 to
// 64 GB. The start's bytes are the trial builds on the 32 GB M1 Max at its 2,048-token chunk; smaller Macs take a
// smaller chunk, so their fixed part is at most this one.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "backends/metal/auto_ctx_plan.h"
#include "core/flow.h"
#include "core/memory/priority.h"
#include "core/memory/unified_pool.h"
#include "core/memory/unified_second_chat.h"
#include "core/module.h"
#include "core/setup/kv_plan.h"
#include "core/setup/second_chat_plan.h"
#include "core/setup/unified_second_chat.h"
#include "models/context_floors.h"
#include "models/inkling/vram_geometry.h"
#include "testing/test_support.h"

namespace in = tona::install;
namespace mt = tona::metal;

namespace {

struct Start {
    const char* model;
    int64_t mapped;  // the weights file
    mt::CtxCost cost;
};
// research/measurements/2026-12-24-mac-auto-context.md, trial builds with the F16 cache; the bytes per position of the
// int8 planes are the planes alone (backends/metal/kv_q8.h), as the F16 trial matched the F16 planes to the byte:
// Ornith 10 layers and the MTP layer, Bolt 8 layers, 2 planes of 2 KV heads of hd * 9 / 8 bytes
constexpr Start kStarts[] = {{"ornith-1.5-35b-a3b", 21703000000, {972000000, 11 * 2 * 2 * 256 * 9 / 8}},
                             {"nemotron-bolt-74b-a9b-24gb", 22010000000, {1406000000, 8 * 2 * 2 * 128 * 9 / 8}}};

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

// What the start may hold: pool_check.h usable_bytes, with this Mac's working set and RAM and an idle desktop
int64_t start_usable(const in::Hardware& h) {
    const tona::backend::Priority p = tona::backend::Priority::Balanced;
    const int64_t ram = h.ram_total;
    const int64_t reserve = static_cast<int64_t>(tona::backend::effective_ram_reserve_gb(p, ram / 1e9) * 1e9);
    const int64_t pool = tona::inkling::unified_pool_bytes(h.gpus[0].vram_total, ram, reserve);
    return tona::backend::unified_usable_bytes(pool, tona::backend::kIdleDesktopGpuBytes,
                                               tona::backend::vram_reserve_bytes(p));
}

// The start's plan for `seqs` conversations: its trial cost and weights file, the state of a further conversation from
// the model's layout (the same function the setup calls), the first step of the engine's default
int64_t start_ctx(const Start& st, const in::Settings& s, const in::Hardware& h) {
    const tona::backend::UnifiedStart q{int64_t{1} << 30,
                                        st.mapped,
                                        start_usable(h),
                                        st.cost,
                                        in::unified_agent_state(st.model, s.drafter, int64_t{1} << 18),
                                        s.seqs};
    return tona::backend::plan_unified_second_chat(q, tona::kContextLossShare, tona::backend::kv_step_init(1 << 18))
        .ctx;
}

// One, two and three agents on Macs of 16 to 64 GB: the setup stays at or under what the start builds
void test_setup_never_above_the_start() {
    const bool print = std::getenv("TONA_PRINT_TABLE") != nullptr;
    const in::Module& m = in::metal_apple_module();
    for (const double ram : {16.0, 18.0, 24.0, 32.0, 64.0}) {
        const in::Hardware h = mac(ram);
        for (const Start& st : kStarts)
            for (const int agents : {1, 2, 3}) {
                in::Settings s = m.recommend(h);
                s.model = st.model, s.drafter = in::default_drafter(st.model, s), s.seqs = agents;
                const int64_t setup = in::kv_start_context("metal", s);
                const int64_t start = start_ctx(st, s, h);
                if (print)
                    std::printf("Mac %.0f GB %-28s agents %d setup %7lld start %7lld\n", ram, st.model, agents,
                                (long long)setup, (long long)start);
                EXPECT(setup <= 0 || setup <= start);
            }
    }
}

// Two agents on the Mac of 32 GB, the real starts: Ornith 231,424 of 254,976 positions with a step of 8,192 cells, Bolt
// 262,144 with 16,384. The step is the engine's, the context may differ by kRealGrains grains: the real start holds
// about 25 MB that its two trial builds do not see (auto_ctx_plan.h, pass buffers sized by the context), which is two
// grains of Ornith's 12.7 KB per position; the setup counts the anchor's figures and not those buffers.
void test_two_agents_on_32_gb_match_the_real_starts() {
    struct Real {
        const char* model;
        int64_t ctx, lone, step;
    };
    constexpr Real kReal[] = {{"ornith-1.5-35b-a3b", 231424, 254976, 8192},
                              {"nemotron-bolt-74b-a9b-24gb", 262144, 262144, 16384}};
    constexpr int64_t kRealGrains = 2;
    const in::Hardware h = mac(32);
    const in::Module& m = in::metal_apple_module();
    for (const Real& r : kReal) {
        in::Settings s = m.recommend(h);
        s.model = r.model, s.drafter = in::default_drafter(r.model, s), s.seqs = 2, s.ctx_auto = true;
        const auto plan = in::unified_second_chat_plan(s, in::metal_resident_gb(r.model), 262144);
        EXPECT(plan.has_value());
        if (!plan) continue;
        if (std::getenv("TONA_PRINT_TABLE"))
            std::printf("  pos %.0f state %lld ring-less %lld resident %.3f usable %.3f\n",
                        in::kv_bytes_per_pos("metal", r.model, s.drafter),
                        (long long)in::unified_agent_state(r.model, s.drafter, 262144),
                        (long long)in::unified_agent_state(r.model, "none", 262144), in::metal_resident_gb(r.model),
                        in::unified_room_gb(s));
        if (std::getenv("TONA_PRINT_TABLE"))
            std::printf("%s: setup %lld lone %lld step %lld; real %lld lone %lld step %lld\n", r.model,
                        (long long)plan->ctx, (long long)plan->lone_ctx, (long long)plan->chat.step, (long long)r.ctx,
                        (long long)r.lone, (long long)r.step);
        EXPECT(plan->chat.step == r.step);
        EXPECT(std::llabs(plan->ctx - r.ctx) <= kRealGrains * tona::backend::kUnifiedCtxGrain);
        EXPECT(std::llabs(plan->lone_ctx - r.lone) <= kRealGrains * tona::backend::kUnifiedCtxGrain);
    }
}

// The plan counts one full cache for Ornith and Bolt however many agents, and the page says what the rule chose
void test_plan_counts_one_cache_and_names_the_step() {
    const in::Hardware h = mac(32);
    const in::Module& m = in::metal_apple_module();
    for (const Start& st : kStarts) {
        EXPECT(in::kv_is_stepped("metal", st.model));
        EXPECT(in::kv_full_copies("metal", st.model, 3) == 1);
        in::Settings s = m.recommend(h);
        s.model = st.model, s.drafter = in::default_drafter(st.model, s), s.seqs = 2;
        EXPECT(in::second_chat_note("metal", s, in::metal_resident_gb(st.model)) ==
               "with 2 agents: two chats at the same time");
        s.seqs = 1;
        EXPECT(in::second_chat_note("metal", s, in::metal_resident_gb(st.model)).empty());
    }
    EXPECT(!in::kv_is_stepped("metal", "ministral-3-14b"));
}

}  // namespace

int main() {
    return tona::test::run("auto_ctx_mac", [&] {
        test_setup_never_above_the_start();
        test_two_agents_on_32_gb_match_the_real_starts();
        test_plan_counts_one_cache_and_names_the_step();
    });
}
