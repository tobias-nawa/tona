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

// The start's own terms in bytes, --ctx 262144 on the 32 GB M1 Max
// (research/measurements/2026-12-24-mac-auto-context.md, "Start terms"): the weights and allocations it holds
// (`taken`), the trial build's fixed bytes and bytes per position, and what a second slot holds beyond the planes of
// the 8,192 cells of the trial (`held - 8,192 * per_pos`)
struct Start {
    const char* model;
    int64_t taken;
    mt::CtxCost cost;
    int64_t agent_state;
};
constexpr Start kStarts[] = {
    {"ornith-1.5-35b-a3b", 21'702'508'544, {971'487'836, 12'672}, 309'427'200 - 8192 * 12'672},
    {"nemotron-bolt-74b-a9b-24gb", 22'010'429'440, {1'405'626'324, 4'608}, 579'567'616 - 8192 * 4'608}};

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

// The start's plan for `seqs` conversations from its measured terms, in `usable` bytes
tona::backend::UnifiedPlan start_plan_of(const Start& st, int seqs, int64_t usable) {
    const tona::backend::UnifiedStart q{int64_t{1} << 18, st.taken, usable, st.cost, st.agent_state, seqs};
    return tona::backend::plan_unified_second_chat(q, tona::kContextLossShare, tona::backend::kv_step_init(1 << 18));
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
                const int64_t start = start_plan_of(st, agents, start_usable(h)).ctx;
                if (print)
                    std::printf("Mac %.0f GB %-28s agents %d setup %7lld start %7lld\n", ram, st.model, agents,
                                (long long)setup, (long long)start);
                EXPECT(setup <= 0 || setup <= start);
            }
    }
}

// The real starts of the 32 GB Mac, at the usable bytes they logged: one agent and two. The setup never shows more than
// the start builds and at most kRealGrains grains less (the engine rounds down to a grain once the weights, the fixed
// bytes and the state are counted; the state of the setup is the model's layout, the start's is measured). The step is
// the engine's rule on the same numbers and must be equal.
void test_real_starts_on_32_gb() {
    struct Real {
        const char* model;
        int seqs;
        int64_t usable, ctx, lone, step;
    };
    constexpr Real kReal[] = {
        {"ornith-1.5-35b-a3b", 1, 25'962'167'680, 258048, 258048, 0},
        {"ornith-1.5-35b-a3b", 2, 25'930'121'216, 231424, 254976, 8192},
        {"nemotron-bolt-74b-a9b-24gb", 1, 25'962'167'680, 262144, 262144, 0},
        {"nemotron-bolt-74b-a9b-24gb", 2, 25'962'167'680, 262144, 262144, 16384},
    };
    constexpr int64_t kRealGrains = 2;
    for (const Real& r : kReal) {
        const auto plan = in::unified_plan_at(r.model, "none", r.seqs, r.usable, 262144);
        EXPECT(plan.has_value());
        if (!plan) continue;
        if (std::getenv("TONA_PRINT_TABLE"))
            std::printf("%s x%d: setup %lld lone %lld step %lld; real %lld lone %lld step %lld\n", r.model, r.seqs,
                        (long long)plan->ctx, (long long)plan->lone_ctx, (long long)plan->chat.step, (long long)r.ctx,
                        (long long)r.lone, (long long)r.step);
        if (r.seqs > 1) EXPECT(plan->chat.step == r.step);  // one agent has no second chat to step
        EXPECT(plan->ctx <= r.ctx && r.ctx - plan->ctx <= kRealGrains * tona::backend::kUnifiedCtxGrain);
        EXPECT(plan->lone_ctx <= r.lone && r.lone - plan->lone_ctx <= kRealGrains * tona::backend::kUnifiedCtxGrain);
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
        EXPECT(in::second_chat_note("metal", s) ==
               "with 2 agents: two chats at the same time; the number depends on what else is open");
        s.seqs = 1;
        EXPECT(in::second_chat_note("metal", s).empty());
    }
    EXPECT(!in::kv_is_stepped("metal", "ministral-3-14b"));
    // Unfitting Mac (zero room): unified_second_chat_note returns empty and metal_memory_text never prints negative GB.
    in::Settings tiny = m.recommend(mac(16));
    tiny.model = "ornith-1.5-35b-a3b", tiny.seqs = 2, tiny.vram_gb = 12.0, tiny.ram_gb = 10.0, tiny.ram_total_gb = 16.0;
    EXPECT(in::unified_second_chat_note(tiny).empty());
    tiny.ctx = 32768;
    const std::string mem_text = in::metal_memory_text(tiny);
    EXPECT(!mem_text.contains('-'));
}

}  // namespace

int main() {
    return tona::test::run("auto_ctx_mac", [&] {
        test_setup_never_above_the_start();
        test_real_starts_on_32_gb();
        test_plan_counts_one_cache_and_names_the_step();
    });
}
