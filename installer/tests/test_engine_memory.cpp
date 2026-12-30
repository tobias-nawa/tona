// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The remembered answer of the engine's plan (core/setup/engine_memory.h) equals a fresh one after the setup changes a
// setting the plan reads, or the environment changes one of the variables the plan reads. The list of variables was
// found by logging getenv over the plan of every backend and model; a variable the plan starts to read and the list
// lacks shows here only if this test sets it, so a new read of the environment goes into kEngineEnv and into this loop.
#include <string>
#include <vector>

#include "core/memory/kv_rows.h"
#include "core/setup/engine_memory.h"
#include "core/setup/kv_plan.h"
#include "core/setup/lone_cost.h"
#include "core/setup/q4_rule.h"
#include "core/setup/rule_memory.h"
#include "core/setup/second_chat_plan.h"
#include "testing/test_support.h"

namespace in = tona::install;
using namespace tona::test;

namespace {

in::Settings card(const std::string& backend, double vram_gb) {
    in::Settings s;
    s.backend = backend, s.model = "inkling-2-mini-iq3_s", s.drafter = "mtp";
    s.vram_total_gb = vram_gb + 0.5, s.vram_gb = vram_gb, s.ram_gb = 32, s.seqs = 1;
    s.gpu_gbs = 450, s.host_link_gbs = 25;
    return s;
}

// Both answers for the settings and the request, remembered first so that an earlier answer would be reused
void expect_same(const in::Settings& s, const char* what) {
    for (const int64_t wanted : {65536, 131072, 262144}) {
        int64_t short_a = 0, short_b = 0;
        const int64_t a = in::kv_engine_ctx(s.backend, s, wanted, 0, 0, &short_a);
        const int64_t b = in::kv_engine_ctx_fresh(s.backend, s, wanted, 0, 0, &short_b);
        if (a != b || short_a != short_b)
            std::fprintf(stderr, "%s: %s %.0f GB asked %lld: remembered %lld (short %lld), fresh %lld (short %lld)\n",
                         what, s.backend.c_str(), s.vram_gb, static_cast<long long>(wanted), static_cast<long long>(a),
                         static_cast<long long>(short_a), static_cast<long long>(b), static_cast<long long>(short_b));
        EXPECT(a == b && short_a == short_b);
    }
}

void test_a_changed_setting_gives_the_fresh_answer() {
    for (const char* backend : {"hip", "cuda"})
        for (const double gb : {8.0, 12.0, 16.0}) {
            in::Settings s = card(backend, gb);
            expect_same(s, "start");
            for (const char* priority : {"work", "tona", "balanced"}) {
                s.priority = priority;
                expect_same(s, "priority");
            }
            s.ram_gb = 13;
            expect_same(s, "ram");
            s.vram_headless = true;
            expect_same(s, "headless");
        }
}

void test_a_changed_variable_gives_the_fresh_answer() {
    const std::vector<std::pair<const char*, const char*>> changes = {
        {"TONA_VRAM_RESERVE_MB", "2048"}, {"TONA_VRAM_RESERVE_ADAPTIVE", "0"}, {"TONA_PRIORITY", "work"},
        {"TONA_DETERMINISTIC", "1"},      {"TONA_PROMPT_RAM_GB", "0"},         {"TONA_TEST_STASH_RESERVE_GB", "1"},
        {"TONA_KV_STEP_INIT", "64"},      {"TONA_IK_HOST_RING", "0"},          {"TONA_CUDA_HOST_ROWS", "0"}};
    for (const char* backend : {"hip", "cuda"}) {
        const in::Settings s = card(backend, 12.0);
        expect_same(s, "before");
        for (const auto& [name, value] : changes) {
            set_env(name, value);
            expect_same(s, name);
            unset_env(name);
            expect_same(s, "restored");
        }
    }
}

// "Work first" on the priority page reaches the sums of the setup: the RAM limit and the VRAM reserve follow the
// settings, never the environment of the setup
void test_the_priority_of_the_settings_reaches_the_reserves() {
    unset_env("TONA_PRIORITY");
    const double work = in::engine_ram_limit_gb(64.0, "work"), balanced = in::engine_ram_limit_gb(64.0, "balanced"),
                 tona = in::engine_ram_limit_gb(64.0, "tona");
    EXPECT(work < balanced && balanced < tona);
    set_env("TONA_PRIORITY", "work");  // the environment changes nothing of what the settings say
    EXPECT(in::engine_ram_limit_gb(64.0, "tona") == tona);
    EXPECT(in::engine_ram_limit_gb(64.0, "balanced") == balanced);
    for (const char* backend : {"hip", "cuda"}) {
        in::Settings s = card(backend, 16.0);
        s.priority = "work";
        const double reserve_work = in::engine_reserve_gb(s);
        s.priority = "tona";
        // the CUDA engine keeps its own floor whatever the priority (cuda_default_reserve_mb)
        EXPECT(std::string(backend) == "cuda" ? in::engine_reserve_gb(s) <= reserve_work
                                              : in::engine_reserve_gb(s) < reserve_work);
        set_env("TONA_PRIORITY", "tona");
        s.priority = "work";
        EXPECT(in::engine_reserve_gb(s) == reserve_work);
    }
    unset_env("TONA_PRIORITY");
}

void test_rule_key_and_watchdog_reserve() {
    unset_env("TONA_VRAM_RESERVE_MB");
    in::Settings s = card("cuda", 16.0);
    s.vram_total_gb = 16.0, s.vram_headless = false;
    const in::CardTerms disp = in::card_terms(s, 1, 65536);
    s.vram_headless = true;
    const in::CardTerms head = in::card_terms(s, 1, 65536);
    EXPECT(disp.limits.has_watchdog && !head.limits.has_watchdog);
    EXPECT(disp.reserve_at && head.reserve_at);
    // Display GPU enforces 1024 MiB floor vs 768 MiB headless floor (256 MiB difference).
    EXPECT(disp.reserve_at(disp.limits.free_vram) == head.reserve_at(head.limits.free_vram) + (256ull << 20));
    const in::RuleKey k_disp = in::rule_key("ornith-1.5-35b-a3b", nullptr, false, disp);
    const in::RuleKey k_head = in::rule_key("ornith-1.5-35b-a3b", nullptr, false, head);
    EXPECT(k_disp != k_head);
    in::CardTerms prio = head;
    prio.limits.priority = tona::backend::Priority::Work;
    EXPECT(in::rule_key("ornith-1.5-35b-a3b", nullptr, false, head) !=
           in::rule_key("ornith-1.5-35b-a3b", nullptr, false, prio));
    set_env("TONA_VRAM_RESERVE_MB", "2048");
    EXPECT(in::rule_key("ornith-1.5-35b-a3b", nullptr, false, head) != k_head);
    unset_env("TONA_VRAM_RESERVE_MB");
}

void test_metal_copies_split_notes_and_lone_cost_guard() {
    EXPECT(in::kv_full_copies("metal", "ministral-3-14b", 2) == 2);
    EXPECT(in::kv_full_copies("metal", "inkling-2-mini-iq3_s", 2) == 2);
    EXPECT(in::kv_full_copies("hip", "ministral-3-14b", 2) == 1);
    // Placement::Split (CUDA Ornith with 2 agents) must emit context notes instead of returning empty.
    in::Settings s = card("cuda", 16.0);
    s.model = "ornith-1.5-35b-a3b", s.drafter = "none", s.seqs = 2, s.ram_gb = 58.0;
    s.ctx = in::plan_kv_context("cuda", s);
    EXPECT(in::kv_expected_ctx("cuda", s) <= s.ctx);
    EXPECT(!in::kv_context_notes("cuda", s).empty());
    // Infeasible lone start returns nullopt instead of pricing slots == 0.
    tona::backend::CacheChoiceInput c;
    c.limits.max_ctx = 65536, c.limits.free_vram = 16ull << 30, c.limits.seqs = 2;
    c.price = {[](int) { return 10.0; }, 1e-4};
    c.plan = [](const tona::backend::RuleLimits& lim, int64_t hot, bool) {
        return tona::backend::CachePlanView{true, lim.max_ctx, lim.seqs > 1 ? 0 : 10, hot, false};
    };
    tona::cuda::OffloadLimits lim;
    lim.max_ctx = 65536, lim.seqs = 2;
    EXPECT(!in::lone_cost_of({c, false, &lim}, {c, false, &lim}, 2, 65536).has_value());
    // kv_card_context accepts explicit backend ("cuda" vs "hip").
    EXPECT(in::kv_card_context("inkling-2-mini-iq3_s", "none", 16, 32, "cuda") >= in::kContextUseful);
}

}  // namespace

int main() {
    return run("engine_memory", [] {
        test_a_changed_setting_gives_the_fresh_answer();
        test_a_changed_variable_gives_the_fresh_answer();
        test_the_priority_of_the_settings_reaches_the_reserves();
        test_rule_key_and_watchdog_reserve();
        test_metal_copies_split_notes_and_lone_cost_guard();
    });
}
