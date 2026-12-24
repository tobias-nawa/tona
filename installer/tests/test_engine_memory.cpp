// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The remembered answer of the engine's plan (core/setup/engine_memory.h) equals a fresh one after the setup changes a
// setting the plan reads, or the environment changes one of the variables the plan reads. The list of variables was
// found by logging getenv over the plan of every backend and model; a variable the plan starts to read and the list
// lacks shows here only if this test sets it, so a new read of the environment goes into kEngineEnv and into this loop.
#include <string>
#include <vector>

#include "core/setup/engine_memory.h"
#include "core/setup/kv_plan.h"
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

}  // namespace

int main() {
    return run("engine_memory", [] {
        test_a_changed_setting_gives_the_fresh_answer();
        test_a_changed_variable_gives_the_fresh_answer();
        test_the_priority_of_the_settings_reaches_the_reserves();
    });
}
