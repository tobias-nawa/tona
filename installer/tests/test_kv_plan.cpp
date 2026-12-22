// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The automatic context and the agents of the setup (core/setup/kv_plan.cpp) over every model with a KV row, HIP, CUDA
// and the Mac's rows, cards of 8 to 32 GB, RAM of 16 to 64 GB and one to four agents. Properties, not numbers: the plan
// fits the card, leaves the experts the slots the engine needs, never shrinks when memory grows or agents leave, and
// starts (the same arithmetic as the engine for the dense weights and the cache: backends/cuda/plan.h
// plan_offload_vram, models/inkling/vram_plan.h; the engine side of that comparison is
// engine/backends/cuda/tests/test_setup_plan_matrix.cpp).
#include <cmath>
#include <string>
#include <vector>

#include "core/catalog.h"
#include "core/context_plan.h"
#include "core/flow.h"
#include "core/memory/kv_rows.h"
#include "core/model_memory.h"
#include "core/setup/kv_plan.h"
#include "testing/test_support.h"

namespace in = tona::install;
namespace kv = tona::kvrows;
using namespace tona::test;

namespace {

constexpr double GB = 1e9;
constexpr double kGiB = 1.073741824;

in::Settings settings(const std::string& backend, const std::string& model, double card_gb, double ram_gb, int seqs) {
    in::Settings s;
    s.backend = backend, s.model = model;
    // as the modules recommend: the card's memory less 1 GB (the cap total - 1.0)
    s.vram_gb = std::floor((card_gb * kGiB - 1.0) * 10) / 10;
    s.ram_gb = ram_gb - 6;
    s.seqs = seqs;
    s.drafter = in::default_drafter(model, s);
    return s;
}

// Graphics memory the engine has left for experts after the dense weights, the conversations' state and their cache
double expert_room_gb(const in::Settings& s) {
    const in::ModelMemoryProfile& mem = in::model_memory_of(s.model);
    const double kv = s.seqs * s.ctx * in::kv_bytes_per_pos(s.backend, s.model, s.drafter) / GB;
    return s.vram_gb - mem.vram_base_gb - (s.seqs - 1) * mem.vram_seq_gb - kv;
}

bool in_vram(const std::string& backend, const std::string& model) {
    const kv::BackendRow& r =
        kv::row_for(kv::model_of(model), backend == "cuda" ? kv::Backend::Cuda : kv::Backend::Hip);
    return r.placement == kv::Placement::Vram;
}

bool plan_in_steps(int ctx) {
    for (int c : in::context_steps())
        if (c == ctx) return true;
    return ctx >= 4096 && ctx <= in::kContextFloor;
}

void test_plan_fits_and_leaves_the_experts_their_slots() {
    for (const kv::Model& m : kv::kModels) {
        const std::string model(m.id);
        const in::ModelMemoryProfile& mem = in::model_memory_of(model);
        for (const char* backend : {"hip", "cuda"})
            for (double card : {8.0, 12.0, 16.0, 24.0, 32.0})
                for (double ram : {16.0, 32.0, 64.0})
                    for (int want = 1; want <= 4; want++) {
                        in::Settings s = settings(backend, model, card, ram, want);
                        s.seqs = in::fit_agents(backend, s, want);
                        s.ctx = in::plan_kv_context(backend, s);
                        EXPECT(s.seqs >= 1 && s.seqs <= std::min(want, in::kv_max_agents(backend, model)));
                        EXPECT(plan_in_steps(s.ctx));
                        const bool capable = s.vram_gb >= mem.vram_min_gb(1) + 0.5;
                        if (!in_vram(backend, model) || !capable) continue;
                        // the engine starts: the dense weights and the cache fit, the experts keep their minimum
                        EXPECT(expert_room_gb(s) >= mem.min_slots * mem.vram_slot_gb - 1e-9);
                        // a recommended context is the floor or more whenever the card can hold it for one agent
                        if (s.seqs == 1 && s.vram_gb - mem.vram_min_gb(1) >= 0.5) EXPECT(s.ctx >= 4096);
                    }
    }
}

void test_plan_is_monotonic() {
    for (const kv::Model& m : kv::kModels) {
        const std::string model(m.id);
        for (const char* backend : {"hip", "cuda"}) {
            int prev_card = 0;
            for (double card : {8.0, 12.0, 16.0, 24.0, 32.0}) {
                in::Settings s = settings(backend, model, card, 64, 1);
                s.ctx = in::plan_kv_context(backend, s);
                EXPECT(s.ctx >= prev_card);
                prev_card = s.ctx;
            }
            int prev_ram = 0;
            for (double ram : {16.0, 32.0, 64.0, 128.0}) {
                in::Settings s = settings(backend, model, 16, ram, 1);
                s.ctx = in::plan_kv_context(backend, s);
                EXPECT(s.ctx >= prev_ram);
                prev_ram = s.ctx;
            }
            int prev_agents = 1 << 30;
            for (int n = 1; n <= 4; n++) {
                in::Settings s = settings(backend, model, 16, 64, n);
                s.seqs = std::min(n, in::kv_max_agents(backend, model));
                s.ctx = in::plan_kv_context(backend, s);
                EXPECT(s.ctx <= prev_agents);
                prev_agents = s.ctx;
            }
        }
    }
}

// The cases of #1638 point 1: a 12 GB card with 64 GB RAM must not get 256K and two agents for Ornith, and the agents
// of Inkling and Ministral are one.
void test_the_cases_of_the_audit() {
    in::Settings s = settings("cuda", "ornith-1.5-35b-a3b", 12, 64, 2);
    s.seqs = in::fit_agents("cuda", s, 2);
    s.ctx = in::plan_kv_context("cuda", s);
    EXPECT(s.ctx < 262144);
    EXPECT(expert_room_gb(s) >= 8 * 0.068);
    for (const char* backend : {"hip", "cuda"})
        for (const char* model : {"inkling-2-mini-iq3_s", "ministral-3-14b"})
            EXPECT(in::kv_max_agents(backend, model) == 1);
    EXPECT(in::kv_max_agents("metal", "inkling-2-mini-iq3_s") == in::kMaxAgents);
    EXPECT(in::kv_max_agents("metal", "ministral-3-14b") == in::kMaxAgents);
    // Ornith keeps its cache in RAM on HIP: the card does not limit the context there
    in::Settings hip = settings("hip", "ornith-1.5-35b-a3b", 8, 64, 1);
    EXPECT(in::plan_kv_context("hip", hip) == 262144);
}

// A row is the one number the setup and the engine tests read: the F16 and int8 rows of the Ornith family
void test_rows_follow_the_layouts() {
    EXPECT(kv::model_of("ornith-1.5-35b-a3b").cuda.pos_bytes == 20480);
    EXPECT(kv::model_of("ornith-1.5-35b-a3b").hip.pos_bytes == 11520);
    EXPECT(kv::model_of("coder-iq1_m").cuda.pos_bytes == 24576 && kv::model_of("coder-iq1_m").hip.pos_bytes == 13824);
    EXPECT(kv::model_of("nemotron-bolt-74b-a9b-24gb").hip.pos_bytes == 4608);
    EXPECT(kv::model_of("nemotron-bolt-74b-a9b-24gb").cuda.pos_bytes == 8192);
    EXPECT(kv::model_of("inkling-2-mini-iq3_s").cuda.pos_bytes == 32768);
    EXPECT(kv::model_of("ministral-3-14b").hip.pos_bytes == 163840);
}

}  // namespace

int main() {
    return tona::test::guard("kv_plan", [&] {
        return run("kv_plan", [&] {
            test_rows_follow_the_layouts();
            test_the_cases_of_the_audit();
            test_plan_fits_and_leaves_the_experts_their_slots();
            test_plan_is_monotonic();
        });
    });
}
