// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The agents the installer offers are the conversations the engine runs, for every model and platform (#1638). The
// engine side is core/memory/kv_rows.h: each one-slot backend asserts its row at compile time (kvrows::engine_slots),
// so a row that promises slots no backend has cannot build. Here the installer side follows the same rows: the count it
// offers, the graphics memory it budgets for extra slots, and the drafter case.
#include <string>

#include "core/context_plan.h"
#include "core/memory/kv_rows.h"
#include "core/model_memory.h"
#include "core/module.h"
#include "core/setup/kv_plan.h"
#include "testing/test_support.h"

namespace in = tona::install;
namespace kv = tona::kvrows;
using namespace tona::test;

namespace {

const char* backend_name(kv::Backend b) {
    return b == kv::Backend::Hip ? "hip" : b == kv::Backend::Cuda ? "cuda" : "metal";
}

// Every model of the table on every backend: the installer offers what the row says, and a model with one slot on a
// card budgets no graphics memory for more
void test_offer_follows_the_rows() {
    for (const kv::Model& m : kv::kModels)
        for (kv::Backend b : {kv::Backend::Hip, kv::Backend::Cuda, kv::Backend::Metal}) {
            const std::string id(m.id), name = backend_name(b);
            EXPECT(in::kv_max_agents(name, id) == kv::engine_slots(m.id, b));
            if (b == kv::Backend::Metal || kv::engine_slots(m.id, b) > 1) continue;
            EXPECT(in::model_memory_of(id).vram_seq_gb == 0.0);
        }
}

// The one table that says Inkling on Metal runs one conversation with its drafter: the installer cuts the agents to it
// where a drafter is on, and offers all of them without
void test_drafter_case() {
    EXPECT(kv::engine_slots("inkling-2-mini-iq3_s", kv::Backend::Metal) == in::kMaxAgents);
    EXPECT(kv::engine_slots("inkling-2-mini-iq3_s", kv::Backend::Metal, true) == 1);
    in::Settings s;
    s.model = "inkling-2-mini-iq3_s", s.drafter = "dflash", s.seqs = 3;
    in::apply_limits(&in::metal_apple_module(), s);
    EXPECT(s.seqs == 1);
    s.drafter = "none", s.seqs = 3;
    in::apply_limits(&in::metal_apple_module(), s);
    EXPECT(s.seqs == 3);
}

}  // namespace

int main() {
    return guard("agents_match_engine", [&] {
        return run("agents_match_engine", [&] {
            test_offer_follows_the_rows();
            test_drafter_case();
        });
    });
}
