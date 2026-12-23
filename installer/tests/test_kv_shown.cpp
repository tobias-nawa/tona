// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The context the setup shows for an automatic setting (core/setup/kv_plan.cpp kv_shown_ctx), and the CUDA work buffers
// the planner counts (models/inkling/vram_geometry.h cuda_work_bytes) against the sizes the 16 GB card allocated.
#include <cmath>
#include <string>
#include <vector>

#include "core/experts/inkling_mini_profile.h"
#include "core/experts/pick_order.h"
#include "core/flow.h"
#include "core/module.h"
#include "core/setup/inkling_geometry.h"
#include "core/setup/kv_plan.h"
#include "models/context_floors.h"
#include "models/inkling/vram_constants.h"
#include "models/inkling/vram_geometry.h"
#include "models/inkling/vram_plan.h"
#include "testing/test_support.h"

namespace in = tona::install;
using namespace tona::test;

namespace {

// The shown context of an automatic setting is the engine's value rounded down to a step; the engine's plan for the
// shown value is at least the shown value; a number of the user's own is shown unchanged. 8, 12, 16 and 24 GB cards,
// both KV formats (int8 and int4 rows), both backends.
void test_shown_context_never_above_the_engine() {
    const std::string kInkling = "inkling-2-mini-iq3_s";
    const int step = static_cast<int>(tona::kContextDisplayStep);
    for (const char* backend : {"hip", "cuda"})
        for (const double card : {8.0, 12.0, 16.0, 24.0})
            for (const int64_t row : {18432, 10240}) {
                in::Settings s;
                s.backend = backend, s.model = kInkling, s.seqs = 1, s.ram_gb = 58, s.ctx_auto = true;
                s.drafter = in::default_drafter(s.model, s);
                s.vram_total_gb = card * 1.073741824, s.vram_used_gb = 1.2;
                s.vram_gb = std::floor((s.vram_total_gb - s.vram_used_gb) * 10) / 10;
                const int engine = static_cast<int>(in::kv_engine_ctx(backend, s, 262144, row));
                const int shown = in::kv_shown_ctx(s, engine);
                if (engine < step) continue;
                EXPECT(shown % step == 0 && shown <= engine && shown > engine - step);
                EXPECT(in::kv_engine_ctx(backend, s, shown, row) >= shown);
                s.ctx_auto = false;
                EXPECT(in::kv_shown_ctx(s, engine) == engine);
            }
}

// Inkling int8 with the drafter on the 16 GB card, work buffers at a pass of 512, 1,024 and 2,048 tokens: 231, 450 and
// 887 MiB, each the sum of the buffers the load listed
void test_cuda_work_bytes_against_the_card() {
    const in::InklingFiles& f = in::kInklingFiles;
    EXPECT(f.drafter_targets == tona::inkling::kDsparkTargets);
    const struct {
        int pass;
        double mib;
    } measured[] = {{512, 231}, {1024, 450}, {2048, 887}};
    for (const auto& m : measured) {
        const double mib = static_cast<double>(tona::inkling::cuda_work_bytes(f.shape, m.pass, 4)) / (1 << 20);
        EXPECT(std::abs(mib / m.mib - 1.0) < 0.01);
    }
}

}  // namespace

// The setup counts the whole runtime figure in the card it plans with; the engine measures the card after its probe (so
// the probe's part is gone from the free memory) and counts the late part itself. Both ways plan the same positions on
// 8, 12, 16 and 24 GB cards, with the share of picks of the profile that ships with the model.
void test_runtime_split_between_setup_and_engine() {
    const in::InklingFiles& f = in::kInklingFiles;
    const std::vector<double> cold =
        tona::backend::default_pick_order(tona::backend::inkling_mini_profile().key,
                                          tona::backend::inkling_mini_profile(), [](const std::string&) {})
            .cold_share;
    EXPECT(cold.size() == static_cast<size_t>(f.n_expert) + 1);
    const int64_t probe = tona::inkling::kHipRuntimeBytes - tona::inkling::kHipLateRuntimeBytes;
    for (const double card_gib : {8.0, 12.0, 16.0, 24.0}) {
        tona::inkling::VramBudget b;
        b.reserve = 1 << 30, b.non_expert_weights = f.dense_bytes, b.n_expert = f.n_expert, b.n_layer = f.n_layer;
        for (const int64_t e : f.layer_expert_bytes) b.expert_weights += e;
        b.layer_expert_bytes.assign(f.layer_expert_bytes.begin(), f.layer_expert_bytes.end());
        b.loop_start = f.loop_start, b.loop_end = f.loop_end, b.fixed_buffers = 1 << 30;
        b.bytes_per_pos = b.cap_bytes_per_pos = 10240, b.wanted_ctx = 262144, b.free_host_ram = 64ll << 30;
        b.auto_ctx = true, b.cold_share = cold;
        const int64_t card = static_cast<int64_t>(card_gib * (1 << 30));
        tona::inkling::VramBudget setup = b, engine = b;
        setup.free_vram = card, setup.runtime_bytes = tona::inkling::kHipRuntimeBytes;
        engine.free_vram = card - probe, engine.runtime_bytes = tona::inkling::kHipLateRuntimeBytes;
        EXPECT(tona::inkling::plan_vram(setup).max_ctx == tona::inkling::plan_vram(engine).max_ctx);
        EXPECT(tona::inkling::plan_vram(setup).max_ctx >= 2048);
    }
}

int main() {
    return tona::test::guard("kv_shown", [&] {
        return run("kv_shown", [&] {
            test_shown_context_never_above_the_engine();
            test_cuda_work_bytes_against_the_card();
            test_runtime_split_between_setup_and_engine();
        });
    });
}
