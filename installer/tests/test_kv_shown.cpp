// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The context the setup shows for an automatic setting (core/setup/kv_plan.cpp kv_shown_ctx), and the CUDA work buffers
// the planner counts (models/inkling/vram_geometry.h cuda_work_bytes) against the sizes the 16 GB card allocated.
#include <cmath>
#include <string>

#include "core/flow.h"
#include "core/module.h"
#include "core/setup/inkling_geometry.h"
#include "core/setup/kv_plan.h"
#include "models/context_floors.h"
#include "models/inkling/vram_constants.h"
#include "models/inkling/vram_geometry.h"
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

int main() {
    return tona::test::guard("kv_shown", [&] {
        return run("kv_shown", [&] {
            test_shown_context_never_above_the_engine();
            test_cuda_work_bytes_against_the_card();
        });
    });
}
