// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// backends/cuda/ornith_cache.h: the cache rule with the engine's planner for the Ornith family, on cards of 8 to 24 GB,
// one and two agents, with a made-up miss curve (the measured one is a property of the model, see models/qwen35moe/
// miss_curve.h)
#include <cstdio>

#include "backends/cuda/ornith_cache.h"
#include "backends/cuda/ornith_price.h"
#include "core/setup/ornith_geometry.h"
#include "models/inkling/host_read_price.h"
#include "testing/test_support.h"

namespace {

using namespace tona::cuda;
namespace in = tona::install;
constexpr int64_t kMiB = 1 << 20;

// Made up: 40 % of the picks miss with 100 slots, none with all 256, a line between (only the logic is under test)
const tona::qwen35moe::MissCurve kCurve{{100, 0.40}, {160, 0.15}};

OrnithCacheInput input_of(const tona::WeightPlan& wp, const tona::Qwen35Hparams& hp, const SeqLayout& sl, int card_mib,
                          int seqs, int64_t ctx) {
    OrnithCacheInput i;
    i.weights = &wp, i.hp = &hp, i.layout = &sl;
    i.limits.max_ctx = ctx, i.limits.seqs = seqs;
    i.limits.free_vram = static_cast<size_t>(card_mib) * kMiB, i.limits.reserve_vram = 512 * kMiB;
    i.limits.free_ram_bytes = size_t{200} << 30, i.limits.total_ram_bytes = size_t{256} << 30;
    i.step.pick_bytes = static_cast<double>(wp.experts_per_token);
    i.step.dense_bytes = static_cast<double>(wp.dense);
    i.step.device_bytes_s = 448e9 * tona::inkling::kDecodeBandwidthShare;
    i.step.host_bytes_s = 10e9 * tona::inkling::kDecodeBandwidthShare;
    i.step.n_expert = static_cast<int>(hp.n_expert);
    i.step.kv_row = static_cast<int64_t>(sl.kv_row());
    i.curve = kCurve;
    return i;
}

void test_shown_never_above_given_and_always_starts() {
    const tona::WeightPlan wp = in::ornith_weights();
    const tona::Qwen35Hparams hp = in::ornith_hparams();
    const SeqLayout sl = compute_seq_layout(hp, true);
    for (const int card : {12000, 15850, 22000}) {
        for (const int seqs : {1, 2}) {
            for (const int64_t asked : {65536, 131072, 262144}) {
                const OrnithCacheInput i = input_of(wp, hp, sl, card, seqs, asked);
                const auto c = ornith_choose(i);
                const auto p = ornith_place(i);
                std::printf(
                    "card %d MiB, %d agent(s), asked %lld: auto %lld (hot %lld, %d slots), by number %lld (hot %lld, "
                    "%d slots)\n",
                    card, seqs, static_cast<long long>(asked), static_cast<long long>(c.ctx),
                    static_cast<long long>(c.hot), c.slots, static_cast<long long>(p.ctx),
                    static_cast<long long>(p.hot), p.slots);
                EXPECT(c.ctx <= asked && c.slots > 0);
                EXPECT(p.ctx == asked && p.slots > 0);
            }
        }
    }
}

}  // namespace

int main() {
    test_shown_never_above_given_and_always_starts();
    return tona::test::finish("ornith_cache");
}
