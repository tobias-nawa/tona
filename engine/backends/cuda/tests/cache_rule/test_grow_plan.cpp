// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// core/memory/grow_plan.h with the real planners of Ornith, Coder (qwen4exp) and Bolt (nemotron_h) on 8, 12, 16 and
// 24 GB cards: the start the cache rule gives today beside the start of a pool where the chat holds the cells it uses.
// Prints the table that docs/backends/cuda.md carries. The files come from TONA_TEST_CODER_GGUF and
// TONA_TEST_BOLT_GGUF; Ornith needs none. A case without its file prints that it did not run.
#include <cstdio>
#include <cstdlib>

#include "backends/cuda/cache_rule/ornith_cache.h"
#include "backends/cuda/cache_rule/ornith_price.h"
#include "backends/cuda/models/nemotron_h/nh_cache.h"
#include "backends/cuda/models/qwen4exp/q4_cache.h"
#include "core/memory/grow_plan.h"
#include "core/memory/start_terms.h"
#include "core/setup/ornith_geometry.h"
#include "models/nemotron_h/nemotron_h_moe.h"
#include "models/qwen35moe/drafter_gain_data.h"
#include "models/qwen35moe/miss_curve_data.h"
#include "models/qwen4exp/model_data.h"
#include "models/qwen4exp/qwen4exp.h"
#include "testing/test_support.h"

namespace {

using namespace tona::cuda;
namespace bk = tona::backend;
constexpr int64_t kMiB = 1 << 20;
constexpr int64_t kAsked = 262144;
constexpr int kCards[] = {8192, 12288, 16384, 24576};

OffloadLimits limits_of(int card_mib) {
    OffloadLimits lim;
    lim.max_ctx = kAsked, lim.seqs = 1, lim.enable_mtp = true;
    const size_t total = static_cast<size_t>(card_mib) * kMiB;
    lim.free_vram = total - static_cast<size_t>(bk::kCudaContextBytes);
    lim.reserve_vram = cuda_startup_reserve_bytes(lim.free_vram, total, false, false);
    lim.free_ram_bytes = size_t{48} << 30, lim.total_ram_bytes = size_t{64} << 30;
    return lim;
}

// One row: the start of today's rule and the start of the pool, both priced for a chat inside the first step of the
// cache (no cell is cold there) and for one that fills the context
void row(const char* model, int card, const CacheChoiceInput& in, int min_slots) {
    const bk::CacheModel m = bk::detail::cache_model(in);
    bk::CacheRule rule = bk::detail::cache_rule();
    bk::GrowRule gr;
    gr.min_slots = min_slots;
    rule.base_ctx = gr.first_step;
    const bk::CachePlacement old =
        in.price_without_head ? bk::choose_head_placement(in).placement : choose_placement(in);
    const bk::CachePlacement old_first =
        old.slots > 0 ? bk::detail::price_of(rule, m.price, old.ctx, old.hot, old.slots) : old;
    const bk::GrowPlan g = bk::grow_plan(m, gr, kAsked);
    std::printf("| %-6s | %2d GB | %7lld | %3d | %5.2f | %6.2f | %7lld | %3d | %3d | %5.2f | %6.2f |\n", model,
                card / 1024, static_cast<long long>(old.ctx), old.slots, old_first.short_ms, old.full_ms,
                static_cast<long long>(g.ctx), g.slots_first, g.slots_full, g.first_ms, g.full_ms);
    EXPECT(g.ctx >= old.ctx);                                 // a pool never gives less context
    EXPECT(g.first_ms <= old_first.short_ms * (1.0 + 1e-9));  // nor a slower short chat
    EXPECT(g.slots_full >= min_slots || g.ctx == 0);
}

void table_header() {
    std::puts(
        "| model | card | old ctx | old slots | old first ms | old full ms | new ctx | slots first | slots full | "
        "first ms | full ms |");
    std::puts("|---|---|---|---|---|---|---|---|---|---|---|");
}

void ornith() {
    const tona::WeightPlan wp = tona::install::ornith_weights();
    const tona::Qwen35Hparams hp = tona::install::ornith_hparams();
    const SeqLayout sl = compute_seq_layout(hp, true);
    for (const int card : kCards) {
        OrnithCacheInput i;
        i.weights = &wp, i.hp = &hp, i.layout = &sl;
        i.limits = limits_of(card);
        i.step = ornith_step_shape(wp, hp, sl.kv_row(), 448e9, 12.8e9, 14e9);
        i.curve = tona::qwen35moe::kOrnithMissCurve;
        row("Ornith", card, ornith_head_choice(i), static_cast<int>(hp.n_expert_used));
    }
}

void coder(const char* path) {
    const tona::Qwen4ExpModel m(path);
    const tona::Q4ModelData* data = tona::q4_model_data(m.hp());
    const tona::WeightPlan wp = m.plan();
    const Q4SeqLayout sl = compute_q4_seq_layout(m.hp(), true);
    for (const int card : kCards) {
        Q4CacheInput i;
        i.weights = &wp, i.hp = &m.hp(), i.layout = &sl;
        i.shape = {size_t{1}, 0, sl.kv_row(), sl.kv_row(), 0, static_cast<int>(m.hp().n_expert_used)};
        i.limits = limits_of(card);
        i.limits.enable_mtp = false;
        i.step = bk::moe_step_shape(wp, static_cast<int>(m.hp().n_expert), sl.kv_row(), 448e9, 12.8e9, 14e9);
        i.curve = data != nullptr ? *data->miss : tona::MissCurve{{static_cast<int>(m.hp().n_expert) / 4, 0.40}};
        row("Coder", card, q4_choice(i), static_cast<int>(m.hp().n_expert_used));
    }
}

void bolt(const char* path) {
    const tona::NemotronHMoeModel m(path);
    const tona::WeightPlan wp = m.plan();
    const NhSeqLayout sl = compute_nh_seq_layout(m.hp(), m.layers(), true);
    int used = 0;
    for (const auto& l : m.layers()) used = std::max<int>(used, static_cast<int>(l.n_used));
    for (const int card : kCards) {
        NhCacheInput i;
        i.weights = &wp, i.hp = &m.hp(), i.layers = &m.layers(), i.layout = &sl;
        i.shape = {size_t{1}, 0, sl.kv_row_bytes, sl.kv_row_bytes, 0, used};
        i.limits = limits_of(card);
        i.limits.enable_mtp = false;
        i.step = bk::moe_step_shape(wp, static_cast<int>(m.hp().n_expert_max), sl.kv_row_bytes, 448e9, 12.8e9, 14e9);
        i.curve = tona::MissCurve{{static_cast<int>(m.hp().n_expert_max) / 4, 0.40}};
        row("Bolt", card, nh_choice(i), used);
    }
}

}  // namespace

int main() {
    table_header();
    ornith();
    if (const char* p = std::getenv("TONA_TEST_CODER_GGUF"))
        coder(p);
    else
        std::puts("coder: TONA_TEST_CODER_GGUF not set, case not run");
    if (const char* p = std::getenv("TONA_TEST_BOLT_GGUF"))
        bolt(p);
    else
        std::puts("bolt: TONA_TEST_BOLT_GGUF not set, case not run");
    return tona::test::finish("grow_plan");
}
