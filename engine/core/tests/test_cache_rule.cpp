// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// core/memory/cache_rule.h: the context and the placement of the KV cells by the price of slots and of cold cells
#include <cmath>

#include "core/memory/cache_choice.h"
#include "core/memory/cache_rule.h"
#include "core/memory/moe_price.h"
#include "testing/test_support.h"

namespace {

using namespace tona::backend;
constexpr int64_t kBase = 65536;
constexpr double kShare = 0.029;

// A card whose cache costs 8 slots of 167 per 65,536 cells whole (the 16 GB card, one agent), the slots priced by a
// linear curve; only the logic of the rule is under test, the numbers of the curve come from the card
SlotsFn slots_of(int agents) {
    return [agents](int64_t, int64_t hot) { return 167 - static_cast<int>(int64_t{8} * agents * hot / kBase); };
}
StepPrice price_of(double slot_ms, double cold_ms) {
    return {[slot_ms](int slots) { return 10.0 + slot_ms * (167 - slots); }, cold_ms};
}
const CacheRule kRule{kBase, kShare, 256};
const HotFn kHot = [](int64_t) { return int64_t{128000}; };
const HotFn kHotAtBase = [](int64_t) { return kBase; };

// The step a short chat takes at the base context with the cache whole, and the most it may take at a larger context
double base_limit(const StepPrice& price, const SlotsFn& slots) {
    return price.step_ms(slots(kBase, kBase)) / (1.0 - kShare);
}

void test_whole_when_cold_cells_are_dear() {
    // 0.64 microseconds per cold cell (11,520 B at 18 GB/s): a full chat past the head costs far more than the slots
    const CachePlacement p = choose_cache(kRule, {price_of(0.1, 0.00064), slots_of(1), kHot}, 262144);
    const StepPrice price = price_of(0.1, 0.00064);
    EXPECT(p.whole() && p.ctx > kBase && p.ctx < 262144 && p.short_ms <= base_limit(price, slots_of(1)));
    // the next step up would lose more than the share
    const int64_t next = p.ctx + 256;
    EXPECT(price.step_ms(slots_of(1)(next, next)) > base_limit(price, slots_of(1)));
}

void test_head_when_cold_cells_are_cheap() {
    // a link so fast that the cold cells cost less than the slots: the head carries the full context
    const StepPrice price = price_of(0.1, 1e-7);
    const CachePlacement p = choose_cache(kRule, {price, slots_of(2), kHotAtBase}, 262144);
    EXPECT(p.ctx == 262144 && !p.whole() && p.hot <= kBase);  // a smaller head gives slots back where cells are cheap
    EXPECT(p.short_ms <= base_limit(price, slots_of(2)));
}

void test_cheap_slots_keep_the_asked_context() {
    // slots that cost nothing: the request stays as asked, whole
    const CachePlacement p = choose_cache(kRule, {price_of(0.0, 0.00064), slots_of(1), kHot}, 262144);
    EXPECT(p.ctx == 262144 && p.whole());
}

void test_never_below_the_base() {
    const StepPrice price = price_of(5.0, 0.00064);
    const CachePlacement p = choose_cache(kRule, {price, slots_of(2), kHot}, 262144);
    EXPECT(p.ctx >= kBase && p.short_ms <= base_limit(price, slots_of(2)));
    EXPECT(choose_cache(kRule, {price_of(0.1, 0.00064), slots_of(1), kHot}, 40000).ctx == 40000);
}

void test_shown_never_above_given() {
    for (const int agents : {1, 2}) {
        for (int64_t asked = 65536; asked <= 262144; asked += 32768) {
            const CachePlacement p = choose_cache(kRule, {price_of(0.1, 0.00064), slots_of(agents), kHot}, asked);
            EXPECT(p.ctx <= asked);
        }
    }
}

// A context asked for by number keeps its number; the placement follows the price of the full chat when none is
// admissible
void test_asked_context_is_placed_not_lowered() {
    const StepPrice dear = price_of(0.1, 0.00064);
    const CachePlacement w = place_cache(kRule, {dear, slots_of(1), kHot}, 262144);
    EXPECT(w.ctx == 262144 && w.whole());  // a full chat past the head costs more than the slots
    const StepPrice cheap = price_of(0.1, 1e-7);
    const CachePlacement s = place_cache(kRule, {cheap, slots_of(2), kHotAtBase}, 262144);
    EXPECT(s.ctx == 262144 && !s.whole() && s.hot <= kBase);
    EXPECT(place_cache(kRule, {dear, slots_of(1), kHot}, 100000).ctx == 100000);
}

// Sparse attention reads at most `cap` cells per token from the cold part: a link on which every cold cell is dear
// makes the whole cache the only choice for full attention, and a split cheap enough with the cap
void test_sparse_attention_caps_the_cold_read() {
    StepPrice dear = price_of(0.1, 0.00064);
    const CachePlacement full = choose_cache(kRule, {dear, slots_of(1), kHotAtBase}, 262144);
    EXPECT(full.whole() && full.ctx < 262144);
    dear.cold_cell_cap = 2052;  // idx_top_k + idx_block of the Coder
    const CachePlacement sparse = choose_cache(kRule, {dear, slots_of(1), kHotAtBase}, 262144);
    EXPECT(sparse.ctx == 262144 && sparse.short_ms <= base_limit(dear, slots_of(1)));
    // the cells one token reads never exceed the cap
    EXPECT(sparse.full_ms <= dear.step_ms(sparse.slots) + dear.cold_ms_per_cell * dear.cold_cell_cap + 1e-9);
}

void test_guards_for_zero_rates_and_step() {
    StepShape zero_dev;
    zero_dev.pick_bytes = 1e6, zero_dev.dense_bytes = 1e6, zero_dev.device_bytes_s = 0.0, zero_dev.n_expert = 8;
    const StepPrice sp = step_price(zero_dev, {{1, 0.5}});
    EXPECT(std::isfinite(sp.step_ms(4)) && sp.step_ms(4) > 0.0);
    CacheChoiceInput in;
    in.limits.max_ctx = 65536, in.limits.free_vram = 16ull << 30, in.limits.seqs = 1;
    in.price = sp, in.slot_step_bytes = 0;
    in.plan = [](const RuleLimits& lim, int64_t hot, bool) {
        return CachePlanView{true, lim.max_ctx, 100, hot, false};
    };
    const CachePlacement p = choose_placement(in);
    EXPECT(p.ctx == 65536 && p.slots == 100);
}

}  // namespace

int main() {
    test_guards_for_zero_rates_and_step();
    test_sparse_attention_caps_the_cold_read();
    test_asked_context_is_placed_not_lowered();
    test_whole_when_cold_cells_are_dear();
    test_head_when_cold_cells_are_cheap();
    test_cheap_slots_keep_the_asked_context();
    test_never_below_the_base();
    test_shown_never_above_given();
    return tona::test::finish("cache_rule");
}
