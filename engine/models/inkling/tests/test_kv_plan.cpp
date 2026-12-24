// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The context planner of Inkling 2 Mini (vram_plan.h) with the row of each KV format (kv_format.h): the same card
// holds 1.78 times the positions with int8 rows, the experts in VRAM stay the same, and nothing exceeds the budget.
// Cards of 8, 12, 16 and 24 GB, wanted context 262,144.
#include <cmath>
#include <cstdint>

#include "models/inkling/host_read_price.h"
#include "models/inkling/kv_format.h"
#include "models/inkling/vram_geometry.h"
#include "models/inkling/vram_plan.h"
#include "testing/test_support.h"

namespace {

using namespace tona::inkling;

tona::Inkling2Hparams real_shape() {
    tona::Inkling2Hparams h;
    h.n_layer = 24, h.n_head = 24, h.n_head_kv = 8, h.head_dim = 128;
    h.loop_start = 6, h.loop_end = 18, h.loop_count = 3;
    h.local.assign(24, true);
    for (uint32_t l : {2u, 8u, 14u, 22u}) h.local[l] = false;  // 2 in the prelude and coda, 2 in the core
    return h;
}

// Geometry of the IQ3_S file as in the planner tests of the backends: 1.5 GB dense, 9.5 GB experts, 0.75 GB buffers
// The price of experts in host RAM on a card of 315 GB/s whose link reads 55 GB/s (the HIP card of the measurements);
// the table of the picks (cold_share) is read when this is called
void price(VramBudget& b) {
    HostReadShape s;
    s.n_layer = b.n_layer, s.loop_start = b.loop_start, s.loop_end = b.loop_end, s.loop_count = 3;
    s.n_expert = b.n_expert, s.n_used = 8, s.dense_bytes = b.non_expert_weights;
    s.layer_expert_bytes.assign((size_t)b.n_layer, b.expert_weights / b.n_layer);
    b.layer_expert_bytes = s.layer_expert_bytes;
    b.decode_loss = make_decode_loss(std::move(s), 315e9, 55e9, b.cold_share);
}

VramBudget budget(double card_gb, KvFormat f) {
    VramBudget b;
    b.free_vram = (int64_t)(card_gb * 1e9) - (int64_t)(0.5e9);  // a desktop holds some of the card
    b.reserve = (int64_t)1.0e9;
    b.non_expert_weights = (int64_t)1.5e9;
    b.expert_weights = (int64_t)9.5e9;
    b.fixed_buffers = (int64_t)0.75e9;
    b.drafter_bytes = (int64_t)0.55e9;
    b.bytes_per_pos = kv_bytes_per_position(real_shape(), f);
    b.wanted_ctx = 262144;
    b.n_expert = 128;
    b.free_host_ram = 40ll << 30;
    price(b);
    return b;
}

void test_cards() {
    for (double gb : {8.0, 12.0, 16.0, 24.0}) {
        const VramBudget bf = budget(gb, KvFormat::F16), bi = budget(gb, KvFormat::Int8);
        const VramPlan pf = plan_vram(bf), pi = plan_vram(bi);
        EXPECT(pi.max_ctx >= pf.max_ctx);
        EXPECT(pi.vram_experts == pf.vram_experts || pi.vram_experts_per_layer >= pf.vram_experts_per_layer);
        // Inside the budget: experts in VRAM plus the KV rows of the planned context
        const int64_t base = bi.non_expert_weights + bi.fixed_buffers + bi.drafter_bytes;
        EXPECT((int64_t)pi.vram_expert_bytes + pi.max_ctx * bi.bytes_per_pos + base <= bi.free_vram - bi.reserve);
        EXPECT(pi.max_ctx >= kSmallestOfferedCtx &&
               pf.max_ctx >= kSmallestOfferedCtx);  // the smallest step comes first
        if (pf.max_ctx > kSmallestOfferedCtx &&
            pf.max_ctx < 262144) {  // limited by the KV share: 32,768 / 18,432 = 1.778
            const double ratio = (double)pi.max_ctx / (double)pf.max_ctx;
            EXPECT(ratio > 1.77 && ratio < 1.79);
            EXPECT(pi.vram_experts == pf.vram_experts);  // the KV share in bytes is unchanged
        } else if (pf.max_ctx == 262144) {
            EXPECT(pi.max_ctx == 262144);
        } else {  // F16 sits on the floor: int8 gives the same context and keeps at least as many experts in VRAM
            EXPECT(pi.vram_experts_per_layer >= pf.vram_experts_per_layer);
        }
    }
}

// The card of the issue: the context of 92,901 positions in F16 becomes about 165,000 in int8
void test_16gb_issue() {
    VramBudget b = budget(16.0, KvFormat::F16);
    // The share the planner gives the KV on that card: avail / 4 bytes, as in plan_offload
    const int64_t avail = (b.free_vram - b.reserve) - (b.non_expert_weights + b.fixed_buffers + b.drafter_bytes);
    const int64_t kv_share = avail / 4;
    const int64_t f16_ctx = kv_share / 32768, i8_ctx = kv_share / 18432;
    EXPECT(i8_ctx * 32768 > f16_ctx * 18432 * 1.77);
    VramBudget bi = budget(16.0, KvFormat::Int8);
    EXPECT(plan_vram(bi).max_ctx == std::min<int64_t>(262144, i8_ctx) || plan_vram(bi).max_ctx > plan_vram(b).max_ctx);
}

// The drafter's cache grows with the context. A 12 GiB card plans fewer positions than asked for (about 156,000 of
// 262,144 at the geometry of the IQ3_S file with int4 rows); charging the drafter's cache for the asked context instead
// of the planned one takes about 0.43 GB from the experts
void test_drafter_charged_per_planned_position() {
    const int64_t gib = 1ll << 30, weights = 469395584, nkv = 8, key = 128, window = 1024, block = 8;
    BufferShape shape{2304, 24, 8, 128, 1152, 64, 8, 4, 1024, 201024, 48, 8};
    VramBudget b;
    b.free_vram = 11 * gib + gib * 7 / 10, b.reserve = gib + 256 * (1ll << 20);
    b.non_expert_weights = 963655680, b.expert_weights = 9523298304;
    b.fixed_buffers = hip_fixed_buffer_bytes(shape, 1024);
    b.bytes_per_pos = 10240;
    b.wanted_ctx = 262144, b.n_expert = 128, b.free_host_ram = 40 * gib;
    const int64_t drafter_fixed = dspark_fixed_bytes(weights, nkv, key, window, block);
    const int64_t drafter_row = dspark_bytes_per_position(nkv, key);
    EXPECT(drafter_row == 4096);
    EXPECT(dspark_estimate_bytes(weights, nkv, key, window, block, 1000) == drafter_fixed + 1000 * drafter_row);

    VramBudget asked = b;  // before: the cache of the asked context sits in the fixed bytes
    asked.drafter_bytes = dspark_estimate_bytes(weights, nkv, key, window, block, b.wanted_ctx);
    VramBudget planned = b;  // now: per position, next to the main rows
    planned.drafter_bytes = drafter_fixed, planned.bytes_per_pos += drafter_row;
    const VramPlan pa = plan_vram(asked), pp = plan_vram(planned);
    EXPECT(pa.max_ctx < b.wanted_ctx && pp.max_ctx < b.wanted_ctx);  // the card cannot hold the asked context
    EXPECT(pp.vram_expert_bytes > pa.vram_expert_bytes);
    EXPECT(pp.vram_experts_per_layer >= pa.vram_experts_per_layer + 4);
    // What the plan charges is what the backend allocates: fixed part, the rows and the drafter's cache of the planned
    // context
    const int64_t used = (int64_t)pp.vram_expert_bytes + b.non_expert_weights + b.fixed_buffers + drafter_fixed +
                         pp.max_ctx * (10240 + drafter_row);
    EXPECT(used <= b.free_vram - b.reserve);
}

// The context of "auto" over card sizes from 6 to 32 GB in 1 GB steps: never less when the card grows, never more than
// asked, never below the smallest offered context when the dense weights fit, and a context set by hand wins.
void test_default_context_over_cards() {
    int64_t last = 0;
    for (int gb = 6; gb <= 32; gb++) {
        VramBudget b = budget(gb, KvFormat::Int4);
        b.auto_ctx = true;
        const int64_t d = plan_default_context(b);
        EXPECT(d >= last);
        EXPECT(d <= b.wanted_ctx);
        last = d;
        const VramPlan pa = plan_vram(b);
        // the formula gives the context (the card may hold less after the dense weights), the experts take the rest
        EXPECT(pa.max_ctx >= std::min(d, kSmallestOfferedCtx) && pa.max_ctx <= d);
        EXPECT((int64_t)pa.vram_expert_bytes + pa.max_ctx * b.bytes_per_pos + b.non_expert_weights + b.fixed_buffers +
                   b.drafter_bytes <=
               b.free_vram - b.reserve);
        // by hand the request wins as far as the cards allows, whatever the loss share says
        VramBudget hand = b;
        hand.auto_ctx = false;
        hand.loss_share = 0.0;
        EXPECT(plan_vram(hand).max_ctx == plan_vram(budget(gb, KvFormat::Int4)).max_ctx);
        // a share of 0 loss keeps all experts resident as long as they fit beside the smallest context
        VramBudget none = b;
        none.loss_share = 0.0;
        EXPECT(plan_default_context(none) <= d);
    }
    VramBudget big = budget(32, KvFormat::Int4);
    big.auto_ctx = true;
    EXPECT(plan_vram(big).max_ctx == big.wanted_ctx);
    VramBudget small_wanted = budget(16, KvFormat::Int4);
    small_wanted.auto_ctx = true;
    small_wanted.wanted_ctx = 65536;
    EXPECT(plan_vram(small_wanted).max_ctx <= 65536);
}

// Skewed picks (a small share of the picks on the coldest experts) give the automatic context more room
void test_skewed_picks() {
    VramBudget b = budget(12, KvFormat::Int4);
    b.auto_ctx = true;
    const int64_t uniform = plan_default_context(b);
    b.cold_share.assign(129, 0.0);
    for (int n = 1; n <= 128; n++) b.cold_share[(size_t)n] = std::pow((double)n / 128.0, 2.0);
    price(b);
    EXPECT(plan_default_context(b) >= uniform);
    // skewed picks keep the context monotone in the card, also where experts are missing already at the floor
    int64_t last = 0;
    for (int half_gb = 12; half_gb <= 64; ++half_gb) {
        const double gb = half_gb * 0.5;
        VramBudget c = budget(gb, KvFormat::Int4);
        c.auto_ctx = true;
        c.cold_share = b.cold_share;
        price(c);
        const int64_t ctx = plan_default_context(c);
        EXPECT(ctx >= last);
        last = ctx;
    }
}

}  // namespace

int main() {
    return tona::test::guard("kv_plan", [] {
        test_cards();
        test_16gb_issue();
        test_drafter_charged_per_planned_position();
        test_default_context_over_cards();
        test_skewed_picks();
        return tona::test::finish("kv_plan");
    });
}
