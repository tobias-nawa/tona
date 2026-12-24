// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The cost of the VRAM planner: the placement of experts (allocate_core_first_bytes) gives what adding one expert at a
// time gives, and one call of the "auto" context stays far below the time a setup can spend on it (the setup calls it
// for every model on every comparison, so a slow call made `tona setup` hang).
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <vector>

#include "models/inkling/host_read_price.h"
#include "models/inkling/vram_plan.h"
#include "testing/test_support.h"

namespace {

using namespace tona::inkling;

// A call must be at least this many times faster than the full search it replaced (reference_context below), timed in
// the same process: a sanitizer or a busy machine slows both alike. Measured plain and under AddressSanitizer: 19 to
// 31 times; the planner before the fix (3 to 11 ms a call) fails this check on all three cards.
constexpr double kMinSpeedup = 5.0;
// A call that takes this long hangs the setup whatever the machine
constexpr double kHangSeconds = 5.0;

// The placement one expert at a time (the rule that fill_group_exact in vram_plan.h gives in fewer steps)
void fill_reference(const std::vector<int>& group, int E, const std::vector<int64_t>& per, int64_t& rem,
                    std::vector<int>& out) {
    for (bool progressed = true; progressed;) {
        progressed = false;
        for (int il : group) {
            if (out[(size_t)il] >= E || per[(size_t)il] > rem) continue;
            out[(size_t)il]++, rem -= per[(size_t)il], progressed = true;
        }
    }
}

std::vector<int> reference(int L, int E, int cs, int ce, const std::vector<int64_t>& per, int64_t budget) {
    std::vector<int> out((size_t)L, 0), core, outer;
    for (int il = 0; il < L; il++) (il >= cs && il < ce ? core : outer).push_back(il);
    if (budget <= 0) return out;
    int64_t rem = budget;
    fill_reference(core, E, per, rem, out);
    fill_reference(outer, E, per, rem, out);
    return out;
}

void test_same_placement_as_one_expert_at_a_time() {
    const int L = 24, E = 128;
    std::vector<std::vector<int64_t>> shapes;
    shapes.emplace_back(24, 3'000'000);  // uniform
    std::vector<int64_t> skew(24);
    for (int i = 0; i < 24; i++) skew[(size_t)i] = 1'000'000 + 137'000 * (i % 7) + 51'000 * i;
    shapes.push_back(skew);
    std::vector<int64_t> zeros = skew;
    zeros[3] = 0, zeros[20] = 0;
    shapes.push_back(zeros);
    const int64_t total = 128ll * 24 * 3'500'000;
    for (const auto& per : shapes)
        for (int64_t budget = 0; budget <= total * 11 / 10; budget += total / 997 + 13)
            EXPECT(allocate_core_first_bytes(L, E, 6, 18, per, budget) == reference(L, E, 6, 18, per, budget));
}

VramBudget priced(double card_gb) {
    VramBudget b;
    b.free_vram = (int64_t)(card_gb * 1e9) - 500'000'000, b.reserve = 1'000'000'000;
    b.non_expert_weights = 1'500'000'000, b.expert_weights = 9'500'000'000, b.fixed_buffers = 750'000'000;
    b.drafter_bytes = 550'000'000, b.bytes_per_pos = 18 * int64_t{1024}, b.wanted_ctx = 262144, b.n_expert = 128;
    b.free_host_ram = 40ll << 30, b.auto_ctx = true;
    HostReadShape s;
    s.n_layer = b.n_layer, s.loop_start = b.loop_start, s.loop_end = b.loop_end, s.loop_count = 3;
    s.n_expert = b.n_expert, s.n_used = 8, s.dense_bytes = b.non_expert_weights;
    s.layer_expert_bytes.assign((size_t)b.n_layer, b.expert_weights / b.n_layer);
    b.layer_expert_bytes = s.layer_expert_bytes;
    b.decode_loss = make_decode_loss(std::move(s), 315e9, 55e9, b.cold_share);
    return b;
}

// The context rule as it was before the probes were pruned: every memory in steps of one expert slot, every one with a
// full bisection (detail::plan_exact_context gives the same contexts with a probe or two per memory)
int64_t reference_context_at(const VramBudget& b, int64_t avail, const std::vector<int64_t>& per) {
    const int64_t row = b.bytes_per_pos;
    const int64_t floor_ctx =
        std::max<int64_t>(std::min<int64_t>(b.wanted_ctx, 256), std::min(b.wanted_ctx, b.min_ctx_offered));
    const int64_t base_ctx = std::max(floor_ctx, (avail - expert_total_bytes(b)) / row);
    const int64_t cap = std::min(b.wanted_ctx, avail / row);
    if (cap <= base_ctx || !b.decode_loss) return std::min(cap, base_ctx);
    auto loss_at = [&](int64_t ctx) {
        return b.decode_loss(allocate_core_first_bytes(b.n_layer, b.n_expert, b.loop_start, b.loop_end, per,
                                                       std::max<int64_t>(0, avail - ctx * row)));
    };
    const double base_loss = loss_at(base_ctx);
    const double limit = base_loss + b.loss_share * (1.0 - base_loss);
    if (loss_at(cap) <= limit) return cap;
    int64_t lo = base_ctx, hi = cap;
    while (hi - lo > 1) {
        const int64_t mid = lo + (hi - lo) / 2;
        (loss_at(mid) <= limit ? lo : hi) = mid;
    }
    return lo;
}

int64_t reference_context(const VramBudget& b) {
    const int64_t row = b.bytes_per_pos;
    const std::vector<int64_t> per = detail::resolve_per_expert_bytes(b, b.n_layer);
    const int64_t avail =
        b.free_vram - b.reserve - b.runtime_bytes - b.non_expert_weights - b.fixed_buffers - b.drafter_bytes;
    int64_t best = reference_context_at(b, avail, per);
    const int64_t step = std::max<int64_t>(1, expert_total_bytes(b) / b.n_layer / std::max(1, b.n_expert));
    for (int64_t a = avail / step * step; a > best * row && a > 0; a -= step)
        best = std::max(best, reference_context_at(b, a, per));
    return best;
}

// The pruned search never gives more than the full one and at most one placement step less. The loss over the context
// is not strictly monotone (the placement skips layers that do not fit), so the full bisection can land on a context
// above a point where one probe fails, and the pruned search then keeps the context it already had.
void test_same_context_as_the_full_search() {
    for (int step = 0; step <= 24; ++step)
        for (int64_t row : {int64_t{9} * 1024, int64_t{18} * 1024, int64_t{36} * 1024})
            for (bool skewed : {false, true}) {
                VramBudget b = priced(4.0 + 1.5 * step);
                b.bytes_per_pos = row;
                if (skewed)  // layers of different sizes, as the file has them
                    for (int i = 0; i < b.n_layer; i++)
                        b.layer_expert_bytes[(size_t)i] = b.expert_weights / 24 * (60 + (i * 7) % 41) / 80;
                const int64_t fast = detail::plan_exact_context(b), full = reference_context(b);
                const int64_t slot = expert_total_bytes(b) / b.n_layer / b.n_expert;  // one expert of a layer
                EXPECT(fast <= full);
                EXPECT(full - fast <= slot / row + 1);
            }
}

// Work, not time, is bounded (a busy machine does not fail it): a plan places experts about twice per slot step of the
// memories it tries; the search without the shortcut places them once per bisection step, 17 and more per slot step.
void test_placements_per_plan_follow_the_slot_steps() {
    constexpr int64_t kPerStep = 5;  // a plan measures 2 to 3
    for (double gb : {8.0, 12.0, 16.0, 24.0}) {
        VramBudget b = priced(gb);
        int64_t placements = 0;
        const auto inner = b.decode_loss;
        b.decode_loss = [&](const std::vector<int>& slots) { return ++placements, inner(slots); };
        (void)detail::plan_exact_context(b);
        const int64_t slot = expert_total_bytes(b) / b.n_layer / b.n_expert;
        const int64_t avail = b.free_vram - b.reserve - b.non_expert_weights - b.fixed_buffers - b.drafter_bytes;
        EXPECT(placements <= kPerStep * (avail / slot) + 64);
    }
}

double least_seconds(int calls, const std::function<void()>& fn) {
    double best = 1e9;  // the least of a few calls: a busy machine only makes a call slower
    for (int i = 0; i < calls; i++) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    return best;
}

void test_one_call_is_fast() {
    for (double gb : {8.0, 12.0, 16.0, 24.0}) {
        const VramBudget b = priced(gb);
        int64_t ctx = 0;
        const double plan = least_seconds(5, [&] { ctx = plan_vram(b).max_ctx; });
        EXPECT(ctx > 0);
        EXPECT(plan < kHangSeconds);
        // The 24 GB card holds the wanted context at once: no search to compare
        if (gb > 20.0) continue;
        const double full = least_seconds(2, [&] { (void)reference_context(b); });
        EXPECT(plan * kMinSpeedup < full);
    }
}

}  // namespace

int main() {
    return tona::test::run("test_vram_speed", [] {
        test_same_placement_as_one_expert_at_a_time();
        test_same_context_as_the_full_search();
        test_placements_per_plan_follow_the_slot_steps();
        test_one_call_is_fast();
    });
}
