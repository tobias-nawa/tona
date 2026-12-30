// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The start rule for the host experts of Inkling, which cannot give RAM back (core/memory/host_leave.h and
// plan_vram): with the reserve of the user's priority free the plan is the one it always was; where the reserve does
// not fit a smaller context puts more experts on the card; where that does not help the floor lets the start go ahead
// with the missing bytes named; below the floor the start is refused. The 8 GB card puts 8.2 GB of experts on the host.
#include <cstdint>
#include <stdexcept>

#include "core/memory/host_leave.h"
#include "models/inkling/host_read_price.h"
#include "models/inkling/vram_plan.h"
#include "testing/test_support.h"

namespace {

using namespace tona::inkling;
using tona::backend::host_own_bytes;
using tona::backend::host_pin_budget;
using tona::backend::host_room;
using tona::backend::Priority;
constexpr double GB = 1e9;

// The price of experts in host RAM (as in test_kv_plan.cpp): without it no expert moves to host RAM for context
void price(VramBudget& b) {
    HostReadShape s;
    s.n_layer = b.n_layer, s.loop_start = b.loop_start, s.loop_end = b.loop_end, s.loop_count = 3;
    s.n_expert = b.n_expert, s.n_used = 8, s.dense_bytes = b.non_expert_weights;
    s.layer_expert_bytes.assign(static_cast<size_t>(b.n_layer), b.expert_weights / b.n_layer);
    b.layer_expert_bytes = s.layer_expert_bytes;
    b.decode_loss = make_decode_loss(std::move(s), 315e9, 55e9, b.cold_share);
}

VramBudget budget(double card_gb, int64_t wanted) {
    VramBudget b;
    b.free_vram = static_cast<int64_t>(card_gb * GB) - static_cast<int64_t>(0.6e9);
    b.reserve = static_cast<int64_t>(1.0e9);
    b.non_expert_weights = static_cast<int64_t>(0.96e9);
    b.expert_weights = static_cast<int64_t>(9.52e9);
    b.fixed_buffers = static_cast<int64_t>(1.0e9);
    b.drafter_bytes = static_cast<int64_t>(0.55e9);
    b.bytes_per_pos = 14336;  // the int4 rows of the CUDA start and the drafter's
    b.wanted_ctx = wanted;
    b.n_expert = 128;
    price(b);
    return b;
}

void test_room() {
    const auto r = host_room(30 * GB, 0, 64 * GB, Priority::Balanced);  // R = 8 GB
    EXPECT(r.leave_reserve == 22'000'000'000);
    EXPECT(r.leave_floor == 25'500'000'000);                              // the floor is 4.5 GB
    const auto low_ram = host_room(10 * GB, 0, 16 * GB, Priority::Work);  // R = 3.2 GB: below the floor, one limit only
    EXPECT(low_ram.leave_reserve == low_ram.leave_floor);
    EXPECT(host_room(1 * GB, 0, 16 * GB, Priority::Work).leave_reserve == 1);  // never 0 (0 means unchecked)
    EXPECT(host_room(40 * GB, 0, 32 * GB, Priority::Work).leave_reserve <
           host_room(40 * GB, 0, 32 * GB, Priority::Tona).leave_reserve);
}

// Both promises of host_pin_budget at once, and it never falls when the free RAM or the cap grows
void test_pin_budget_promises() {
    double last_free = 0;
    for (int half_gb = 0; half_gb <= 120; ++half_gb) {
        const double free_gb = static_cast<double>(half_gb) * 0.5;
        for (double cap_gb : {0.0, 8.0, 19.0, 40.0}) {
            const double leave = 8 * 1e9, own = host_own_bytes(false);
            const double b = host_pin_budget(free_gb * 1e9, cap_gb * 1e9, leave, own);
            EXPECT(b <= std::max(0.0, free_gb * 1e9 - leave));               // R stays free
            if (cap_gb > 0) EXPECT(b + own <= std::max(own, cap_gb * 1e9));  // Tona's total stays under the cap
            if (cap_gb == 40.0) {
                EXPECT(b >= last_free);
                last_free = b;
            }
            EXPECT(host_pin_budget(free_gb * 1e9 + 1e9, cap_gb * 1e9, leave, own) >= b);
            if (cap_gb > 0) EXPECT(host_pin_budget(free_gb * 1e9, cap_gb * 1e9 + 1e9, leave, own) >= b);
        }
    }
    EXPECT(host_own_bytes(true) < host_own_bytes(false));  // a partial pin keeps the smaller page cache floor
}

void test_enough_ram_keeps_the_plan() {
    for (double card : {8.0, 12.0, 16.0, 24.0}) {
        VramBudget before = budget(card, 65536);
        before.free_host_ram = 40ll << 30;  // the old start: a room that is never short
        VramBudget after = before;
        const auto room = host_room(50 * GB, 0, 64 * GB, Priority::Balanced);
        after.free_host_ram = room.leave_reserve, after.floor_host_ram = room.leave_floor;
        const VramPlan a = plan_vram(before), b = plan_vram(after);
        EXPECT(a.max_ctx == b.max_ctx);
        EXPECT(a.vram_experts == b.vram_experts);
        EXPECT(b.host_short_bytes == 0);
    }
}

void test_three_outcomes() {
    VramBudget b = budget(10.0, 262144);  // 5.1 GB on the host at 102,713 positions, 4.6 GB at the smallest offered
    const VramPlan whole = plan_vram(b);
    const auto host = static_cast<int64_t>(whole.host_expert_bytes);
    EXPECT(whole.max_ctx > 65536);
    b.free_host_ram = host + 1, b.floor_host_ram = host + 1;
    EXPECT(plan_vram(b).host_short_bytes == 0 && plan_vram(b).max_ctx == whole.max_ctx);  // the reserve fits

    // the reserve does not fit the planned context: a smaller one puts more experts on the card
    b.free_host_ram = host - 300'000'000, b.floor_host_ram = host + 1'000'000'000;
    const VramPlan lowered = plan_vram(b);
    EXPECT(lowered.max_ctx < whole.max_ctx);
    EXPECT(static_cast<int64_t>(lowered.host_expert_bytes) <= b.free_host_ram);
    EXPECT(lowered.host_short_bytes == 0);

    // the reserve does not fit at any context but the floor does: the start goes ahead and names the missing bytes
    b.free_host_ram = 1'000'000'000, b.floor_host_ram = host + 1'000'000'000;
    const VramPlan warned = plan_vram(b);
    EXPECT(warned.host_short_bytes > 0);
    EXPECT(warned.host_short_bytes == static_cast<int64_t>(warned.host_expert_bytes) - b.free_host_ram);

    // below the floor: refused
    b.free_host_ram = 1'000'000'000, b.floor_host_ram = 2'000'000'000;
    bool refused = false;
    try {
        (void)plan_vram(b);
    } catch (const std::runtime_error&) {
        refused = true;
    }
    EXPECT(refused);
}

// The host part falls with the context, so the search finds the largest context on the grain that holds the reserve:
// the result fits, one grain more does not
void test_largest_context_on_the_grain() {
    VramBudget b = budget(10.0, 262144);
    const VramPlan whole = plan_vram(b);
    int64_t before = 0;
    for (int64_t w = kSmallestOfferedCtx; w <= whole.max_ctx; w += kHostCtxGrain) {
        b.wanted_ctx = w;
        const auto host = static_cast<int64_t>(plan_vram(b).host_expert_bytes);
        EXPECT(host >= before);  // monotone: more context never puts fewer experts on the host
        before = host;
    }
    for (const int64_t k : {70000, 80000, 90000, 100000}) {
        b.wanted_ctx = k;
        const auto room = static_cast<int64_t>(plan_vram(b).host_expert_bytes);
        b.wanted_ctx = 262144, b.free_host_ram = room, b.floor_host_ram = room + 1'000'000'000;
        const VramPlan p = plan_vram(b);
        EXPECT(p.host_short_bytes == 0 && static_cast<int64_t>(p.host_expert_bytes) <= room);
        EXPECT(p.max_ctx >= k - kHostCtxGrain);  // the grain is the only slack
        b.wanted_ctx = p.max_ctx + kHostCtxGrain;
        bool short_of_ram = false;
        try {
            (void)plan_vram_once(b);
        } catch (const HostRamShort&) {
            short_of_ram = true;
        }
        EXPECT(short_of_ram);  // one grain more would no longer fit
        b.free_host_ram = 0, b.floor_host_ram = 0;
    }
    // requests off the grain, less than two grains above the result: the search ends
    for (const int64_t asked : {98305, 99999, 100000, 100351}) {
        b.wanted_ctx = 98304, b.free_host_ram = 0, b.floor_host_ram = 0;
        const auto room = static_cast<int64_t>(plan_vram(b).host_expert_bytes);
        b.wanted_ctx = asked, b.free_host_ram = room, b.floor_host_ram = room + 1'000'000'000;
        const VramPlan p = plan_vram(b);
        EXPECT(p.host_short_bytes == 0 && p.max_ctx >= 98304 - kHostCtxGrain && p.max_ctx <= asked);
    }
}

}  // namespace

int main() {
    return tona::test::guard("host_room", [] {
        test_room();
        test_pin_budget_promises();
        test_enough_ram_keeps_the_plan();
        test_three_outcomes();
        test_largest_context_on_the_grain();
        return tona::test::finish("host_room");
    });
}
