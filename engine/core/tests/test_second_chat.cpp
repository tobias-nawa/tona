// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <cstring>

#include "core/memory/second_chat.h"
#include "core/memory/unified_second_chat.h"
#include "testing/test_support.h"

using namespace tona::backend;

namespace {

// The lone chat has 100 slots, the first step costs 5, half of it 2
int slots_5_2(int64_t step) { return step >= 16384 ? 95 : step > 0 ? 98 : 100; }
int slots_30_20(int64_t step) { return step >= 16384 ? 20 : step > 0 ? 25 : 30; }

void test_ladder() {
    EXPECT(choose_second_chat(slots_5_2, nullptr, 0.10).step == 16384);  // 5% inside 10%
    EXPECT(choose_second_chat(slots_30_20, nullptr, 0.10).step == 0);    // 33% and 17%: turns
    EXPECT(choose_second_chat(slots_30_20, nullptr, 0.20).step == 8192);
    EXPECT(choose_second_chat(slots_30_20, nullptr, 0.40).step == 16384);
}

void test_price_replaces_the_proxy() {
    // Misses cost little here: 20 of 30 slots is 4% slower, inside the budget although a third of the slots are gone
    const auto ms = [](int slots) { return 10.0 + (100 - slots) * 0.02; };
    EXPECT(choose_second_chat(slots_30_20, ms, 0.10).step == 16384);
    const auto dear = [](int slots) { return 10.0 + (100 - slots) * 2.0; };
    EXPECT(choose_second_chat(slots_30_20, dear, 0.03).step == 0);
}

void test_text_and_no_fit() {
    EXPECT(std::strcmp(second_chat_text({16384}), "two chats at the same time") == 0);
    EXPECT(std::strcmp(second_chat_text({0}), "two chats take turns") == 0);
    EXPECT(choose_second_chat([](int64_t) { return 0; }, nullptr, 0.10).step == 16384);  // the planner says why
}

}  // namespace

// A Mac with one pool: the lone chat's context is the measure. 20 GB usable, 1 GB fixed, 1 MB a position: a lone chat
// holds about 17,400 positions; the 16,384 cells of a step and 200 MB of state of a further agent take 95 % of it
void test_unified_ladder() {
    constexpr int64_t kMb = 1000000, kPos = kMb;
    const UnifiedStart q{1 << 20, 0, 20000 * kMb, {1000 * kMb, kPos}, 200 * kMb, 2};
    const UnifiedPlan p = plan_unified_second_chat(q, 0.10, 16384);
    EXPECT(p.lone_ctx == unified_fit_ctx(q.asked, q.cost, 0, q.usable));
    EXPECT(p.chat.step == 0);  // and half of it still 48 %: the agents take turns
    EXPECT(p.ctx == p.lone_ctx);
}

void test_unified_agents() {
    constexpr int64_t kMb = 1000000;
    const auto at = [&](int agents, int64_t state) {
        return plan_unified_second_chat({1 << 20, 0, 20000 * kMb, {1000 * kMb, kMb}, state, agents}, 0.10, 16384);
    };
    // one agent reserves nothing
    EXPECT(at(1, 200 * kMb).ctx == at(1, 200 * kMb).lone_ctx);
    // the reserve grows with the agents and never takes the context under the lone chat's less the budget
    const UnifiedPlan two = at(2, 200 * kMb), three = at(3, 200 * kMb);
    EXPECT(two.ctx >= three.ctx || three.chat.step < two.chat.step);
    EXPECT(two.ctx <= two.lone_ctx && three.ctx <= three.lone_ctx);
    // a state as large as the lone chat's budget: they take turns
    EXPECT(at(2, 4000 * kMb).chat.step == 0);
    // nothing fits: the lone chat has one grain
    EXPECT(plan_unified_second_chat({1 << 20, 0, 10 * kMb, {1000 * kMb, kMb}, 0, 2}, 0.10, 16384).lone_ctx ==
           kUnifiedCtxGrain);
}

// One budget for the context and the reserve: what the lone start used of the share is gone for the reserve
void test_one_budget() {
    EXPECT(second_chat_budget(10.0, 10.0, 0.10) > 0.1110 &&
           second_chat_budget(10.0, 10.0, 0.10) < 0.1112);  // 1/0.9 - 1
    EXPECT(second_chat_budget(10.0, 9.0, 0.10) < 1e-12);    // the start sits at the limit of the share: no reserve
    EXPECT(second_chat_budget(11.0, 9.0, 0.10) == 0.0);     // above it: never negative
    EXPECT(second_chat_budget(9.5, 9.0, 0.10) > 0.0 && second_chat_budget(9.5, 9.0, 0.10) < 0.0527);
    EXPECT(second_chat_budget(0.0, 9.0, 0.10) == 0.10 && second_chat_budget(9.0, 0.0, 0.10) == 0.10);  // no prices
}

int main() {
    return tona::test::run("second_chat", [] {
        test_ladder();
        test_price_replaces_the_proxy();
        test_text_and_no_fit();
        test_unified_ladder();
        test_unified_agents();
        test_one_budget();
    });
}
