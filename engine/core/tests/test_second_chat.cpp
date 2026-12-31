// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <cstring>

#include "core/memory/agents_limit.h"
#include "core/memory/kv_rows.h"
#include "core/memory/second_chat.h"
#include "core/memory/second_chat_admit.h"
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
    // seqs <= 0 clamps extra agents to 0 instead of inflating ctx above lone_ctx
    const UnifiedStart zero_seqs{1 << 20, 0, 20000 * kMb, {1000 * kMb, kMb}, 200 * kMb, 0};
    EXPECT(unified_ctx_with(zero_seqs, 16384) == unified_ctx_with(zero_seqs, 0));
    // Metal does not use KvRegions: Inkling and Ministral do not share one cache on Metal
    EXPECT(!tona::kvrows::one_cache_for_all("ministral-3-14b", tona::kvrows::Backend::Metal));
    EXPECT(!tona::kvrows::one_cache_for_all("inkling-2-mini-iq3_s", tona::kvrows::Backend::Metal));
    EXPECT(tona::kvrows::one_cache_for_all("ministral-3-14b", tona::kvrows::Backend::Hip));
}

// A chat that starts now: free memory first, then slots given back inside the loss share, else turns
void test_admit_now() {
    constexpr int64_t kMb = 1000000;
    SecondChatNow n;
    n.free_bytes = 500 * kMb, n.slots = 100, n.min_slots = 8, n.slot_bytes = 68 * kMb;
    n.state_bytes = 205 * kMb, n.cell_bytes = 12672;  // Ornith's state and cell
    // enough free memory for the state and the first step of 16,384 cells (208 MB): together, nothing given back
    SecondChatAdmit a = admit_second_chat(n, nullptr, 0.10, 16384);
    EXPECT(a.chat.step == 16384 && a.slots_given == 0);
    // 300 MB free: 413 MB needed, 113 MB short is 2 slots of 100 (2 %): together inside 10 %
    n.free_bytes = 300 * kMb;
    a = admit_second_chat(n, nullptr, 0.10, 16384);
    EXPECT(a.chat.step == 16384 && a.slots_given == 2);
    // nothing free: 413 MB is 7 slots (7 %), inside 10 %
    n.free_bytes = 0;
    a = admit_second_chat(n, nullptr, 0.10, 16384);
    EXPECT(a.chat.step == 16384 && a.slots_given == 7);
    // few slots: the same bytes are a larger share, the half step (8,192 cells, 309 MB, 5 slots of 40 = 12.5 %) still
    // fails the 10 %, and the chats take turns
    n.slots = 40;
    a = admit_second_chat(n, nullptr, 0.10, 16384);
    EXPECT(a.chat.step == 0 && a.slots_given == 0);
    // the price replaces the share: misses cost little here, so the chat runs together
    n.slots = 40;
    a = admit_second_chat(n, [](int slots) { return 10.0 + (40 - slots) * 0.05; }, 0.10, 16384);
    EXPECT(a.chat.together());
    // the slots cannot go under the minimum: 410 MB short of 12 slots with min 8 and 10 slots is no fit
    n.slots = 10, n.min_slots = 8;
    EXPECT(admit_second_chat(n, nullptr, 0.50, 16384).chat.step == 0);
    // a model without slots (Metal): free memory decides alone
    SecondChatNow m;
    m.free_bytes = 600 * kMb, m.state_bytes = 205 * kMb, m.cell_bytes = 12672;
    EXPECT(admit_second_chat(m, nullptr, 0.10, 16384).chat.step == 16384);
    m.free_bytes = 100 * kMb;
    EXPECT(admit_second_chat(m, nullptr, 0.10, 16384).chat.step == 0);
}

// TONA_SEQS is the upper limit; without it the model's maximum stands
void test_agents_from_env() {
    tona::test::unset_env("TONA_SEQS");
    EXPECT(agents_from_env(4, 8) == 4);
    EXPECT(agents_from_env(1, 8) == 1);
    EXPECT(agents_from_env(9, 8) == 8);  // the tables hold no more
    tona::test::set_env("TONA_SEQS", "2");
    EXPECT(agents_from_env(4, 8) == 2);  // the user's number is the upper limit
    EXPECT(agents_from_env(1, 8) == 1);  // and never lifts the model's maximum
    tona::test::set_env("TONA_SEQS", "0");
    EXPECT(agents_from_env(4, 8) == 1);
    tona::test::unset_env("TONA_SEQS");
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
        test_admit_now();
        test_agents_from_env();
        test_one_budget();
    });
}
