// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <cstring>

#include "core/memory/second_chat.h"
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

int main() {
    return tona::test::run("second_chat", [] {
        test_ladder();
        test_price_replaces_the_proxy();
        test_text_and_no_fit();
    });
}
