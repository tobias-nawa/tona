// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Per-request options: sampling defaults, thinking budgets per effort level and role efforts from the environment.
// The environment is read once per process, so the program takes the scenario as its argument: `defaults` (only
// TONA_THINK_BUDGET and TONA_ROLE_EFFORT set) or `temperature` (TONA_TEMPERATURE=0 as well).
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

#include "server/routes/request_options.h"
#include "testing/test_support.h"

using tona::server::Job;
using tona::server::Request;

namespace {

std::unique_ptr<Job> configured(const Request& q, const tona::server::ChatFormat* chat = nullptr) {
    auto j = std::make_unique<Job>();  // a Job holds atomics and a mutex: it cannot be copied or moved
    tona::server::configure_job(*j, q, chat);
    return j;
}

Request request(bool thinking) {
    Request q;
    q.thinking = thinking;
    return q;
}

void expect_defaults(bool thinking, const tona::server::ChatFormat* fmt, float temp, float top_p, int top_k) {
    const auto j = configured(request(thinking), fmt);
    EXPECT(j->smp.temperature == temp && j->smp.top_p == top_p && j->smp.top_k == top_k);
}

void test_per_format_defaults_without_a_temperature() {
    // Neutral fallback when no ChatFormat is supplied (or for Kolibri / Inkling)
    expect_defaults(true, nullptr, 0.8f, 0.95f, 40);
    expect_defaults(false, nullptr, 0.7f, 0.9f, 40);

    // Qwen3 / Qwen4 formats keep Qwen's documented sampling defaults
    for (tona::ChatFamily fam : {tona::ChatFamily::Qwen3Coder, tona::ChatFamily::Qwen35, tona::ChatFamily::Qwen4}) {
        const auto& fmt = tona::server::chat_format(fam);
        expect_defaults(true, &fmt, 1.0f, 0.95f, 20);
        expect_defaults(false, &fmt, 0.7f, 0.8f, 20);
    }

    // Ministral 3 uses Mistral's low-temperature instruct default without top_k truncation
    expect_defaults(false, &tona::server::chat_format(tona::ChatFamily::Mistral3), 0.15f, 1.0f, 0);

    // Nemotron Bolt uses 1.0 / 0.95 with thinking and 0.7 / 0.95 without
    const auto& nemo = tona::server::chat_format(tona::ChatFamily::Nemotron);
    expect_defaults(true, &nemo, 1.0f, 0.95f, 0);
    expect_defaults(false, &nemo, 0.7f, 0.95f, 0);
}

void test_request_values_win() {
    const auto& qwen = tona::server::chat_format(tona::ChatFamily::Qwen3Coder);
    Request q = request(true);
    q.top_p = 0.5f, q.top_k = 7, q.seed = 99;
    auto j = configured(q, &qwen);
    EXPECT(j->smp.temperature == 1.0f && j->smp.top_p == 0.5f && j->smp.top_k == 7 && j->smp.seed == 99);
    q.temperature = 0.3f;
    j = configured(q, &qwen);
    // An explicit temperature switches the recommended defaults off
    EXPECT(j->smp.temperature == 0.3f && j->smp.top_p == 0.5f && j->smp.top_k == 7);
    q = request(false);
    q.temperature = 0;
    j = configured(q, &qwen);
    EXPECT(j->smp.temperature == 0 && j->smp.top_p == 1 && j->smp.top_k == 0);  // greedy
}

void test_out_of_range_values() {
    Request q = request(false);
    q.temperature = 0.2f;
    for (float p : {0.0f, -1.0f, 1.5f}) {
        q.top_p = p;
        EXPECT(configured(q)->smp.top_p == 1);
    }
    q.top_p = 1, q.top_k = -4;
    EXPECT(configured(q)->smp.top_k == 0);
}

void test_copied_fields() {
    Request q = request(true);
    q.max_tokens = 321, q.effort = "medium", q.stops = {"END"};
    const auto j = configured(q);
    EXPECT(j->max_tokens == 321 && j->thinking && j->effort == "medium" && j->stops == q.stops);
}

void test_warm_up_job() {
    Request q = request(true);
    EXPECT(!configured(q)->warm && configured(q)->role == "main");
    q.max_tokens = 0, q.warm = true;
    const auto j = configured(q);
    EXPECT(j->warm && j->role == "warm" && j->prio() == 3);
}

// TONA_THINK_BUDGET="low=2048,medium=8192,high=oops,xhigh=-1,broken"
void test_thinking_budget() {
    Request q = request(true);
    q.effort = "low";
    EXPECT(configured(q)->smp.think_budget == 2048);
    q.effort = "medium";
    EXPECT(configured(q)->smp.think_budget == 8192);
    q.effort = "high";
    EXPECT(configured(q)->smp.think_budget == -1);  // unreadable entry: ignored
    q.effort = "xhigh";
    EXPECT(configured(q)->smp.think_budget == -1);
    q.effort = "max";
    EXPECT(configured(q)->smp.think_budget == -1);  // no entry
    q.effort = "low", q.think_budget = 5;
    EXPECT(configured(q)->smp.think_budget == 5);  // an explicit budget beats the table
    q.think_budget = 0;
    EXPECT(configured(q)->smp.think_budget == 0);
    q.thinking = false;
    EXPECT(configured(q)->smp.think_budget == -1);  // no thinking, no budget
}

// TONA_THINK_RESERVE: the room for the answer that thinking already gets is also kept when thinking is off in the
// request, the model opens thinking itself, and the client gave max_tokens
void test_think_reserve() {
    Request q = request(false);
    q.max_tokens = 1536;
    auto budget = [&](bool opens, int max_tokens) {
        const auto j = configured(q);
        tona::server::cap_think_budget(*j, max_tokens, opens);
        return j->smp.think_budget;
    };
    tona::test::set_env("TONA_THINK_RESERVE", "0");
    EXPECT(budget(true, 1536) == -1);  // switched off: no change
    tona::test::unset_env("TONA_THINK_RESERVE");
    EXPECT(budget(true, 1536) == 1152);  // default on for a model that opens thinking itself: 1536 - 1536 / 4
    EXPECT(budget(false, 1536) == -1);   // every other model: exactly as before
    tona::test::set_env("TONA_THINK_RESERVE", "1");
    EXPECT(budget(true, 1536) == 1152);
    EXPECT(budget(false, 1536) == -1);      // the prompt, not the model, opens thinking: nothing to count
    EXPECT(budget(true, 100000) == 75000);  // a quarter of the tokens is the answer's, with no ceiling
    q.max_tokens = tona::server::kMaxTokensUnset;
    tona::test::unset_env("TONA_THINK_RESERVE");
    EXPECT(budget(true, 1536) == -1);  // the client gave no max_tokens: nothing changes, also by default
    tona::test::set_env("TONA_THINK_RESERVE", "1");
    q.max_tokens = 1536, q.thinking = true, q.think_budget = 500;
    EXPECT(budget(true, 1536) == 500);  // the client's own budget stays when it is smaller
    q.think_budget = 5000;
    EXPECT(budget(false, 1536) == 1152);  // thinking on: the existing cap, with or without the switch
    tona::test::set_env("TONA_THINK_RESERVE", "0");
    EXPECT(budget(false, 1536) == 1152);
    tona::test::unset_env("TONA_THINK_RESERVE");
}

// TONA_ROLE_EFFORT="subagent=low,auxiliary=bogus,main"
void test_role_effort() {
    EXPECT(tona::server::role_effort("subagent", "xhigh") == "low");
    EXPECT(tona::server::role_effort("auxiliary", "xhigh") == "high");  // an unknown level is high
    EXPECT(tona::server::role_effort("main", "max") == "max");          // entry without "=" is ignored
    EXPECT(tona::server::role_effort("other", "medium") == "medium");
}

void test_fixed_default_temperature() {
    auto j = configured(request(true));
    EXPECT(j->smp.temperature == 0 && j->smp.top_p == 1 && j->smp.top_k == 0);
    Request q = request(true);
    q.temperature = 0.4f;
    j = configured(q);
    EXPECT(j->smp.temperature == 0.4f);
}

}  // namespace

int main(int argc, char** argv) {
    const bool fixed = argc > 1 && std::strcmp(argv[1], "temperature") == 0;
    return tona::test::run("test_request_options", [fixed] {
        tona::test::set_env("TONA_THINK_BUDGET", "low=2048,medium=8192,high=oops,xhigh=-1,broken");
        tona::test::set_env("TONA_ROLE_EFFORT", "subagent=low,auxiliary=bogus,main");
        tona::test::unset_env("TONA_TEMPERATURE");
        if (fixed) tona::test::set_env("TONA_TEMPERATURE", "0");
        if (fixed) {
            test_fixed_default_temperature();
        } else {
            test_per_format_defaults_without_a_temperature();
            test_request_values_win();
            test_out_of_range_values();
        }
        test_copied_fields();
        test_warm_up_job();
        test_thinking_budget();
        test_think_reserve();
        test_role_effort();
    });
}
