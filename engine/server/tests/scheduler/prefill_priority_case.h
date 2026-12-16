// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Included by test_prefill_interleave.cpp after Harness, make_job, make_prompt and collect_job: with a free slot and
// several waiting jobs, interleaved admission must give the slot to the best-priority job (Job::prio()), also when
// that job cannot interleave (it carries images).
#pragma once

// high_role/high_image describe the job that must win the single free slot against two long subagent prompts.
void check_free_slot_goes_to_best_priority(Harness& h, const char* high_role, bool high_image) {
    const EnvGuard g_int("TONA_PREFILL_INTERLEAVE", "1");
    const EnvGuard g_sl("TONA_PREFILL_SLICE", "0");
    const EnvGuard g_ym("TONA_PREFILL_YIELD_MS", "20");
    PreemptBackend be(2, VOCAB, 4096, false);
    be.chunk = 64;
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);

    auto gate = make_job(make_prompt(8, 99), 16);
    auto sub_a = make_job(make_prompt(640, 1), 4, "subagent");
    auto sub_b = make_job(make_prompt(640, 2), 4, "subagent");
    auto high = make_job(make_prompt(high_image ? 16 : 192, 3), 4, high_role);
    if (high_image) high->spans.emplace_back();  // this engine has no image encoder: admit() closes it with an error
    std::atomic<bool> burst_sent{false}, checked{false};
    bool high_first = false;
    be.on_forward = [&](int slot, int64_t) {
        if (slot == 0 && !burst_sent.exchange(true)) {
            eng.submit(sub_a);
            eng.submit(sub_b);
            eng.submit(high);
        }
    };
    be.on_prefill = [&](int, int n) {
        if (!burst_sent.load() || n < 64 || checked.exchange(true)) return;
        high_first = high_image ? !high->error.empty() : high->live_state.load() == 1;
    };
    eng.submit(gate);
    collect_job(*gate);
    collect_job(*high);
    collect_job(*sub_a);
    collect_job(*sub_b);
    EXPECT(checked.load() && high_first);
}

void test_free_slot_goes_to_best_priority(Harness& h) {
    check_free_slot_goes_to_best_priority(h, "auxiliary", false);
    check_free_slot_goes_to_best_priority(h, "main", true);
}
