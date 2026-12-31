// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Two conversations resident in one Inkling backend (core/memory/resident_slots.h, #1638), the same proof for the HIP
// and the CUDA backend: the logits of each are bit for bit those of the same conversation alone
// (TONA_DETERMINISTIC=1) when the second starts while the first runs and the turn changes every few passes (the state
// swaps through host memory), when the second is moved down to row 0 after the first left, when the second is parked
// (stash, slot released) while the first grows into its rows and then resumes, and when a swap fails once. Needs the
// GPU and the mini Inkling model (tools/make_mini_model.py).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "core/backend.h"
#include "testing/test_support.h"

namespace tona::testing {

using Logits = std::vector<std::vector<float>>;
using backend::Backend;

struct Chat {
    Chat(int s, std::vector<int32_t> q, size_t p) : slot(s), seq(std::move(q)), prefill(p) {}
    int slot;
    std::vector<int32_t> seq;
    size_t prefill, done = 0;
    Logits got;
};

inline std::vector<int32_t> tokens_of(size_t n, uint32_t mul, size_t vocab) {
    std::vector<int32_t> s(n);
    for (size_t i = 0; i < n; i++) s[i] = (int32_t)((i * mul + 5) % vocab);
    return s;
}

inline void begin(Backend& bk, Chat& c) {
    bk.use_slot(c.slot);
    if (!bk.kv_reserve((int64_t)c.prefill + 1)) throw std::runtime_error("no rows for the prompt");
    bk.prefill(c.seq.data(), (int)c.prefill);
    c.done = c.prefill;
}

inline bool steps(Backend& bk, Chat& c, size_t n, size_t vocab) {
    bk.use_slot(c.slot);
    for (size_t k = 0; k < n && c.done < c.seq.size(); k++) {
        if (!bk.kv_reserve((int64_t)c.done + 1)) return false;
        const float* lg = bk.forward(&c.seq[c.done], 1);
        c.got.emplace_back(lg, lg + vocab);
        bk.commit(1);
        c.done++;
    }
    return true;
}

inline Logits alone(Backend& bk, const Chat& proto, size_t vocab) {
    Chat c(0, proto.seq, proto.prefill);
    bk.use_slot(0);
    bk.reset();
    begin(bk, c);
    steps(bk, c, c.seq.size(), vocab);
    bk.use_slot(0);
    bk.reset();
    return c.got;
}

inline int differ(const Logits& a, const Logits& b, const char* what) {
    int bad = a.size() != b.size();
    for (size_t i = 0; i < std::min(a.size(), b.size()); i++) {
        const bool diff = std::memcmp(a[i].data(), b[i].data(), a[i].size() * sizeof(float)) != 0;
        if (diff) std::printf("  %s: pass %zu differs\n", what, i);
        bad += diff;
    }
    std::printf("  %s: %zu passes, %d not bit-identical\n", what, a.size(), bad);
    return bad;
}

inline Logits head(const Logits& l, size_t n) {
    return Logits(l.begin(), l.begin() + (ptrdiff_t)std::min(n, l.size()));
}

// The page reader borrows the cache block between passes (Backend::lend_scratch, #1638): `fill` overwrites what it
// was given with a pattern. Both conversations resident, a loan between passes of each, one loan with only one of them
// resident and one with none; every pass is bit for bit that of the run without a loan.
using LoanFill = std::function<void(void*, size_t)>;

inline int one_loan(Backend& bk, const LoanFill& fill, const char* what) {
    const size_t cap = bk.lend_capacity();
    void* p = cap ? bk.lend_scratch(cap) : nullptr;
    if (!p) {
        std::printf("  loan %s: refused (capacity %zu)\n", what, cap);
        return 1;
    }
    fill(p, cap);
    bk.return_scratch();
    return 0;
}

struct LoanRefs {
    const Logits &ref_a, &ref_b;
    const Chat &pa, &pb;
};

inline int loan_scenario(Backend& bk, size_t V, const LoanFill& fill, const LoanRefs& r) {
    const Logits &ref_a = r.ref_a, &ref_b = r.ref_b;
    const Chat &pa = r.pa, &pb = r.pb;
    bk.deactivate_slot(1);
    bk.deactivate_slot(0);
    int bad = one_loan(bk, fill, "with no conversation");
    Chat a = pa, b = pb;
    a.seq.resize(120), b.seq.resize(120);
    begin(bk, a);
    steps(bk, a, 10, V);
    bad += one_loan(bk, fill, "with one conversation");
    steps(bk, a, 5, V);
    begin(bk, b);
    steps(bk, b, 8, V);
    for (int round = 0; round < 3; round++) {
        bad += one_loan(bk, fill, "with two conversations");
        steps(bk, a, 7, V), steps(bk, b, 5, V);
    }
    while (a.done < a.seq.size() || b.done < b.seq.size()) steps(bk, a, 5, V), steps(bk, b, 3, V);
    bad += differ(a.got, head(ref_a, a.got.size()), "A through the loans") +
           differ(b.got, head(ref_b, b.got.size()), "B through the loans");
    return bad;
}

// bk: a backend that was just created with a context of at least 512 rows; vocab: the rows of the tokenizer's
// vocabulary
inline int inkling_slots_proof(backend::Backend& bk, size_t V, const LoanFill& fill = {}) {
    const Chat pa(0, tokens_of(300, 7, V), 24), pb(1, tokens_of(150, 11, V), 16);
    const Logits ref_a = alone(bk, pa, V), ref_b = alone(bk, pb, V);
    int bad = 0;

    // 1. B starts while A runs; the turn changes every few passes
    Chat a = pa, b = pb;
    a.seq.resize(100), b.seq.resize(100);
    begin(bk, a);
    steps(bk, a, 8, V);
    begin(bk, b);
    while (a.done < a.seq.size() || b.done < b.seq.size()) steps(bk, a, 5, V), steps(bk, b, 3, V);
    bad +=
        differ(a.got, head(ref_a, a.got.size()), "A beside B") + differ(b.got, head(ref_b, b.got.size()), "B beside A");

    // 2. A leaves; B is alone and moves down to row 0 at its next pause
    bk.deactivate_slot(0);
    b.seq = pb.seq;
    EXPECT(steps(bk, b, 150, V));
    bad += differ(b.got, ref_b, "B moved to row 0");

    // 3. B parked (state saved, stash, slot released) while A grows into its rows; B resumes with the same logits
    bk.deactivate_slot(1);
    bk.deactivate_slot(0);
    a = pa, b = pb;
    begin(bk, a);
    steps(bk, a, 8, V);
    begin(bk, b);
    steps(bk, b, 30, V);
    bk.use_slot(1);
    bk.save_state();
    backend::HostSnap snap;
    bk.stash(snap);
    const size_t parked_at = (size_t)snap.pos;
    bk.deactivate_slot(1);
    EXPECT(steps(bk, a, 250, V));  // beyond the rows that B held
    bad += differ(a.got, head(ref_a, a.got.size()), "A grown into the rows of the parked B");
    bk.use_slot(1);
    if (!bk.kv_reserve((int64_t)parked_at + 1)) throw std::runtime_error("no rows for the parked chat");
    bk.unstash(snap);
    b.got.resize(parked_at - b.prefill);
    b.done = parked_at;
    steps(bk, b, 150, V);  // up to the end of its region (128 rows), where the next pass finds no room
    bad += differ(b.got, head(ref_b, b.got.size()), "B resumed after the park");
    EXPECT(steps(bk, a, 100, V));
    bad += differ(a.got, head(ref_a, a.got.size()), "A after B resumed");

    // 4. The swap of the state into the device fails once: this chat gets the error, the other one keeps its rows and
    // its state, and the failed chat answers as it does alone when the pass is tried again
    bk.deactivate_slot(1);
    bk.deactivate_slot(0);
    a = pa, b = pb;
    a.seq.resize(120), b.seq.resize(120);
    begin(bk, a);
    steps(bk, a, 10, V);
    begin(bk, b);
    steps(bk, b, 10, V);
    steps(bk, a, 5, V);
    bk.inject_swap_fault();
    bool threw = false;
    try {
        steps(bk, b, 1, V);
    } catch (const std::exception&) {
        threw = true;
    }
    EXPECT(threw);
    steps(bk, a, 20, V);
    EXPECT(steps(bk, b, 200, V));
    EXPECT(steps(bk, a, 200, V));
    bad += differ(a.got, head(ref_a, a.got.size()), "A beside the failed swap") +
           differ(b.got, head(ref_b, b.got.size()), "B after the failed swap");
    if (fill) bad += loan_scenario(bk, V, fill, {ref_a, ref_b, pa, pb});
    return bad;
}

}  // namespace tona::testing
