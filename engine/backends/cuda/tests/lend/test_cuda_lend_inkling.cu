// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The global caches of Inkling lent to the page reader (Backend::lend_scratch): a chat runs to a position, a loan
// overwrites the whole block with a pattern (rows above the position and padding included), the block comes back, and
// every later pass gives the logits of a run without a loan bit for bit (TONA_DETERMINISTIC=1), after single passes and
// with an uncommitted pass at the loan. Needs the GPU and the model file named by TONA_TEST_INKLING_GGUF (skipped
// without it).
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <vector>

#include "backends/cuda/cuda.h"
#include "base/env.h"
#include "models/inkling/inkling2_loop.h"
#include "testing/inkling_slots_proof.h"
#include "testing/test_support.h"

namespace {

constexpr int kLen = 40;
constexpr int kAt = 20;

using Logits = std::vector<std::vector<float>>;

void steps(tona::backend::Backend& b, const std::vector<int32_t>& seq, size_t from, size_t to, size_t V, Logits& out) {
    for (size_t i = from; i < to; i++) {
        const float* lg = b.forward(&seq[i], 1);
        out.emplace_back(lg, lg + V);
        b.commit(1);
    }
}

void loan_with_pattern(tona::backend::Backend& b) {
    const size_t n = b.lend_capacity();
    void* p = b.lend_scratch(n);
    EXPECT(p != nullptr);
    if (!p) return;
    EXPECT(cudaMemset(p, 0xA5, n) == cudaSuccess);
    EXPECT(cudaDeviceSynchronize() == cudaSuccess);
    b.return_scratch();
}

// Two conversations resident in one backend (regions of one cache, core/memory/kv_regions.h): both run, the turn
// changes every few passes, the loan comes after the first rounds and overwrites the whole block, and both go on with
// the logits of a run without a loan, bit for bit. The rows of BOTH regions must come back.
tona::testing::Logits two_chats(tona::backend::Backend& bk, size_t V, bool with_loan, tona::testing::Chat& a,
                                tona::testing::Chat& b) {
    using namespace tona::testing;
    a.got.clear(), b.got.clear(), a.done = b.done = 0;
    begin(bk, a);
    begin(bk, b);
    for (int round = 0; a.done < a.seq.size() || b.done < b.seq.size(); round++) {
        if (with_loan && round == 3) loan_with_pattern(bk);
        EXPECT(steps(bk, a, 3, V));
        EXPECT(steps(bk, b, 3, V));
    }
    bk.deactivate_slot(0);
    bk.deactivate_slot(1);
    Logits all = a.got;
    all.insert(all.end(), b.got.begin(), b.got.end());
    return all;
}

int run_two_chats(tona::backend::Backend& bk, size_t V) {
    using namespace tona::testing;
    if (bk.seqs() < 2) {
        std::printf("two chats: this backend runs one conversation, skipped\n");
        return 0;
    }
    bk.deactivate_slot(0);
    bk.deactivate_slot(1);
    Chat a(0, tokens_of(48, 7, V), 20), b(1, tokens_of(48, 11, V), 16);
    const Logits ref = two_chats(bk, V, false, a, b);
    const Logits got = two_chats(bk, V, true, a, b);
    int bad = 0;
    for (size_t i = 0; i < ref.size(); i++) bad += got[i] != ref[i];
    std::printf("two chats with a loan: %zu rows, %d not bit-identical\n", ref.size(), bad);
    EXPECT(ref.size() == got.size() && bad == 0);
    return bad;
}
}  // namespace

int main() {
    const char* path = tona::env::text("TONA_TEST_INKLING_GGUF");
    if (!path) {
        std::printf("cuda_lend_inkling: skipped, TONA_TEST_INKLING_GGUF is not set\n");
        return 0;
    }
    tona::test::set_env("TONA_DETERMINISTIC", "1");
    const tona::Inkling2LoopModel m(path);
    const size_t V = m.hp().vocab_real;
    tona::backend::CreateOptions o;
    o.max_ctx = 256;
    // The loan opens only when a reader asks for memory (CreateOptions::reader_lend_bytes); the request is capped by
    // the block, so a large number asks for all of it
    o.reader_lend_bytes = int64_t{1} << 40;
    auto bk = tona::cuda::create(m, o);
    EXPECT(bk->lend_capacity() > 0);
    std::vector<int32_t> seq(kLen);
    for (size_t i = 0; i < seq.size(); i++) seq[i] = static_cast<int32_t>((i * 7 + 3) % V);

    Logits ref;
    steps(*bk, seq, 0, kLen, V, ref);

    bk->reset();
    Logits got;
    steps(*bk, seq, 0, kAt, V, got);
    loan_with_pattern(*bk);
    steps(*bk, seq, kAt, kLen, V, got);
    int bad = 0;
    for (size_t i = 0; i < ref.size(); i++) bad += got[i] != ref[i];

    // a pass of 3 that is not committed at the loan, then commit 3 and go on
    bk->reset();
    Logits third;
    steps(*bk, seq, 0, kAt, V, third);
    bk->forward(&seq[kAt], 3);
    loan_with_pattern(*bk);
    bk->commit(3);
    third.clear();
    steps(*bk, seq, kAt + 3, kLen, V, third);
    for (size_t i = 0; i < third.size(); i++) bad += third[i] != ref[kAt + 3 + i];

    bad += run_two_chats(*bk, V);
    std::printf("inkling cuda lend: %zu rows, %d not bit-identical\n", ref.size() + third.size(), bad);
    EXPECT(bad == 0);
    return tona::test::finish("cuda_lend_inkling");
}
