// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The expert slots of the last layers of Bienenelfe (Kolibri 1.1) lent to the page reader (Backend::lend_scratch): with
// the experts offloaded (TONA_EXPERT_SLOTS below the expert count), a chat runs to a position, a loan overwrites the
// lent range with a pattern, the range comes back, and every later pass gives the logits of a run without a loan bit
// for bit (TONA_DETERMINISTIC=1): the evicted layers refill by misses, which the CPU computes bit-exactly. Needs the
// GPU and the model file named by TONA_TEST_KOLIBRI_GGUF (the test is skipped without it).
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <vector>

#include "backends/cuda/cuda.h"
#include "base/env.h"
#include "models/kolibri1/kolibri1.h"
#include "testing/test_support.h"

namespace {

constexpr size_t kAsk = size_t{96} << 20;  // what the reader asks for: more than the slots of one layer hold
constexpr int kLen = 24;
constexpr int kAt = 12;

using Logits = std::vector<std::vector<float>>;

void steps(tona::backend::Backend& b, const std::vector<int32_t>& seq, size_t from, size_t to, size_t V, Logits& out) {
    for (size_t i = from; i < to; i++) {
        const float* lg = b.forward(&seq[i], 1);
        out.emplace_back(lg, lg + V);
        b.commit(1);
    }
}

}  // namespace

int main() {
    const char* path = tona::env::text("TONA_TEST_KOLIBRI_GGUF");
    if (!path) {
        std::printf("cuda_lend_kolibri: skipped, TONA_TEST_KOLIBRI_GGUF is not set\n");
        return 0;
    }
    tona::test::set_env("TONA_DETERMINISTIC", "1");
    tona::test::set_env("TONA_EXPERT_SLOTS", "24");
    const tona::Kolibri1Model m(path);
    const size_t V = m.hp().vocab;
    tona::backend::CreateOptions o;
    o.max_ctx = 256;
    o.reader_lend_bytes = static_cast<int64_t>(kAsk);
    auto bk = tona::cuda::create(m, o);
    EXPECT(bk->lend_capacity() >= kAsk);
    std::vector<int32_t> seq(kLen);
    for (size_t i = 0; i < seq.size(); i++) seq[i] = static_cast<int32_t>((i * 7 + 3) % V);

    Logits ref;
    steps(*bk, seq, 0, kLen, V, ref);

    bk->reset();
    Logits got;
    steps(*bk, seq, 0, kAt, V, got);
    void* p = bk->lend_scratch(kAsk);
    EXPECT(p != nullptr);
    if (p) {
        EXPECT(cudaMemset(p, 0xA5, kAsk) == cudaSuccess);
        EXPECT(cudaDeviceSynchronize() == cudaSuccess);
        bk->return_scratch();
    }
    steps(*bk, seq, kAt, kLen, V, got);
    int bad = 0;
    for (size_t i = 0; i < ref.size(); i++) bad += got[i] != ref[i];
    std::printf("kolibri cuda lend: %zu rows, %d not bit-identical\n", ref.size(), bad);
    EXPECT(bad == 0);
    return tona::test::finish("cuda_lend_kolibri");
}
