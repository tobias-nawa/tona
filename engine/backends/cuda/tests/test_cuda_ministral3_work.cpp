// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The work buffers of the CUDA Ministral 3 forward pass, counted from the model's shapes (the planner and the
// allocation share this function), checked against sums written out by hand for the 14B shapes.
#include <cstdint>

#include "backends/cuda/models/ministral3/work_shapes.h"
#include "testing/test_support.h"

namespace m3 = tona::cuda::ministral3;

namespace {

constexpr size_t kMiB = size_t{1024} * 1024;

tona::Mistral3Hparams shapes_14b() {
    tona::Mistral3Hparams h;
    h.n_layer = 40, h.d = 5120, h.d_ff = 16384, h.n_head = 32, h.n_head_kv = 8, h.head_dim = 128, h.vocab = 131072;
    return h;
}

void test_buffers_by_hand() {
    const tona::Mistral3Hparams h = shapes_14b();
    const m3::M3Work w = m3::m3_work(h, {1024, false, 16});
    EXPECT(w.bytes[m3::kBufX] == size_t{1024} * 5120 * 4 && w.bytes[m3::kBufXn] == w.bytes[m3::kBufX]);
    EXPECT(w.bytes[m3::kBufQ] == size_t{1024} * 4096 * 4 && w.bytes[m3::kBufAttnO] == w.bytes[m3::kBufQ]);
    EXPECT(w.bytes[m3::kBufK] == size_t{1024} * 1024 * 4 && w.bytes[m3::kBufV] == w.bytes[m3::kBufK]);
    EXPECT(w.bytes[m3::kBufG] == size_t{1024} * 16384 * 4 && w.bytes[m3::kBufAct] == w.bytes[m3::kBufG]);
    EXPECT(w.bytes[m3::kBufWScratch] == size_t{16384} * 5120 * 2);  // F16 weights of the largest matrix
    EXPECT(w.bytes[m3::kBufX8] == 0 && w.bytes[m3::kBufWScale] == 0);
    // x, xn 40 + q, attn_o 32 + k, v 8 + g, u, act 192 + logits 4 + x16 32 + w_scratch 160 + the small ones
    EXPECT(w.total() >= 468 * kMiB && w.total() <= 472 * kMiB);
}

void test_fp8_swaps_the_weight_scratch_for_the_activation_copies() {
    const tona::Mistral3Hparams h = shapes_14b();
    const m3::M3Work f16 = m3::m3_work(h, {1024, false, 16});
    const m3::M3Work f8 = m3::m3_work(h, {1024, true, 16});
    EXPECT(f8.bytes[m3::kBufWScratch] * 2 == f16.bytes[m3::kBufWScratch]);
    EXPECT(f8.bytes[m3::kBufX8] == size_t{1024} * 16384 && f8.bytes[m3::kBufXScale] == size_t{1024} * 4);
    EXPECT(f8.total() >= 405 * kMiB && f8.total() <= 410 * kMiB);
    tona::Mistral3Hparams odd = h;
    odd.d = 5100;  // not a multiple of 32: fp8 is not applied, as in Forward
    EXPECT(!m3::m3_fp8_active(odd, true) && m3::m3_fp8_active(h, true));
}

void test_chunk_scales_the_per_token_buffers() {
    const tona::Mistral3Hparams h = shapes_14b();
    const m3::M3Work a = m3::m3_work(h, {512, true, 16});
    const m3::M3Work b = m3::m3_work(h, {2048, true, 16});
    EXPECT(b.bytes[m3::kBufG] == 4 * a.bytes[m3::kBufG]);
    EXPECT(b.bytes[m3::kBufWScratch] == a.bytes[m3::kBufWScratch]);  // per matrix, not per token
    EXPECT(b.total() > 2 * a.total() - 400 * kMiB && b.total() < 4 * a.total());
}

}  // namespace

int main() {
    return tona::test::run("test_cuda_ministral3_work", [] {
        test_buffers_by_hand();
        test_fp8_swaps_the_weight_scratch_for_the_activation_copies();
        test_chunk_scales_the_per_token_buffers();
    });
}
