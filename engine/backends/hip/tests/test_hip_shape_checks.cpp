// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host unit tests for HIP inkling, DSpark, mistral3, kolibri1, and qwen4exp static kernel shape validation.
#include <climits>
#include <stdexcept>
#include <vector>

#include "backends/hip/models/kolibri1/shape_check.h"
#include "backends/hip/models/ministral3/shape_check.h"
#include "backends/hip/models/qwen4exp/shape_check.h"
#include "backends/hip/runtime/inkling/shape_check.h"
#include "testing/test_support.h"

namespace {

template <class Fn>
bool throws_runtime(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::runtime_error&) {
        return true;
    }
}

tona::Inkling2Hparams stock_inkling_hp() {
    tona::Inkling2Hparams h{};
    h.n_layer = 24;
    h.d = 2304;
    h.vocab = 201024;
    h.vocab_real = 200058;
    h.n_head = 24;
    h.n_head_kv = 8;
    h.head_dim = 128;
    h.conv = 4;
    h.rel = 16;
    h.n_expert = 128;
    h.n_used = 8;
    h.expert_ff = 1152;
    h.res_block = 6;
    h.loop_start = 6;
    h.loop_end = 18;
    h.loop_count = 3;
    h.gate_rank = 64;
    return h;
}

tona::gpu::inkling::DsparkShape stock_dspark() {
    tona::gpu::inkling::DsparkShape s{};
    s.n_layer = 3;
    s.n_targets = 4;
    s.d = 2304;
    s.target_d = 2304;
    s.ff = 4608;
    s.nh = 24;
    s.nkv = 8;
    s.hd = 128;
    s.swa = 1024;
    s.rank = 128;
    s.markov_w1_rows = 201024;
    s.markov_w1_type = 30;
    s.vocab_real = 200058;
    return s;
}

tona::Mistral3Hparams stock_m3_hp() {
    tona::Mistral3Hparams h{};
    h.n_layer = 40;
    h.d = 5120;
    h.d_ff = 16384;
    h.n_head = 32;
    h.n_head_kv = 8;
    h.head_dim = 128;
    h.n_rot = 128;
    h.vocab = 131072;
    return h;
}

void test_hip_inkling_attn_shapes() {
    using tona::gpu::inkling::check_forward_shapes;
    const auto base = stock_inkling_hp();
    check_forward_shapes(base);

    auto h = base;
    h.d = 3072;
    check_forward_shapes(h);
    h.d = 3073;
    EXPECT(throws_runtime([&] { check_forward_shapes(h); }));
    h.d = 0;
    EXPECT(throws_runtime([&] { check_forward_shapes(h); }));

    h = base;
    h.vocab_real = h.vocab + 1;
    EXPECT(throws_runtime([&] { check_forward_shapes(h); }));

    h = base;
    h.n_head = 25;
    EXPECT(throws_runtime([&] { check_forward_shapes(h); }));

    h = base;
    h.head_dim = 64;
    EXPECT(throws_runtime([&] { check_forward_shapes(h); }));

    h = base;
    h.conv = 9;
    EXPECT(throws_runtime([&] { check_forward_shapes(h); }));

    h = base;
    h.rel = 33;
    EXPECT(throws_runtime([&] { check_forward_shapes(h); }));
}

void test_hip_inkling_moe_loop_shapes() {
    using tona::gpu::inkling::check_forward_shapes;
    const auto base = stock_inkling_hp();

    auto h = base;
    h.n_expert = 129;
    EXPECT(throws_runtime([&] { check_forward_shapes(h); }));

    h = base;
    h.n_used = 33;
    EXPECT(throws_runtime([&] { check_forward_shapes(h); }));

    h = base;
    h.expert_ff = 0;
    EXPECT(throws_runtime([&] { check_forward_shapes(h); }));

    h = base;
    h.res_block = 0;
    EXPECT(throws_runtime([&] { check_forward_shapes(h); }));

    h = base;
    h.res_block = 1;
    EXPECT(throws_runtime([&] { check_forward_shapes(h); }));

    h = base;
    h.loop_start = 20;
    EXPECT(throws_runtime([&] { check_forward_shapes(h); }));
}

void test_hip_dspark_shapes() {
    using tona::gpu::inkling::check_dspark_shapes;
    const auto base = stock_dspark();
    check_dspark_shapes(base);

    auto s = base;
    s.n_layer = 2;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));

    s = base;
    s.d = 0;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));

    s = base;
    s.d = 2300;
    s.target_d = 2300;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));

    s = base;
    s.ff = 4600;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));

    s = base;
    s.target_d = 1024;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));

    s = base;
    s.nkv = 0;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));

    s = base;
    s.hd = 64;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));

    s = base;
    s.markov_w1_type = 0;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));

    s = base;
    s.rank = 257;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));

    s = base;
    s.rank = 96;
    check_dspark_shapes(s);
    s.rank = 16;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));

    s = base;
    s.swa = 0;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));

    s = base;
    s.swa = -1;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));

    s = base;
    s.swa = tona::gpu::inkling::kDsparkMaxSwa + 1;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));

    s = base;
    s.markov_w1_rows = s.vocab_real - 1;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));

    // Quant type guards for DSpark Markov head (float matvec) and layer projections (Q8 batch + GEMM).
    using tona::gpu::inkling::dspark_float_matvec_type_ok;
    using tona::gpu::inkling::dspark_layer_mat_type_ok;
    EXPECT(dspark_float_matvec_type_ok(30) && dspark_float_matvec_type_ok(8));
    EXPECT(!dspark_float_matvec_type_ok(40) && !dspark_float_matvec_type_ok(16) && !dspark_float_matvec_type_ok(2));
    EXPECT(dspark_layer_mat_type_ok(8) && dspark_layer_mat_type_ok(16) && dspark_layer_mat_type_ok(30));
    EXPECT(!dspark_layer_mat_type_ok(40) && !dspark_layer_mat_type_ok(29) && !dspark_layer_mat_type_ok(1019));
}

void test_hip_dspark_scratch_layout() {
    using tona::gpu::inkling::dspark_scratch_layout;

    // Stock: FF (4608) > QD (3072) > D (2304), chunk * D dominates xh_elems.
    const auto stock = dspark_scratch_layout(2304, 24 * 128, 4608, 512, 8);
    EXPECT(stock.max_k == 4608);
    EXPECT(stock.xh_elems == 512 * 2304);
    EXPECT(stock.xq_bytes == 8 * 4608);
    EXPECT(stock.xm_count == 8 * (4608 / 32));

    // ff < nh * hd: QD (24 * 128 = 3072) must govern xq_, xm_, and xh_.
    const auto wide_q = dspark_scratch_layout(1024, 24 * 128, 1024, 8, 8);
    EXPECT(wide_q.max_k == 3072);
    EXPECT(wide_q.xh_elems == 8 * 3072);
    EXPECT(wide_q.xq_bytes == 8 * 3072);
    EXPECT(wide_q.xm_count == 8 * (3072 / 32));

    // ff < d: D (2304) must govern xq_, xm_, and xh_.
    const auto narrow_ff = dspark_scratch_layout(2304, 1024, 512, 4, 8);
    EXPECT(narrow_ff.max_k == 2304);
    EXPECT(narrow_ff.xh_elems == 8 * 2304);
    EXPECT(narrow_ff.xq_bytes == 8 * 2304);
    EXPECT(narrow_ff.xm_count == 8 * (2304 / 32));

    // Non-32-aligned ff: xm_count rounds up ((max_k + 31) / 32).
    const auto unaligned = dspark_scratch_layout(100, 128, 130, 1, 8);
    EXPECT(unaligned.max_k == 130);
    EXPECT(unaligned.xq_bytes == 8 * 130);
    EXPECT(unaligned.xm_count == 8 * 5);
}

void test_hip_dspark_inject_window() {
    using tona::gpu::inkling::dspark_inject_window;

    // Full-attention layer (ring == 0): inject all tokens unchanged.
    const auto full = dspark_inject_window(2048, 300, 0);
    EXPECT(full.off == 0 && full.count == 2048 && full.pos == 300);

    // SWA layer with n < ring and n == ring: no overlap, inject all tokens unchanged.
    const auto under = dspark_inject_window(512, 700, 1032);
    EXPECT(under.off == 0 && under.count == 512 && under.pos == 700);
    const auto exact = dspark_inject_window(1032, 100, 1032);
    EXPECT(exact.off == 0 && exact.count == 1032 && exact.pos == 100);

    // SWA layer with n > ring: keep only the trailing ring tokens so every mapped cell is unique
    // and matches sequential injection.
    const int n = 2048, ring = 1032;
    const int64_t pos0 = 500;
    const auto clamped = dspark_inject_window(n, pos0, ring);
    EXPECT(clamped.off == n - ring && clamped.count == ring && clamped.pos == pos0 + (n - ring));

    std::vector<int> seq_ring(ring, -1);
    for (int t = 0; t < n; t++) seq_ring[(pos0 + t) % ring] = t;

    std::vector<int> par_ring(ring, -1);
    std::vector<int> writes(ring, 0);
    for (int t = 0; t < clamped.count; t++) {
        const int64_t cell = (clamped.pos + t) % ring;
        writes[cell]++;
        par_ring[cell] = clamped.off + t;
    }
    for (int c = 0; c < ring; c++) {
        EXPECT(writes[c] == 1);
        EXPECT(par_ring[c] == seq_ring[c]);
    }
}

void test_hip_ministral3_shapes() {
    using tona::gpu::ministral3::m3_check_shapes;
    const auto base = stock_m3_hp();
    m3_check_shapes(base);

    auto h = base;
    h.d = 0;
    EXPECT(throws_runtime([&] { m3_check_shapes(h); }));

    h = base;
    h.n_head_kv = 0;
    EXPECT(throws_runtime([&] { m3_check_shapes(h); }));

    h = base;
    h.head_dim = 192;
    EXPECT(throws_runtime([&] { m3_check_shapes(h); }));

    h = base;
    h.head_dim = 63;
    h.n_rot = 62;
    EXPECT(throws_runtime([&] { m3_check_shapes(h); }));

    h = base;
    h.n_rot = 258;
    EXPECT(throws_runtime([&] { m3_check_shapes(h); }));

    h = base;
    h.n_rot = 63;
    EXPECT(throws_runtime([&] { m3_check_shapes(h); }));
}

tona::Kolibri1Hparams stock_kolibri1_hp() {
    tona::Kolibri1Hparams h{};
    h.n_layer = 50;
    h.d = 2560;
    h.n_head = 48;
    h.n_head_kv = 4;
    h.head_dim = 128;
    h.window = 513;
    h.n_dense = 2;
    h.dense_ff = 3584;
    h.n_expert = 384;
    h.n_expert_used = 6;
    h.expert_ff = 512;
    h.shexp_ff = 512;
    h.index_topk = 2048;
    h.pool_block = 16;
    h.pool_blocks = 1024;
    return h;
}

void test_hip_kolibri1_shapes() {
    using tona::gpu::kolibri1_scores_stride;
    using tona::gpu::kolibri1_shapes_ok;
    const auto base = stock_kolibri1_hp();
    EXPECT(kolibri1_shapes_ok(base, 384));

    // pool_block == 0 or 1 would write sc[max_ctx] OOB at full context (n_blk = n / pool_block + 1).
    auto h = base;
    h.pool_block = 0;
    EXPECT(!kolibri1_shapes_ok(h, 384));
    h.pool_block = 1;
    EXPECT(!kolibri1_shapes_ok(h, 384));
    h.pool_block = 2;
    EXPECT(kolibri1_shapes_ok(h, 384));

    // With pool_block >= 2, max_ctx / pool_block + 1 <= max_ctx for every positive context length.
    for (const int64_t ctx : {int64_t{1}, int64_t{2}, int64_t{3}, int64_t{16384}, int64_t{262144}}) {
        EXPECT(kolibri1_scores_stride(ctx, 2) == ctx);
        EXPECT(kolibri1_scores_stride(ctx, 16) == ctx);
    }
    EXPECT(kolibri1_scores_stride(4096, 1) == 4097);

    // Overflow in index_topk + N_SINK + N_RECENT, pool_block + BMAX, pool_blocks * pool_block, and
    // n_expert_used * BMAX.
    h = base;
    h.index_topk = 0;
    EXPECT(!kolibri1_shapes_ok(h, 384));
    h.index_topk = UINT32_MAX - 10u;
    EXPECT(!kolibri1_shapes_ok(h, 384));

    h = base;
    h.pool_blocks = 0;
    EXPECT(!kolibri1_shapes_ok(h, 384));
    h.pool_blocks = 1;
    h.pool_block = static_cast<uint32_t>(INT32_MAX - tona::backend::BMAX);
    EXPECT(kolibri1_shapes_ok(h, 384));
    h.pool_block = static_cast<uint32_t>(INT32_MAX - tona::backend::BMAX) + 1u;
    EXPECT(!kolibri1_shapes_ok(h, 384));
    h.pool_blocks = 0x40000000u;
    h.pool_block = 4;
    EXPECT(!kolibri1_shapes_ok(h, 384));

    h = base;
    h.n_expert_used = 0x20000001u;
    EXPECT(!kolibri1_shapes_ok(h, 384));

    h = base;
    h.n_head_kv = 0;
    EXPECT(!kolibri1_shapes_ok(h, 384));
    h.n_head_kv = 5;
    EXPECT(!kolibri1_shapes_ok(h, 384));
}

tona::Hparams stock_qwen4exp_hp() {
    tona::Hparams h{};
    h.n_layer = 48;
    h.d = 2560;
    h.n_hc = 4;
    h.hc_rank = 320;
    h.dn_head_dim = 128;
    h.n_head = 24;
    h.n_head_kv = 2;
    h.head_dim = 256;
    h.rope_dims = 64;
    h.idx_dim = 128;
    h.idx_block = 4;
    h.idx_top_k = 2048;
    h.n_expert = 256;
    h.n_expert_used = 8;
    h.expert_ff = 512;
    h.shexp_ff = 512;
    h.ple_layer = 0;
    return h;
}

void test_hip_qwen4exp_shapes() {
    using tona::gpu::qwen4exp_attention_shapes_ok;
    using tona::gpu::qwen4exp_fixed_shapes_ok;
    using tona::gpu::qwen4exp_mix_fused_fits;
    const auto base = stock_qwen4exp_hp();
    EXPECT(qwen4exp_fixed_shapes_ok(base, 256));
    EXPECT(qwen4exp_attention_shapes_ok(base));

    // idx_block must be in [1, kMegaRawRing] (16).
    auto h = base;
    h.idx_block = 0;
    EXPECT(!qwen4exp_attention_shapes_ok(h));
    h.idx_block = 16;
    EXPECT(qwen4exp_attention_shapes_ok(h));
    h.idx_block = 17;
    EXPECT(!qwen4exp_attention_shapes_ok(h));

    // idx_top_k < idx_block would yield n_top == 0 in op_topk / k_topk and uninitialized LDS pick.
    h = base;
    h.idx_block = 8;
    h.idx_top_k = 7;
    EXPECT(!qwen4exp_attention_shapes_ok(h));
    h.idx_top_k = 8;
    EXPECT(qwen4exp_attention_shapes_ok(h));

    // uint32 wraparound in idx_top_k + idx_block - 1 must be rejected, and exact MAX_CELLS boundary checked.
    h = base;
    h.idx_block = 4;
    h.idx_top_k = UINT32_MAX - 1u;
    EXPECT(!qwen4exp_attention_shapes_ok(h));
    h.idx_top_k = 4093;
    EXPECT(qwen4exp_attention_shapes_ok(h));
    h.idx_top_k = 4094;
    EXPECT(!qwen4exp_attention_shapes_ok(h));

    // GQA head divisibility and zero-head guards.
    h = base;
    h.n_head_kv = 0;
    EXPECT(!qwen4exp_attention_shapes_ok(h));
    h.n_head_kv = 5;
    EXPECT(!qwen4exp_attention_shapes_ok(h));
    h.n_head = 34;
    h.n_head_kv = 2;
    EXPECT(!qwen4exp_attention_shapes_ok(h));

    // Sibling hc_rank workspace bounds: fused gr.up + mix requires n_hc * hc_rank <= 3 * EB * expert_ff.
    EXPECT(qwen4exp_mix_fused_fits(4, 2560, 320, 512, 8));
    EXPECT(qwen4exp_mix_fused_fits(4, 2560, 384, 64, 8));
    EXPECT(!qwen4exp_mix_fused_fits(4, 2560, 385, 64, 8));
    EXPECT(!qwen4exp_mix_fused_fits(4, 2560, 0, 512, 8));

    h = base;
    h.n_hc = 0;
    EXPECT(!qwen4exp_fixed_shapes_ok(h, 256));
    h = base;
    h.d = 32;
    h.expert_ff = 32;
    h.shexp_ff = 32;
    h.hc_rank = 24 * 32 * 32;
    EXPECT(qwen4exp_fixed_shapes_ok(h, 256));
    h.hc_rank = 24 * 32 * 32 + 32;
    EXPECT(!qwen4exp_fixed_shapes_ok(h, 256));
}

}  // namespace

int main() {
    return tona::test::run("hip_shape_checks", [] {
        test_hip_inkling_attn_shapes();
        test_hip_inkling_moe_loop_shapes();
        test_hip_dspark_shapes();
        test_hip_dspark_scratch_layout();
        test_hip_dspark_inject_window();
        test_hip_ministral3_shapes();
        test_hip_kolibri1_shapes();
        test_hip_qwen4exp_shapes();
    });
}
