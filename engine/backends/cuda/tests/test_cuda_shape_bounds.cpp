// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host unit tests for CUDA backend crafted-GGUF shape validation across all model runners and MTP/embedder paths.
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "backends/cuda/models/inkling2/ik_shape_check.h"
#include "backends/cuda/models/kolibri1/plan.h"
#include "backends/cuda/models/ministral3/shape_check.h"
#include "backends/cuda/models/nemotron_h/nh_draft_plan.h"
#include "backends/cuda/models/nemotron_h/nh_plan.h"
#include "backends/cuda/models/qwen3_embed/shape_check.h"
#include "backends/cuda/models/qwen4exp/q4_plan.h"
#include "backends/cuda/q35_shape_check.h"
#include "testing/test_support.h"

namespace {

template <typename Fn>
bool throws_runtime(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::runtime_error&) {
        return true;
    }
}

tona::Hparams valid_q4_hp() {
    tona::Hparams h{};
    h.n_layer = 48;
    h.d = 2560;
    h.n_hc = 4;
    h.hc_rank = 320;
    h.dn_k_heads = 16;
    h.dn_v_heads = 48;
    h.dn_head_dim = 128;
    h.dn_conv = 4;
    h.n_head = 24;
    h.n_head_kv = 2;
    h.head_dim = 256;
    h.rope_dims = 64;
    h.idx_heads = 4;
    h.idx_dim = 128;
    h.idx_block = 4;
    h.idx_top_k = 2048;
    h.n_expert = 512;
    h.n_expert_used = 10;
    h.expert_ff = 768;
    h.shexp_ff = 768;
    h.ple_conv = 4;
    h.ple_ngram = 3;
    h.ple_heads = 16;
    return h;
}

void test_q4_router_and_mtp_bounds() {
    const tona::Hparams base = valid_q4_hp();
    tona::cuda::q4_check_runner_shapes(base, true, 512, 32);

    auto bad = base;
    bad.n_expert = 0;
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_runner_shapes(bad); }));
    bad.n_expert = 513;
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_runner_shapes(bad); }));
    bad = base;
    bad.n_expert_used = 0;
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_runner_shapes(bad); }));
    bad.n_expert_used = 33;
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_runner_shapes(bad); }));
    bad.n_expert = 8;
    bad.n_expert_used = 9;
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_runner_shapes(bad); }));

    EXPECT(throws_runtime([&] { tona::cuda::q4_check_runner_shapes(base, true, 0, 1); }));
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_runner_shapes(base, true, 513, 10); }));
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_runner_shapes(base, true, 512, 0); }));
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_runner_shapes(base, true, 512, 33); }));
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_runner_shapes(base, true, 4, 5); }));
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_mtp_shapes(base, 513, 10); }));
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_mtp_shapes(base, 512, 33); }));
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_mtp_shapes(base, 512, 0); }));
    bad = base;
    bad.d = 4097;
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_mtp_shapes(bad, 512, 10); }));
}

void test_q4_conv_attn_and_ple_bounds() {
    const tona::Hparams base = valid_q4_hp();
    auto ok = base;
    ok.dn_conv = 2;
    tona::cuda::q4_check_runner_shapes(ok);
    ok.dn_conv = 8;
    ok.ple_heads = 32;
    ok.ple_ngram = 8;
    ok.ple_conv = 3;
    tona::cuda::q4_check_runner_shapes(ok);

    auto bad = base;
    bad.dn_conv = 0;
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_runner_shapes(bad); }));
    bad.dn_conv = 1;
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_runner_shapes(bad); }));
    bad.dn_conv = 9;
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_runner_shapes(bad); }));

    bad = base;
    bad.head_dim = 0;
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_runner_shapes(bad); }));
    bad.head_dim = 257;
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_runner_shapes(bad); }));
    bad = base;
    bad.rope_dims = 65;
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_runner_shapes(bad); }));
    bad = base;
    bad.idx_block = 0;
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_runner_shapes(bad); }));
    bad = base;
    bad.ple_heads = 33;
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_ple_shapes(bad); }));
    bad = base;
    bad.ple_conv = 1;
    bad.ple_ngram = 9;
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_ple_shapes(bad); }));
}

void test_q35_shape_bounds() {
    tona::Qwen35Hparams base{};
    base.n_layer = 40;
    base.d = 2048;
    base.dn_conv = 4;
    base.n_head = 16;
    base.n_head_kv = 2;
    base.head_dim = 256;
    base.rope_dims = 64;
    base.n_expert = 256;
    base.n_expert_used = 8;
    tona::cuda::q35_check_shapes(base);

    auto ok = base;
    ok.n_expert = 512;
    ok.n_expert_used = 32;
    ok.dn_conv = 2;
    tona::cuda::q35_check_shapes(ok);
    ok.dn_conv = 8;
    tona::cuda::q35_check_shapes(ok);

    auto bad = base;
    bad.n_expert = 0;
    EXPECT(throws_runtime([&] { tona::cuda::q35_check_shapes(bad); }));
    bad.n_expert = 513;
    EXPECT(throws_runtime([&] { tona::cuda::q35_check_shapes(bad); }));
    bad = base;
    bad.n_expert_used = 0;
    EXPECT(throws_runtime([&] { tona::cuda::q35_check_shapes(bad); }));
    bad.n_expert_used = 33;
    EXPECT(throws_runtime([&] { tona::cuda::q35_check_shapes(bad); }));
    bad.n_expert = 16;
    bad.n_expert_used = 17;
    EXPECT(throws_runtime([&] { tona::cuda::q35_check_shapes(bad); }));
    bad = base;
    bad.dn_conv = 0;
    EXPECT(throws_runtime([&] { tona::cuda::q35_check_shapes(bad); }));
    bad.dn_conv = 1;
    EXPECT(throws_runtime([&] { tona::cuda::q35_check_shapes(bad); }));
    bad.dn_conv = 9;
    EXPECT(throws_runtime([&] { tona::cuda::q35_check_shapes(bad); }));
    bad = base;
    bad.head_dim = 257;
    EXPECT(throws_runtime([&] { tona::cuda::q35_check_shapes(bad); }));
    bad = base;
    bad.rope_dims = 258;
    EXPECT(throws_runtime([&] { tona::cuda::q35_check_shapes(bad); }));
    bad = base;
    bad.n_head_kv = 0;
    EXPECT(throws_runtime([&] { tona::cuda::q35_check_shapes(bad); }));
}

void test_nh_shape_bounds() {
    tona::NemotronHparams base{};
    base.n_layer = 88;
    base.d = 4096;
    base.n_head = 32;
    base.head_dim = 128;
    base.ssm_inner = 8192;
    base.ssm_heads = 128;
    base.ssm_state = 128;
    base.ssm_groups = 8;
    base.ssm_conv = 4;
    base.n_expert_max = 496;

    tona::cuda::NhOffloadPlan plan{};
    plan.max_n_used = 16;
    plan.moe.push_back({10, 496, 16, 2048, 0, 0});

    tona::cuda::NhSeqLayout layout{};
    layout.n_mamba = 40;
    layout.n_attn = 8;
    layout.n_moe = 40;
    layout.attn_kv = {2, 2};
    tona::cuda::nh_check_shapes(base, plan, layout);

    auto ok = base;
    ok.ssm_conv = 2;
    ok.n_expert_max = 512;
    auto ok_plan = plan;
    ok_plan.max_n_used = 32;
    ok_plan.moe[0].n_expert = 512;
    ok_plan.moe[0].n_used = 32;
    tona::cuda::nh_check_shapes(ok, ok_plan, layout);
    ok.ssm_conv = 9;
    tona::cuda::nh_check_shapes(ok, ok_plan, layout);

    auto bad = base;
    bad.ssm_conv = 1;
    EXPECT(throws_runtime([&] { tona::cuda::nh_check_shapes(bad, plan, layout); }));
    bad.ssm_conv = 10;
    EXPECT(throws_runtime([&] { tona::cuda::nh_check_shapes(bad, plan, layout); }));
    bad = base;
    bad.n_expert_max = 513;
    EXPECT(throws_runtime([&] { tona::cuda::nh_check_shapes(bad, plan, layout); }));
    bad = base;
    bad.ssm_groups = 0;
    EXPECT(throws_runtime([&] { tona::cuda::nh_check_shapes(bad, plan, layout); }));

    auto bad_plan = plan;
    bad_plan.max_n_used = 33;
    EXPECT(throws_runtime([&] { tona::cuda::nh_check_shapes(base, bad_plan, layout); }));
    bad_plan = plan;
    bad_plan.moe[0].n_used = 0;
    EXPECT(throws_runtime([&] { tona::cuda::nh_check_shapes(base, bad_plan, layout); }));
    bad_plan.moe[0].n_used = 33;
    EXPECT(throws_runtime([&] { tona::cuda::nh_check_shapes(base, bad_plan, layout); }));
    bad_plan.moe[0].n_expert = 8;
    bad_plan.moe[0].n_used = 9;
    EXPECT(throws_runtime([&] { tona::cuda::nh_check_shapes(base, bad_plan, layout); }));

    auto bad_layout = layout;
    bad_layout.attn_kv = {0};
    EXPECT(throws_runtime([&] { tona::cuda::nh_check_shapes(base, plan, bad_layout); }));
}

void test_kolibri_shape_bounds() {
    using tona::cuda::kolibri::compute_kolibri_seq_layout;
    using tona::cuda::kolibri::kolibri_check_shapes;
    constexpr uint32_t kI32Max = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
    constexpr uint32_t kMaxRing = kI32Max - static_cast<uint32_t>(tona::backend::BMAX);

    tona::Kolibri1Hparams kh{};
    kh.n_layer = 50, kh.d = 2560, kh.n_head = 48, kh.n_head_kv = 4, kh.head_dim = 128, kh.window = 513;
    kh.n_dense = 2, kh.dense_ff = 3584, kh.n_expert = 384, kh.n_expert_used = 6, kh.expert_ff = 512, kh.shexp_ff = 512;
    kh.index_topk = 2048, kh.pool_block = 16, kh.pool_blocks = 1024;
    kolibri_check_shapes(kh);

    auto kbad = kh;
    kbad.d = 0;
    EXPECT(throws_runtime([&] { kolibri_check_shapes(kbad); }));
    kbad = kh;
    kbad.n_expert = 0;
    EXPECT(throws_runtime([&] { kolibri_check_shapes(kbad); }));
    kbad = kh;
    kbad.n_expert_used = 0;
    EXPECT(throws_runtime([&] { kolibri_check_shapes(kbad); }));
    kbad = kh;
    kbad.n_expert = 4;
    kbad.n_expert_used = 6;
    EXPECT(throws_runtime([&] { kolibri_check_shapes(kbad); }));
    kbad = kh;
    kbad.index_topk = std::numeric_limits<uint32_t>::max();
    EXPECT(throws_runtime([&] { kolibri_check_shapes(kbad); }));
    kbad = kh;
    kbad.pool_block = 0;
    EXPECT(throws_runtime([&] { kolibri_check_shapes(kbad); }));
    kbad.pool_block = 1;
    EXPECT(throws_runtime([&] { kolibri_check_shapes(kbad); }));
    kbad.pool_block = kMaxRing + 1u;
    EXPECT(throws_runtime([&] { kolibri_check_shapes(kbad); }));
    kbad.pool_block = 0xFFFFFFF8u;  // would wrap raw_cap = pool_block + BMAX to 0
    EXPECT(throws_runtime([&] { kolibri_check_shapes(kbad); }));
    kbad = kh;
    kbad.pool_blocks = 0;
    EXPECT(throws_runtime([&] { kolibri_check_shapes(kbad); }));
    kbad.pool_blocks = 0x80000000u;
    EXPECT(throws_runtime([&] { kolibri_check_shapes(kbad); }));
    kbad.pool_blocks = kI32Max / 16u + 1u;
    EXPECT(throws_runtime([&] { kolibri_check_shapes(kbad); }));
    kbad = kh;
    kbad.window = 0;
    EXPECT(throws_runtime([&] { kolibri_check_shapes(kbad); }));
    kbad.window = kMaxRing + 1u;
    EXPECT(throws_runtime([&] { kolibri_check_shapes(kbad); }));
    kbad.window = 0xFFFFFFF8u;  // would wrap ring_cap = window + BMAX to 0
    EXPECT(throws_runtime([&] { kolibri_check_shapes(kbad); }));

    auto kok = kh;
    kok.pool_block = 2;
    kok.window = 1;
    kok.pool_blocks = kI32Max / 2u;
    kolibri_check_shapes(kok);
    kok.window = kMaxRing;
    kok.pool_block = kMaxRing;
    kok.pool_blocks = 1;
    kolibri_check_shapes(kok);
    kok.n_layer = 2;
    kok.n_dense = 0;
    kok.is_window = {1, 0};
    kok.kv_source = {0, 1};
    const auto sl = compute_kolibri_seq_layout(kok, 32768);
    EXPECT(sl.ring_cap == std::numeric_limits<int32_t>::max() && sl.raw_cap == std::numeric_limits<int32_t>::max() &&
           sl.max_blk == 2);
}

void test_ik_dspark_swa_bounds() {
    using tona::cuda::ik_check_dspark_swa;
    constexpr int32_t kMaxSwa = std::numeric_limits<int32_t>::max() - 16;
    EXPECT(ik_check_dspark_swa(0) == 0);
    EXPECT(ik_check_dspark_swa(1, true) == 1);
    EXPECT(ik_check_dspark_swa(128, true) == 128);
    EXPECT(ik_check_dspark_swa(static_cast<uint64_t>(kMaxSwa)) == kMaxSwa);
    EXPECT(ik_check_dspark_swa(static_cast<uint64_t>(kMaxSwa), true) == kMaxSwa);

    EXPECT(throws_runtime([] { (void)ik_check_dspark_swa(0x7FFFFFF0u); }));
    EXPECT(throws_runtime([] { (void)ik_check_dspark_swa(0x7FFFFFF0u, true); }));
    EXPECT(throws_runtime([] { (void)ik_check_dspark_swa(0xFFFFFFFFu); }));
    EXPECT(throws_runtime([] { (void)ik_check_dspark_swa(uint64_t{1} << 32); }));
    EXPECT(throws_runtime([] { (void)ik_check_dspark_swa(0, true); }));
}

void test_sibling_model_shape_bounds() {
    using tona::cuda::ministral3::m3_check_matrix_q8_align;
    using tona::cuda::ministral3::m3_check_shapes;
    using tona::cuda::ministral3::m3_q8_aligned;
    using tona::cuda::ministral3::m3_type_needs_q8;

    tona::Mistral3Hparams m3{};
    m3.n_layer = 40, m3.d = 5120, m3.d_ff = 16384, m3.n_head = 32, m3.n_head_kv = 8;
    m3.head_dim = 128, m3.n_rot = 64, m3.vocab = 131072;
    m3_check_shapes(m3);
    m3.head_dim = 127;
    EXPECT(throws_runtime([&] { m3_check_shapes(m3); }));

    EXPECT(!m3_q8_aligned(0) && !m3_q8_aligned(16) && !m3_q8_aligned(48) && m3_q8_aligned(32) && m3_q8_aligned(5120));
    for (uint32_t ft : {0u, 1u, 30u}) {
        EXPECT(!m3_type_needs_q8(ft));
        m3_check_matrix_q8_align(ft, 16);
        m3_check_matrix_q8_align(ft, 48);
    }
    for (uint32_t qt : {8u, 12u, 14u, 21u, 40u}) {
        EXPECT(m3_type_needs_q8(qt));
        m3_check_matrix_q8_align(qt, 32);
        m3_check_matrix_q8_align(qt, 5120);
        EXPECT(throws_runtime([&] { m3_check_matrix_q8_align(qt, 16); }));
        EXPECT(throws_runtime([&] { m3_check_matrix_q8_align(qt, 48); }));
    }

    tona::qwen3_embed::Dims em{};
    em.d = 4096, em.n_head = 32, em.n_head_kv = 8, em.head_dim = 128, em.ff = 12288;
    tona::qwen3_embed::cu::check_cuda_embed_shapes(em);
    auto ebad = em;
    ebad.n_head_kv = 0;
    EXPECT(throws_runtime([&] { tona::qwen3_embed::cu::check_cuda_embed_shapes(ebad); }));
    ebad = em;
    ebad.n_head = 0;
    EXPECT(throws_runtime([&] { tona::qwen3_embed::cu::check_cuda_embed_shapes(ebad); }));
    ebad = em;
    ebad.d = 0;
    EXPECT(throws_runtime([&] { tona::qwen3_embed::cu::check_cuda_embed_shapes(ebad); }));
    ebad = em;
    ebad.d = 4224;
    EXPECT(throws_runtime([&] { tona::qwen3_embed::cu::check_cuda_embed_shapes(ebad); }));
}

void test_q4_qsa_and_prefill_bounds() {
    const tona::Hparams base = valid_q4_hp();
    auto ok = base;
    ok.idx_block = 1;
    ok.idx_top_k = 1;
    tona::cuda::q4_check_runner_shapes(ok);
    ok.idx_block = 256;
    ok.idx_top_k = 256;
    tona::cuda::q4_check_runner_shapes(ok);
    ok.idx_block = 4;
    ok.idx_top_k = static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) - 4;
    tona::cuda::q4_check_qsa_shapes(ok);

    auto bad = base;
    bad.idx_block = 257;
    bad.idx_top_k = 2048;
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_qsa_shapes(bad); }));
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_runner_shapes(bad); }));
    bad = base;
    bad.idx_block = 4;
    bad.idx_top_k = 0;
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_qsa_shapes(bad); }));
    bad.idx_top_k = 3;
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_qsa_shapes(bad); }));
    bad.idx_block = 256;
    bad.idx_top_k = 255;
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_qsa_shapes(bad); }));
    bad = base;
    bad.idx_block = 1;
    bad.idx_top_k = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_qsa_shapes(bad); }));
    bad.idx_block = 4;
    bad.idx_top_k = std::numeric_limits<uint32_t>::max();
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_qsa_shapes(bad); }));
    bad = base;
    bad.hc_rank = 0;
    EXPECT(throws_runtime([&] { tona::cuda::q4_check_runner_shapes(bad); }));

    const size_t base_ch = 2 * static_cast<size_t>(base.dn_k_dim()) + base.dn_v_dim();
    const size_t base_hcd = static_cast<size_t>(base.n_hc) * base.d;
    EXPECT(tona::cuda::q4_prefill_dn_qkv_cols(base) == std::max(base_ch, base_hcd));
    EXPECT(tona::cuda::q4_prefill_max_in_cols(base) == base_hcd);
    EXPECT(tona::cuda::q4_prefill_router_cols(base) == base.n_expert);

    auto wide = base;
    wide.hc_rank = 16384;  // exceeds max(ch, hcd), max_in, and n_expert
    EXPECT(tona::cuda::q4_prefill_dn_qkv_cols(wide) == 16384u);
    EXPECT(tona::cuda::q4_prefill_max_in_cols(wide) == 16384u);
    EXPECT(tona::cuda::q4_prefill_router_cols(wide) == 16384u);
    EXPECT(tona::cuda::estimate_q4_prefill_pool_bytes(wide, 64, 4096, 1024, 1) >
           tona::cuda::estimate_q4_prefill_pool_bytes(base, 64, 4096, 1024, 1));
}

void test_lilicorr_dim_bounds() {
    tona::ref::LiLiCorrParams base{};
    base.n_embd = 4096;
    base.block_size = 8;
    base.hidden = 512;
    base.top_k = 8;
    base.heads = 8;
    base.layers = 2;
    base.factor_dim = 128;
    base.mlp_hidden = 1024;
    tona::cuda::check_lilicorr_dims(base, 131072);
    tona::cuda::check_lilicorr_dims(base, base.top_k);

    EXPECT(throws_runtime([&] { tona::cuda::check_lilicorr_dims(base, 0); }));
    EXPECT(throws_runtime([&] { tona::cuda::check_lilicorr_dims(base, -1); }));
    EXPECT(throws_runtime([&] { tona::cuda::check_lilicorr_dims(base, base.top_k - 1); }));
    EXPECT(throws_runtime(
        [&] { tona::cuda::check_lilicorr_dims(base, static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1); }));

    auto bad = base;
    bad.block_size = 1;
    EXPECT(throws_runtime([&] { tona::cuda::check_lilicorr_dims(bad, 131072); }));
    bad.block_size = std::numeric_limits<int64_t>::max();
    EXPECT(throws_runtime([&] { tona::cuda::check_lilicorr_dims(bad, 131072); }));
    bad = base;
    bad.top_k = 0;
    EXPECT(throws_runtime([&] { tona::cuda::check_lilicorr_dims(bad, 131072); }));
    bad.top_k = 17;
    EXPECT(throws_runtime([&] { tona::cuda::check_lilicorr_dims(bad, 131072); }));
    bad = base;
    bad.block_size = 6;
    bad.top_k = 13;  // 5 * 13 = 65 > 64
    EXPECT(throws_runtime([&] { tona::cuda::check_lilicorr_dims(bad, 131072); }));
    bad = base;
    bad.heads = 0;
    EXPECT(throws_runtime([&] { tona::cuda::check_lilicorr_dims(bad, 131072); }));
    bad.heads = 3;
    EXPECT(throws_runtime([&] { tona::cuda::check_lilicorr_dims(bad, 131072); }));
    bad = base;
    bad.n_embd = 0;
    EXPECT(throws_runtime([&] { tona::cuda::check_lilicorr_dims(bad, 131072); }));
    bad = base;
    bad.layers = -1;
    EXPECT(throws_runtime([&] { tona::cuda::check_lilicorr_dims(bad, 131072); }));
}

}  // namespace

int main() {
    return tona::test::run("cuda_shape_bounds", [] {
        test_q4_router_and_mtp_bounds();
        test_q4_conv_attn_and_ple_bounds();
        test_q4_qsa_and_prefill_bounds();
        test_q35_shape_bounds();
        test_nh_shape_bounds();
        test_lilicorr_dim_bounds();
        test_kolibri_shape_bounds();
        test_ik_dspark_swa_bounds();
        test_sibling_model_shape_bounds();
    });
}
