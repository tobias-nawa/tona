// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host unit tests for Metal per-model shape validation headers against static .metal kernel bounds.
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

#include "backends/metal/matmul_policy.h"
#include "backends/metal/models/granite_docling/shape_check.h"
#include "backends/metal/models/kolibri1/shape_check.h"
#include "backends/metal/models/ministral3/shape_check.h"
#include "backends/metal/models/nemotron_h/shape_check.h"
#include "backends/metal/models/qwen35moe/shape_check.h"
#include "backends/metal/models/qwen4exp/shape_check.h"
#include "backends/metal/tests/test_metal_policy_checks.h"

namespace {

int g_fail = 0;

#define EXPECT(cond)                                                             \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

template <typename Fn>
bool throws_runtime(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::runtime_error&) {
        return true;
    }
}

template <typename T, typename Check, typename Mutate>
void expect_bad(const T& base, Check&& check, Mutate&& mutate) {
    T v = base;
    mutate(v);
    EXPECT(throws_runtime([&] { check(v); }));
}

tona::Hparams stock_qwen4exp() {
    tona::Hparams h{};
    h.n_layer = 40;
    h.d = 2048;
    h.n_hc = 4;
    h.dn_k_heads = 16;
    h.dn_v_heads = 32;
    h.dn_head_dim = 128;
    h.dn_conv = 4;
    h.full_attn_interval = 4;
    h.n_head = 16;
    h.n_head_kv = 2;
    h.head_dim = 256;
    h.idx_heads = 4;
    h.idx_dim = 128;
    h.idx_block = 8;
    h.idx_top_k = 2048;
    h.rope_dims = 64;
    h.rope_base = 1000000.0f;
    h.n_expert = 128;
    h.n_expert_used = 8;
    h.ple_heads = 2;
    h.ple_dim = 64;
    return h;
}

void test_qwen4exp_shapes() {
    using tona::Hparams;
    using tona::metal::check_qwen4exp_shapes;
    const Hparams base = stock_qwen4exp();
    check_qwen4exp_shapes(base);

    for (uint32_t k : {2u, 3u, 4u}) {
        Hparams ok = base;
        ok.dn_conv = k;
        check_qwen4exp_shapes(ok);
    }
    Hparams ok = base;
    ok.head_dim = 128;
    ok.idx_dim = 512;
    ok.idx_top_k = ok.idx_block;
    ok.rope_dims = 128;
    ok.n_expert = 1024;
    check_qwen4exp_shapes(ok);

    auto bad = [&](auto mut) { expect_bad(base, check_qwen4exp_shapes, mut); };
    bad([](Hparams& h) { h.n_layer = 0; });
    bad([](Hparams& h) { h.d = 0; });
    bad([](Hparams& h) { h.n_hc = 0; });
    bad([](Hparams& h) { h.full_attn_interval = 0; });
    bad([](Hparams& h) { h.dn_head_dim = 64; });
    bad([](Hparams& h) { h.dn_conv = 0; });
    bad([](Hparams& h) { h.dn_conv = 1; });
    bad([](Hparams& h) { h.dn_conv = 5; });
    bad([](Hparams& h) { h.dn_k_heads = 0; });
    bad([](Hparams& h) { h.dn_v_heads = 0; });
    bad([](Hparams& h) { h.n_head = 0; });
    bad([](Hparams& h) { h.n_head_kv = 0; });
    bad([](Hparams& h) { h.n_head = 15; });
    bad([](Hparams& h) { h.head_dim = 0; });
    bad([](Hparams& h) { h.head_dim = 192; });
    bad([](Hparams& h) { h.idx_dim = 0; });
    bad([](Hparams& h) { h.idx_dim = 12; });
    bad([](Hparams& h) { h.idx_dim = 520; });
    bad([](Hparams& h) { h.idx_block = 0; });
    bad([](Hparams& h) { h.idx_top_k = 0; });
    bad([](Hparams& h) { h.idx_top_k = h.idx_block - 1; });
    bad([](Hparams& h) { h.rope_dims = 0; });
    bad([](Hparams& h) { h.rope_dims = 63; });
    bad([](Hparams& h) { h.rope_dims = 130; });
    bad([](Hparams& h) { h.head_dim = 128, h.idx_dim = 256, h.rope_dims = 130; });
    bad([](Hparams& h) { h.idx_top_k = tona::metal::ATTN_MAX_CELLS; });
    bad([](Hparams& h) { h.idx_top_k = std::numeric_limits<uint32_t>::max(); });
    bad([](Hparams& h) { h.n_expert = 0; });
    bad([](Hparams& h) { h.n_expert = 1025; });
    bad([](Hparams& h) { h.n_expert_used = 0; });
    bad([](Hparams& h) { h.n_expert_used = h.n_expert + 1; });
    bad([](Hparams& h) { h.ple_heads = 64, h.ple_dim = 64; });
}

void test_qwen4exp_mtp_shapes() {
    using tona::Hparams;
    using tona::metal::check_qwen4exp_mtp_shapes;
    using tona::metal::Qwen4MtpShape;
    const Hparams h = stock_qwen4exp();
    const Qwen4MtpShape base{h.n_expert, h.n_expert_used, h.rope_base};
    check_qwen4exp_mtp_shapes(h, base);

    check_qwen4exp_mtp_shapes(h, {1024u, h.n_expert_used, h.rope_base});
    check_qwen4exp_mtp_shapes(h, {h.n_expert_used, h.n_expert_used, h.rope_base});

    auto bad = [&](auto mut) {
        expect_bad(base, [&](const Qwen4MtpShape& m) { check_qwen4exp_mtp_shapes(h, m); }, mut);
    };
    bad([](Qwen4MtpShape& m) { m.n_expert = 0; });
    bad([](Qwen4MtpShape& m) { m.n_expert = 1025; });
    bad([](Qwen4MtpShape& m) { m.n_used = 0; });
    bad([](Qwen4MtpShape& m) { m.n_expert = 4; });  // n_used (8) > n_expert (4) even while matching h.n_expert_used
    bad([](Qwen4MtpShape& m) { m.n_used = 4; });    // n_used != h.n_expert_used
    bad([](Qwen4MtpShape& m) { m.rope_base = 10000.0f; });

    Hparams h_zero = h;
    h_zero.n_expert_used = 0;
    EXPECT(throws_runtime([&] { check_qwen4exp_mtp_shapes(h_zero, {128u, 0u, h.rope_base}); }));
}

void test_qwen35moe_shapes() {
    using tona::Qwen35Hparams;
    using tona::metal::q35::check_shapes;
    Qwen35Hparams base{};
    base.n_layer = 40;
    base.d = 2048;
    base.dn_k_heads = 16;
    base.dn_v_heads = 32;
    base.dn_head_dim = 128;
    base.dn_conv = 4;
    base.full_attn_interval = 4;
    base.n_head = 16;
    base.n_head_kv = 2;
    base.head_dim = 256;
    base.rope_dims = 64;
    base.n_expert = 256;
    base.n_expert_used = 8;
    check_shapes(base);

    for (uint32_t k : {2u, 3u, 4u}) {
        Qwen35Hparams ok = base;
        ok.dn_conv = k;
        check_shapes(ok);
    }
    Qwen35Hparams ok = base;
    ok.n_head = 64;
    ok.n_head_kv = 2;
    ok.n_expert = 1024;
    ok.rope_dims = 256;
    check_shapes(ok);

    auto bad = [&](auto mut) { expect_bad(base, check_shapes, mut); };
    bad([](Qwen35Hparams& h) { h.n_layer = 0; });
    bad([](Qwen35Hparams& h) { h.d = 0; });
    bad([](Qwen35Hparams& h) { h.full_attn_interval = 0; });
    bad([](Qwen35Hparams& h) { h.dn_head_dim = 64; });
    bad([](Qwen35Hparams& h) { h.dn_conv = 0; });
    bad([](Qwen35Hparams& h) { h.dn_conv = 1; });
    bad([](Qwen35Hparams& h) { h.dn_conv = 5; });
    bad([](Qwen35Hparams& h) { h.dn_k_heads = 0; });
    bad([](Qwen35Hparams& h) { h.dn_v_heads = 0; });
    bad([](Qwen35Hparams& h) { h.head_dim = 128; });
    bad([](Qwen35Hparams& h) { h.n_head = 0; });
    bad([](Qwen35Hparams& h) { h.n_head_kv = 0; });
    bad([](Qwen35Hparams& h) { h.n_head = 15; });
    bad([](Qwen35Hparams& h) { h.n_head = 33, h.n_head_kv = 1; });
    bad([](Qwen35Hparams& h) { h.rope_dims = 0; });
    bad([](Qwen35Hparams& h) { h.rope_dims = 63; });
    bad([](Qwen35Hparams& h) { h.rope_dims = 258; });
    bad([](Qwen35Hparams& h) { h.n_expert = 0; });
    bad([](Qwen35Hparams& h) { h.n_expert = 1025; });
    bad([](Qwen35Hparams& h) { h.n_expert_used = 0; });
    bad([](Qwen35Hparams& h) { h.n_expert_used = h.n_expert + 1; });
}

void test_nemotron_h_shapes() {
    using tona::BoltBlockKind;
    using tona::NemotronHparams;
    using tona::NemotronLayer;
    using tona::metal::nh::check_shapes;

    struct NhCase {
        NemotronHparams h{};
        std::vector<NemotronLayer> layers;
    };
    NhCase base;
    base.h.n_layer = 3;
    base.h.d = 2688;
    base.h.head_dim = 128;
    base.h.n_head = 32;
    base.h.ssm_inner = 4096;
    base.h.ssm_heads = 64;
    base.h.ssm_groups = 8;
    base.h.ssm_state = 128;
    base.h.ssm_conv = 4;
    base.h.latent = 1024;
    NemotronLayer l_ssm{};
    l_ssm.kind = BoltBlockKind::Mamba2;
    NemotronLayer l_attn{};
    l_attn.kind = BoltBlockKind::Attention;
    l_attn.n_kv = 8;
    NemotronLayer l_moe{};
    l_moe.kind = BoltBlockKind::Moe;
    l_moe.n_expert = 128;
    l_moe.n_used = 6;
    base.layers = {l_ssm, l_attn, l_moe};
    check_shapes(base.h, base.layers);

    NhCase ok = base;
    ok.h.ssm_conv = 2;
    ok.layers[1].n_kv = 1;
    ok.layers[2].n_expert = 1024;
    check_shapes(ok.h, ok.layers);

    auto run = [](const NhCase& c) { check_shapes(c.h, c.layers); };
    auto bad = [&](auto mut) { expect_bad(base, run, mut); };
    bad([](NhCase& c) { c.h.n_layer = 0; });
    bad([](NhCase& c) { c.h.d = 0; });
    bad([](NhCase& c) { c.h.n_head = 0; });
    bad([](NhCase& c) { c.h.head_dim = 64; });
    bad([](NhCase& c) { c.h.latent = 0; });
    bad([](NhCase& c) { c.h.ssm_state = 64; });
    bad([](NhCase& c) { c.h.ssm_conv = 1; });
    bad([](NhCase& c) { c.h.ssm_conv = 5; });
    bad([](NhCase& c) { c.h.ssm_heads = 0; });
    bad([](NhCase& c) { c.h.ssm_groups = 0; });
    bad([](NhCase& c) { c.h.ssm_inner = 0; });
    bad([](NhCase& c) { c.h.ssm_inner = 4097; });
    bad([](NhCase& c) { c.h.ssm_inner = 256; });  // ssm_head_dim == 4, not a multiple of 8
    bad([](NhCase& c) { c.h.ssm_groups = 3; });
    bad([](NhCase& c) { c.layers[1].n_kv = 0; });
    bad([](NhCase& c) { c.layers[1].n_kv = 3; });
    bad([](NhCase& c) { c.h.n_head = 33, c.layers[1].n_kv = 1; });
    bad([](NhCase& c) { c.layers[2].n_expert = 0; });
    bad([](NhCase& c) { c.layers[2].n_expert = 1025; });
    bad([](NhCase& c) { c.layers[2].n_used = 0; });
    bad([](NhCase& c) { c.layers[2].n_used = c.layers[2].n_expert + 1; });
}

void test_kolibri1_shapes() {
    using tona::Kolibri1Hparams;
    using tona::metal::kol::check_shapes;
    using tona::metal::kol::kKolMaxI32;
    using tona::metal::kol::kKolMaxRingParam;
    constexpr uint32_t kMaxTopk =
        static_cast<uint32_t>(kKolMaxI32 - Kolibri1Hparams::N_SINK - Kolibri1Hparams::N_RECENT);

    Kolibri1Hparams base{};
    base.n_layer = 32;
    base.d = 2048;
    base.head_dim = 128;
    base.n_head = 32;
    base.n_head_kv = 2;
    base.n_expert = 128;
    base.n_expert_used = 8;
    base.window = 1024;
    base.pool_block = 16;
    base.pool_blocks = 1024;
    base.index_topk = 2048;
    check_shapes(base);

    Kolibri1Hparams ok = base;
    ok.n_expert = 1024;
    ok.window = kKolMaxRingParam;
    ok.pool_block = kKolMaxRingParam;
    ok.pool_blocks = 1;
    ok.index_topk = kMaxTopk;
    check_shapes(ok);
    ok.pool_block = 2;
    ok.index_topk = 1;
    check_shapes(ok);

    auto bad = [&](auto mut) { expect_bad(base, check_shapes, mut); };
    bad([](Kolibri1Hparams& h) { h.n_layer = 0; });
    bad([](Kolibri1Hparams& h) { h.d = 0; });
    bad([](Kolibri1Hparams& h) { h.d = 2050; });
    bad([](Kolibri1Hparams& h) { h.head_dim = 64; });
    bad([](Kolibri1Hparams& h) { h.n_head = 0; });
    bad([](Kolibri1Hparams& h) { h.n_head_kv = 0; });
    bad([](Kolibri1Hparams& h) { h.n_head = 33; });
    bad([](Kolibri1Hparams& h) { h.n_head = 34, h.n_head_kv = 2; });
    bad([](Kolibri1Hparams& h) { h.n_expert = 0; });
    bad([](Kolibri1Hparams& h) { h.n_expert = 1025; });
    bad([](Kolibri1Hparams& h) { h.n_expert_used = 0; });
    bad([](Kolibri1Hparams& h) { h.n_expert_used = h.n_expert + 1; });
    bad([](Kolibri1Hparams& h) { h.window = 0; });
    bad([](Kolibri1Hparams& h) { h.window = kKolMaxRingParam + 1u; });
    bad([](Kolibri1Hparams& h) { h.window = 0xFFFFFFFFu; });
    bad([](Kolibri1Hparams& h) { h.pool_block = 0; });
    bad([](Kolibri1Hparams& h) { h.pool_block = 1; });
    bad([](Kolibri1Hparams& h) { h.pool_block = kKolMaxRingParam + 1u; });
    bad([](Kolibri1Hparams& h) { h.pool_block = 0xFFFFFFFFu; });
    bad([](Kolibri1Hparams& h) { h.pool_blocks = 0; });
    bad([](Kolibri1Hparams& h) { h.pool_blocks = 0x10000u, h.pool_block = 0x10000u; });
    bad([](Kolibri1Hparams& h) { h.pool_blocks = 0x8000u, h.pool_block = 0x10000u; });
    bad([](Kolibri1Hparams& h) { h.index_topk = 0; });
    bad([](Kolibri1Hparams& h) { h.index_topk = kMaxTopk + 1u; });
    bad([](Kolibri1Hparams& h) { h.index_topk = 0xFFFFFF00u; });
}

void test_ministral3_shapes() {
    using tona::Mistral3Hparams;
    using tona::metal::m3::check_shapes;
    Mistral3Hparams base{};
    base.n_layer = 26;
    base.d = 3072;
    base.d_ff = 9216;
    base.vocab = 131072;
    base.head_dim = 128;
    base.n_head = 32;
    base.n_head_kv = 8;
    base.n_rot = 128;
    check_shapes(base);

    Mistral3Hparams ok = base;
    ok.n_head = 32;
    ok.n_head_kv = 1;
    ok.n_rot = 2;
    check_shapes(ok);

    auto bad = [&](auto mut) { expect_bad(base, check_shapes, mut); };
    bad([](Mistral3Hparams& h) { h.n_layer = 0; });
    bad([](Mistral3Hparams& h) { h.d = 0; });
    bad([](Mistral3Hparams& h) { h.d_ff = 0; });
    bad([](Mistral3Hparams& h) { h.vocab = 0; });
    bad([](Mistral3Hparams& h) { h.head_dim = 64; });
    bad([](Mistral3Hparams& h) { h.n_head = 0; });
    bad([](Mistral3Hparams& h) { h.n_head_kv = 0; });
    bad([](Mistral3Hparams& h) { h.n_head = 33; });
    bad([](Mistral3Hparams& h) { h.n_head = 33, h.n_head_kv = 1; });
    bad([](Mistral3Hparams& h) { h.n_rot = 0; });
    bad([](Mistral3Hparams& h) { h.n_rot = 63; });
    bad([](Mistral3Hparams& h) { h.n_rot = 130; });
}

void test_granite_docling_shapes() {
    using tona::GraniteDoclingHparams;
    using tona::GraniteDoclingVisionHparams;
    using tona::metal::gd::check_shapes;
    using tona::metal::gd::check_vision_shapes;

    GraniteDoclingHparams text{};
    text.n_layer = 30;
    text.d = 576;
    text.d_ff = 1536;
    text.vocab = 49152;
    text.head_dim = 64;
    text.n_head = 9;
    text.n_head_kv = 3;
    text.n_rot = 64;
    check_shapes(text);

    GraniteDoclingHparams text_ok = text;
    text_ok.head_dim = 256;
    text_ok.n_rot = 256;
    text_ok.n_head = 32;
    text_ok.n_head_kv = 1;
    check_shapes(text_ok);

    auto bad_t = [&](auto mut) { expect_bad(text, check_shapes, mut); };
    bad_t([](GraniteDoclingHparams& h) { h.n_layer = 0; });
    bad_t([](GraniteDoclingHparams& h) { h.d = 0; });
    bad_t([](GraniteDoclingHparams& h) { h.d_ff = 0; });
    bad_t([](GraniteDoclingHparams& h) { h.vocab = 0; });
    bad_t([](GraniteDoclingHparams& h) { h.head_dim = 0; });
    bad_t([](GraniteDoclingHparams& h) { h.head_dim = 63; });
    bad_t([](GraniteDoclingHparams& h) { h.head_dim = 258; });
    bad_t([](GraniteDoclingHparams& h) { h.n_head = 0; });
    bad_t([](GraniteDoclingHparams& h) { h.n_head_kv = 0; });
    bad_t([](GraniteDoclingHparams& h) { h.n_head = 10; });
    bad_t([](GraniteDoclingHparams& h) { h.n_head = 33, h.n_head_kv = 1; });
    bad_t([](GraniteDoclingHparams& h) { h.n_rot = 0; });
    bad_t([](GraniteDoclingHparams& h) { h.n_rot = 63; });
    bad_t([](GraniteDoclingHparams& h) { h.n_rot = 66; });

    GraniteDoclingVisionHparams vis{};
    vis.n_layer = 12;
    vis.d = 768;
    vis.d_ff = 3072;
    vis.n_head = 12;
    vis.patch_size = 16;
    vis.num_channels = 3;
    vis.scale_factor = 4;
    vis.out_d = 576;
    check_vision_shapes(vis, false);
    check_vision_shapes(vis, true);

    auto bad_v = [&](auto mut) {
        expect_bad(vis, [](const GraniteDoclingVisionHparams& v) { check_vision_shapes(v, false); }, mut);
    };
    bad_v([](GraniteDoclingVisionHparams& v) { v.n_layer = 0; });
    bad_v([](GraniteDoclingVisionHparams& v) { v.d = 0; });
    bad_v([](GraniteDoclingVisionHparams& v) { v.d_ff = 0; });
    bad_v([](GraniteDoclingVisionHparams& v) { v.out_d = 0; });
    bad_v([](GraniteDoclingVisionHparams& v) { v.n_head = 0; });
    bad_v([](GraniteDoclingVisionHparams& v) { v.d = 770; });
    bad_v([](GraniteDoclingVisionHparams& v) { v.d = 514, v.n_head = 2; });
    bad_v([](GraniteDoclingVisionHparams& v) { v.patch_size = 0; });
    bad_v([](GraniteDoclingVisionHparams& v) { v.num_channels = 0; });
    bad_v([](GraniteDoclingVisionHparams& v) { v.scale_factor = 0; });
    GraniteDoclingVisionHparams fine_bad = vis;
    fine_bad.scale_factor = 1;
    check_vision_shapes(fine_bad, false);
    EXPECT(throws_runtime([&] { check_vision_shapes(fine_bad, true); }));
}

void test_metal_use_mma_shape() {
    using tona::metal::metal_use_mma_shape;
    struct Case {
        uint32_t k, rows, min_rows, vocab;
        int nb;
        bool want;
    };
    const Case cases[] = {
        // K must be a positive multiple of 32 (mvm_* loops over P.k / 32 chunks).
        {0, 512, 256, 32000, 4, false},
        {16, 512, 256, 32000, 4, false},
        {24, 512, 256, 32000, 4, false},
        {32, 512, 256, 32000, 4, true},
        {48, 512, 256, 32000, 4, false},
        {64, 512, 256, 32000, 4, true},
        // Token threshold, 8-row tiling, positive rows, min_rows, and vocab exclusion.
        {64, 512, 256, 32000, 2, false},
        {64, 512, 256, 32000, 3, true},
        {64, 0, 0, 32000, 4, false},
        {64, 248, 256, 32000, 4, false},
        {64, 260, 256, 32000, 4, false},
        {64, 32000, 256, 32000, 4, false},
    };
    for (const Case& c : cases) EXPECT(metal_use_mma_shape(c.k, c.rows, c.min_rows, c.vocab, c.nb) == c.want);
}

}  // namespace

int main() {
    try {
        test_qwen4exp_shapes();
        test_qwen4exp_mtp_shapes();
        test_qwen35moe_shapes();
        test_nemotron_h_shapes();
        test_kolibri1_shapes();
        test_ministral3_shapes();
        test_granite_docling_shapes();
        test_metal_use_mma_shape();
        test_metal_policy::run_all(g_fail);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: unexpected exception: %s\n", e.what());
        return 1;
    }
    return g_fail ? 1 : 0;
}
