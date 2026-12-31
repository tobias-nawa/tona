// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host unit tests for HIP Inkling fast-MoE gating, DSpark target_layers validation, megakernel 32-alignment shape
// checks (qwen4exp, qwen35moe, nemotron_h), and upload_q8_0 row-alignment validation.
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "backends/hip/kernels/mega_invariants.h"
#include "backends/hip/models/kolibri1/shape_check.h"
#include "backends/hip/models/ministral3/shape_check.h"
#include "backends/hip/models/nemotron_h/shape_check.h"
#include "backends/hip/models/qwen35moe/shape_check.h"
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

void test_inkling_fast_moe_predicate() {
    using tona::gpu::inkling::inkling_fast_moe_supported;

    // Stock IQ3_S / Q8_0 / IQ2_XXS / IQ1_S layers with 32-aligned d and expert_ff pass.
    EXPECT(inkling_fast_moe_supported(2304, 1152, {21, 16, 19, 8}, {21, 17, 14, 12}));
    EXPECT(inkling_fast_moe_supported(32, 32, {23}, {42}));

    // Non-32-aligned or zero d / expert_ff must disable fast MoE.
    EXPECT(!inkling_fast_moe_supported(0, 1152, {8}, {8}));
    EXPECT(!inkling_fast_moe_supported(16, 1152, {8}, {8}));
    EXPECT(!inkling_fast_moe_supported(2300, 1152, {8}, {8}));
    EXPECT(!inkling_fast_moe_supported(2304, 0, {8}, {8}));
    EXPECT(!inkling_fast_moe_supported(2304, 16, {8}, {8}));
    EXPECT(!inkling_fast_moe_supported(2304, 1150, {8}, {8}));

    // Empty or mismatched layer type lists must disable fast MoE.
    EXPECT(!inkling_fast_moe_supported(2304, 1152, {}, {}));
    EXPECT(!inkling_fast_moe_supported(2304, 1152, {8, 8}, {8}));

    // Unsupported types in expert_mv (F32=0, F16=1, IQ1_M=29, BF16=30, NVFP4=40, Q6_K_T=1019) on any layer must
    // disable fast MoE so Forward falls back cleanly to moe_decode / moe_batch.
    for (uint32_t bad_type : {0u, 1u, 29u, 30u, 40u, 1019u}) {
        EXPECT(!inkling_fast_moe_supported(2304, 1152, {21, bad_type}, {21, 21}));
        EXPECT(!inkling_fast_moe_supported(2304, 1152, {21, 21}, {21, bad_type}));
    }
}

void test_dspark_target_layers() {
    using tona::gpu::inkling::dspark_check_target_layers;

    // Valid 4 distinct taps in [0, n_visits], including both boundaries 0 and n_visits.
    dspark_check_target_layers({0, 12, 36, 48}, 48);
    dspark_check_target_layers({48, 0, 24, 12}, 48);
    dspark_check_target_layers({0, 1, 2, 3}, 3);

    // Invalid n_visits or wrong tap count.
    EXPECT(throws_runtime([] { dspark_check_target_layers({0, 1, 2, 3}, 0); }));
    EXPECT(throws_runtime([] { dspark_check_target_layers({0, 1, 2, 3}, -1); }));
    EXPECT(throws_runtime([] { dspark_check_target_layers({}, 48); }));
    EXPECT(throws_runtime([] { dspark_check_target_layers({0, 12, 36}, 48); }));
    EXPECT(throws_runtime([] { dspark_check_target_layers({0, 12, 24, 36, 48}, 48); }));

    // Out-of-range taps (< 0 or > n_visits).
    EXPECT(throws_runtime([] { dspark_check_target_layers({-1, 12, 36, 48}, 48); }));
    EXPECT(throws_runtime([] { dspark_check_target_layers({0, 12, 36, 49}, 48); }));

    // Duplicate taps must throw so capture_feat never leaves a tap slice unpopulated.
    EXPECT(throws_runtime([] { dspark_check_target_layers({0, 12, 12, 48}, 48); }));
    EXPECT(throws_runtime([] { dspark_check_target_layers({48, 12, 36, 48}, 48); }));
    EXPECT(throws_runtime([] { dspark_check_target_layers({5, 5, 5, 5}, 48); }));
}

void test_qwen4exp_alignment() {
    using tona::gpu::qwen4exp_fixed_shapes_ok;

    tona::Hparams base{};
    base.n_layer = 48;
    base.d = 2560;
    base.n_hc = 4;
    base.hc_rank = 320;
    base.dn_head_dim = 128;
    base.n_head = 24;
    base.n_head_kv = 2;
    base.head_dim = 256;
    base.rope_dims = 64;
    base.idx_dim = 128;
    base.idx_block = 4;
    base.idx_top_k = 2048;
    base.n_expert = 256;
    base.n_expert_used = 10;
    base.expert_ff = 640;
    base.shexp_ff = 640;
    base.ple_layer = 0;

    EXPECT(qwen4exp_fixed_shapes_ok(base, 256));

    // Each Q8/wave-32 dim (d, expert_ff, shexp_ff, hc_rank) must be a positive multiple of 32.
    for (uint32_t bad : {0u, 4u, 16u, 33u, 644u}) {
        auto h = base;
        h.d = bad;
        EXPECT(!qwen4exp_fixed_shapes_ok(h, 256));

        h = base;
        h.expert_ff = bad;
        EXPECT(!qwen4exp_fixed_shapes_ok(h, 256));

        h = base;
        h.shexp_ff = bad;
        EXPECT(!qwen4exp_fixed_shapes_ok(h, 256));

        h = base;
        h.hc_rank = bad;
        EXPECT(!qwen4exp_fixed_shapes_ok(h, 256));
    }
}

void test_qwen35moe_alignment() {
    using tona::gpu::qwen35moe_shapes_ok;

    tona::Qwen35Hparams base{};
    base.n_layer = 41;
    base.d = 2048;
    base.dn_head_dim = 128;
    base.dn_conv = 4;
    base.n_head = 16;
    base.n_head_kv = 2;
    base.head_dim = 256;
    base.rope_dims = 64;
    base.n_expert = 256;
    base.n_expert_used = 8;
    base.expert_ff = 512;
    base.shexp_ff = 512;

    EXPECT(qwen35moe_shapes_ok(base, 256));

    auto h = base;
    h.d = 0;
    EXPECT(!qwen35moe_shapes_ok(h, 256));
    h.d = 2016;
    EXPECT(!qwen35moe_shapes_ok(h, 256));

    for (uint32_t bad : {0u, 16u, 500u, 513u}) {
        h = base;
        h.expert_ff = bad;
        EXPECT(!qwen35moe_shapes_ok(h, 256));

        h = base;
        h.shexp_ff = bad;
        EXPECT(!qwen35moe_shapes_ok(h, 256));
    }

    h = base;
    h.n_head_kv = 0;
    EXPECT(!qwen35moe_shapes_ok(h, 256));
    h.n_head_kv = 3;
    EXPECT(!qwen35moe_shapes_ok(h, 256));
    h = base;
    h.n_expert_used = 0x20000001u;
    EXPECT(!qwen35moe_shapes_ok(h, 256));
}

void test_nemotron_h_per_layer_alignment() {
    using tona::gpu::nemotron_h_latent_shapes_ok;
    using tona::gpu::NemotronLatentLayer;

    // Stock Bolt: varying per-layer expert_ff (1536, 2048, 2304, 2560), d=4096, latent=1024, shexp_ff=5376.
    const std::vector<NemotronLatentLayer> stock = {
        {2048, 9, 496},
        {1536, 9, 496},
        {2304, 9, 496},
        {2560, 9, 496},
    };
    EXPECT(nemotron_h_latent_shapes_ok(4096, 1024, 5376, stock, 496));

    // One unaligned MoE layer hidden behind a larger 32-aligned max layer must still be rejected.
    std::vector<NemotronLatentLayer> mixed = stock;
    mixed[1].expert_ff = 1520;
    EXPECT(!nemotron_h_latent_shapes_ok(4096, 1024, 5376, mixed, 496));
    mixed[1].expert_ff = 0;
    EXPECT(!nemotron_h_latent_shapes_ok(4096, 1024, 5376, mixed, 496));

    // Unaligned or zero shexp_ff, d, and latent must be rejected (latent == 0 would dereference null latent_down/up).
    EXPECT(!nemotron_h_latent_shapes_ok(4096, 0, 5376, stock, 496));
    EXPECT(!nemotron_h_latent_shapes_ok(4096, 0, 5376, {}, 0));
    EXPECT(!nemotron_h_latent_shapes_ok(4096, 1024, 0, stock, 496));
    EXPECT(!nemotron_h_latent_shapes_ok(4096, 1024, 5360, stock, 496));
    EXPECT(!nemotron_h_latent_shapes_ok(0, 1024, 5376, stock, 496));
    EXPECT(!nemotron_h_latent_shapes_ok(4064, 1024, 5376, stock, 496));
    EXPECT(!nemotron_h_latent_shapes_ok(4096, 1056, 5376, stock, 496));

    // Per-layer union overflow and expert cap checks.
    mixed = stock;
    mixed[2].n_used = 17;  // 17 * 8 = 136 > kMegaUmax (128)
    EXPECT(!nemotron_h_latent_shapes_ok(4096, 1024, 5376, mixed, 496));
    mixed = stock;
    mixed[2].n_expert = 513;
    EXPECT(!nemotron_h_latent_shapes_ok(4096, 1024, 5376, mixed, 513));
}

void test_prefill_carve_moe_latent() {
    using tona::gpu::moe_carve_elems;
    using tona::gpu::MoeCarveDims;

    // Non-latent MoE (lat == 0): classic sizing unchanged.
    const auto plain = moe_carve_elems(MoeCarveDims{2560, 512, 512, 8, 256, 0}, 64);
    EXPECT(plain.xg == 64ULL * 8 * 2560);
    EXPECT(plain.G == 64ULL * 8 * 512);
    EXPECT(plain.A16 == 64ULL * 8 * 512);
    EXPECT(plain.O == 64ULL * 8 * 2560);

    // Stock Bolt (lat = 1024 <= d = 4096 and lat <= ne * ff = 9 * 1536): d and ne * ff dominate.
    const auto bolt = moe_carve_elems(MoeCarveDims{4096, 1536, 5376, 9, 512, 1024}, 32);
    EXPECT(bolt.xg == 32ULL * 9 * 4096);
    EXPECT(bolt.G == 32ULL * 9 * 1536);
    EXPECT(bolt.A16 == 32ULL * 9 * 1536);
    EXPECT(bolt.O == 32ULL * 9 * 4096);

    // Wide latent with lat > ne * ff (lat = 2048, ne = 2, ff = 256 => ne * ff = 512): G and A16 must fit C * lat.
    const auto lat_gt_neff = moe_carve_elems(MoeCarveDims{4096, 256, 512, 2, 128, 2048}, 16);
    EXPECT(lat_gt_neff.G == 16ULL * 2048);
    EXPECT(lat_gt_neff.A16 == 16ULL * 2048);
    EXPECT(lat_gt_neff.xg == 16ULL * 2 * 4096);
    EXPECT(lat_gt_neff.O == 16ULL * 2 * 4096);

    // Latent wider than d AND ne * ff (d = 512, ne = 2, ff = 128, lat = 1024): xg/O fit C*ne*lat, G/A16 fit C*lat.
    const auto lat_gt_d = moe_carve_elems(MoeCarveDims{512, 128, 256, 2, 64, 1024}, 8);
    EXPECT(lat_gt_d.xg == 8ULL * 2 * 1024);
    EXPECT(lat_gt_d.O == 8ULL * 2 * 1024);
    EXPECT(lat_gt_d.G == 8ULL * 1024);
    EXPECT(lat_gt_d.A16 == 8ULL * 1024);

    // Gate and up with the SwiGLU in the epilogue: no f32 G and U, everything else as before
    const auto fused = moe_carve_elems(MoeCarveDims{2048, 512, 512, 8, 256, 0, true}, 64);
    EXPECT(fused.G == 0 && fused.U == 0);
    EXPECT(fused.A16 == 64ULL * 8 * 512);
    EXPECT(fused.xg == 64ULL * 8 * 2048);
    EXPECT(fused.O == 64ULL * 8 * 2048);
}

void test_kolibri1_uses_iq_extra_all_tensors() {
    using tona::gpu::kolibri1_uses_iq_extra;

    auto mk = [](const char* name, uint32_t type) {
        tona::TensorInfo t{};
        t.name = name;
        t.type = type;
        return t;
    };

    // Base types only across attention, dense FFN, routed experts, and LM head.
    const std::vector<tona::TensorInfo> base = {
        mk("token_embd.weight", 8),           mk("blk.0.attn_q.weight", 12), mk("blk.0.ffn_gate.weight", 14),
        mk("blk.2.ffn_gate_exps.weight", 12), mk("output.weight", 14),
    };
    EXPECT(!kolibri1_uses_iq_extra(base));

    // Any ExtraQuants::kKolibri type {16, 17, 19, 29} on a non-expert tensor must select kolibri1_iq_kernels().
    for (uint32_t iq : {16u, 17u, 19u, 29u}) {
        auto attn = base;
        attn[1].type = iq;
        EXPECT(kolibri1_uses_iq_extra(attn));

        auto dense = base;
        dense[2].type = iq;
        EXPECT(kolibri1_uses_iq_extra(dense));

        auto head = base;
        head[4].type = iq;
        EXPECT(kolibri1_uses_iq_extra(head));
    }
}

void test_ministral3_32_alignment() {
    using tona::gpu::ministral3::m3_check_shapes;
    tona::Mistral3Hparams base{};
    base.n_layer = 40;
    base.d = 5120;
    base.d_ff = 16384;
    base.n_head = 32;
    base.n_head_kv = 8;
    base.head_dim = 128;
    base.n_rot = 128;
    base.vocab = 131072;
    m3_check_shapes(base);

    for (uint32_t bad : {16u, 48u, 100u, 5100u}) {
        auto h = base;
        h.d = bad;
        EXPECT(throws_runtime([&] { m3_check_shapes(h); }));

        h = base;
        h.d_ff = bad;
        EXPECT(throws_runtime([&] { m3_check_shapes(h); }));
    }
    // n_head * head_dim = 2 * 12 = 24 (even head_dim <= 128, but not 32-aligned).
    auto h = base;
    h.n_head = 2;
    h.n_head_kv = 2;
    h.head_dim = 12;
    h.n_rot = 12;
    EXPECT(throws_runtime([&] { m3_check_shapes(h); }));
}

void test_inkling_f16_alignment_parity() {
    using tona::gpu::inkling::inkling_mat_aligned;
    using tona::gpu::inkling::inkling_small_gemm_type_ok;

    // F32 (0), F16 (1), and BF16 (30) run via small_gemm for any positive row length, including non-32-aligned dims.
    for (uint32_t ft : {0u, 1u, 30u}) {
        EXPECT(inkling_small_gemm_type_ok(ft));
        EXPECT(!inkling_mat_aligned(ft, 0));
        EXPECT(!inkling_mat_aligned(ft, -32));
        for (int64_t len : {1, 8, 16, 24, 32, 48, 64, 2304}) EXPECT(inkling_mat_aligned(ft, len));
    }
    // Quantized formats require positive multiples of 32.
    for (uint32_t qt : {8u, 12u, 13u, 14u, 16u, 17u, 18u, 19u, 20u, 21u, 22u, 23u, 42u}) {
        EXPECT(!inkling_small_gemm_type_ok(qt));
        for (int64_t bad : {0, 1, 16, 24, 31, 48}) EXPECT(!inkling_mat_aligned(qt, bad));
        for (int64_t ok : {32, 64, 256, 2304}) EXPECT(inkling_mat_aligned(qt, ok));
    }
}

void test_upload_q8_0_dims() {
    using tona::gpu::mega_upload_q8_0_dims_ok;

    EXPECT(mega_upload_q8_0_dims_ok({32, 4}));
    EXPECT(mega_upload_q8_0_dims_ok({320, 10240}));
    EXPECT(mega_upload_q8_0_dims_ok({10240, 320}));
    EXPECT(!mega_upload_q8_0_dims_ok({}));
    EXPECT(!mega_upload_q8_0_dims_ok({0, 4}));
    EXPECT(!mega_upload_q8_0_dims_ok({4, 32}));
    EXPECT(!mega_upload_q8_0_dims_ok({16, 10240}));
    EXPECT(!mega_upload_q8_0_dims_ok({36, 16}));
    EXPECT(!mega_upload_q8_0_dims_ok({32, 0}));
}

}  // namespace

int main() {
    return tona::test::run("hip_alignment_guards", [] {
        test_inkling_fast_moe_predicate();
        test_dspark_target_layers();
        test_qwen4exp_alignment();
        test_qwen35moe_alignment();
        test_nemotron_h_per_layer_alignment();
        test_prefill_carve_moe_latent();
        test_kolibri1_uses_iq_extra_all_tensors();
        test_ministral3_32_alignment();
        test_inkling_f16_alignment_parity();
        test_upload_q8_0_dims();
    });
}
