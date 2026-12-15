// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host unit tests for HIP Inkling fast-MoE gating, DSpark target_layers validation, megakernel 32-alignment shape
// checks (qwen4exp, qwen35moe, nemotron_h), and upload_q8_0 row-alignment validation.
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "backends/hip/kernels/mega_invariants.h"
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

    // Unaligned or zero shexp_ff, d, and latent must be rejected.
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
        test_upload_q8_0_dims();
    });
}
