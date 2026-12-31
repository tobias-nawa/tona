// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host-side unit tests for Kolibri 1.1 CUDA primitives (run in ctest -L unit even with -DTONA_BACKEND_CUDA=OFF):
//   1. kolibri::nvfp4_pack_head / nvfp4_read_val / nvfp4_dot128 against tona::ref::nvfp4_round (bit-exact)
//   2. kolibri::compute_kolibri_seq_layout and kolibri::plan_kolibri_offload_vram (16 GB, 24 GB, 128 GB UMA, caps)
//   3. kolibri::cuda_pass_costs_kolibri1 and Gate::SigmoidRaw routing consistency
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "backends/cuda/models/kolibri1/nvfp4_dev.h"
#include "backends/cuda/models/kolibri1/plan.h"
#include "core/experts/expert_route.h"
#include "models/ref/ref_ops.h"
#include "testing/test_support.h"

namespace {

using tona::Kolibri1Hparams;
using tona::WeightPlan;
using namespace tona::cuda;
using namespace tona::cuda::kolibri;

Kolibri1Hparams kolibri_hp() {
    Kolibri1Hparams h{};
    h.n_layer = 50;
    h.d = 2560;
    h.vocab = 128000;
    h.rms_eps = 1e-6f;
    h.native_context = 262144;
    h.n_head = 48;
    h.n_head_kv = 4;
    h.head_dim = 128;
    h.rope_base = 10000.0f;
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
    h.is_window.assign(50, 1);
    h.is_pool_source.assign(50, 0);
    h.kv_source.resize(50);
    for (uint32_t l = 0; l < 50; ++l) h.kv_source[l] = l;
    for (uint32_t l : {4u, 9u, 14u, 19u, 24u, 29u, 34u, 39u, 44u, 49u}) h.is_window[l] = 0;
    for (uint32_t l : {4u, 14u, 19u, 29u}) h.is_pool_source[l] = 1;
    h.kv_source[9] = 4;
    h.kv_source[14] = 4;
    h.kv_source[49] = 4;
    h.kv_source[34] = 29;
    h.kv_source[39] = 29;
    h.kv_source[44] = 29;
    return h;
}

void test_nvfp4_pack_matches_ref() {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 3.0f);
    std::vector<float> a(128), b(128);
    const float edge[16] = {0.0f, -0.0f, 0.25f,  0.75f,  1.25f, 1.75f, 2.5f,   3.5f,
                            5.0f, 6.0f,  -0.25f, -1.75f, -3.5f, -6.0f, 100.0f, -100.0f};
    for (int i = 0; i < 16; ++i) a[i] = edge[i];
    for (int i = 16; i < 128; ++i) a[i] = dist(rng);
    for (int i = 0; i < 128; ++i) b[i] = dist(rng);

    std::vector<float> ra = a, rb = b;
    tona::ref::nvfp4_round(ra.data(), 128);
    tona::ref::nvfp4_round(rb.data(), 128);

    uint8_t pa[kNvfp4HeadBytes]{};
    uint8_t pb[kNvfp4HeadBytes]{};
    nvfp4_pack_head(a.data(), pa);
    nvfp4_pack_head(b.data(), pb);

    for (int i = 0; i < 128; ++i) {
        EXPECT(std::fabs(nvfp4_read_val(pa, i) - ra[i]) <= 1e-6f);
    }

    double ref_dot = 0.0;
    for (int i = 0; i < 128; ++i) ref_dot += static_cast<double>(ra[i]) * rb[i];
    const float got_dot = nvfp4_dot128(pa, pb);
    EXPECT(std::fabs(got_dot - static_cast<float>(ref_dot)) <=
           1e-4f * std::max(1.0f, std::fabs(static_cast<float>(ref_dot))));
}

// A RAM cap below the experts pins the layers that fit, and no embedding
void check_partial_pin(const KolibriOffloadPlan& part, size_t experts) {
    EXPECT(part.base.dense_fits && part.base.pin_experts && !part.base.host_embd);
    EXPECT(part.base.pin_expert_bytes > 0 && part.base.pin_expert_bytes < experts);
}

void test_kolibri_layout_and_plan() {
    const Kolibri1Hparams h = kolibri_hp();
    const KolibriSeqLayout sl = compute_kolibri_seq_layout(h, 32768);
    EXPECT(sl.n_window == 40 && sl.n_sparse == 10 && sl.n_kv_own == 4 && sl.n_moe == 48);
    EXPECT(sl.ring_cap == 513 + tona::backend::BMAX);
    EXPECT(sl.raw_cap == 16 + tona::backend::BMAX);
    EXPECT(sl.kv_own_row == 2ull * 4 * kNvfp4HeadBytes);
    EXPECT(sl.kv_row_bytes == 4ull * sl.kv_own_row);
    EXPECT(sl.kv_total_bytes == 32768ull * sl.kv_row_bytes);

    WeightPlan wp{};
    wp.embedding = 350ull * 1024 * 1024;
    wp.dense = 2200ull * 1024 * 1024;
    wp.expert_bytes = 2200000ull;  // ~2.2 MB per expert at Q4_K_M
    wp.experts = wp.expert_bytes * 48 * 384;

    OffloadLimits lim{};
    lim.max_ctx = 32768;
    lim.seqs = 1;
    lim.free_vram = 15850ull * 1024 * 1024;
    lim.free_ram_bytes = 96ull * 1024 * 1024 * 1024;

    const KolibriOffloadPlan op16 = plan_kolibri_offload_vram(wp, h, sl, lim);
    EXPECT(op16.base.dense_fits && !op16.base.resident);
    EXPECT(op16.base.pin_experts && op16.base.host_embd);
    EXPECT(op16.base.slots_per_layer > 80 && op16.base.slots_per_layer < 384);

    lim.free_vram = 24000ull * 1024 * 1024;
    const KolibriOffloadPlan op24 = plan_kolibri_offload_vram(wp, h, sl, lim);
    EXPECT(op24.base.dense_fits && !op24.base.resident);
    EXPECT(op24.base.slots_per_layer > op16.base.slots_per_layer);

    lim.free_vram = 116ull * 1024 * 1024 * 1024;
    lim.free_ram_bytes = 116ull * 1024 * 1024 * 1024;
    const KolibriOffloadPlan uma = plan_kolibri_offload_vram(wp, h, sl, lim);
    EXPECT(uma.base.dense_fits && uma.base.resident && uma.base.slots_per_layer == 384);
    EXPECT(!uma.base.pin_experts && !uma.base.host_embd);

    lim.free_vram = 15850ull * 1024 * 1024;
    lim.ram_cap_bytes = 16ull * 1024 * 1024 * 1024;
    check_partial_pin(plan_kolibri_offload_vram(wp, h, sl, lim), wp.experts);

    lim.forced_slots = 32;
    const KolibriOffloadPlan forced = plan_kolibri_offload_vram(wp, h, sl, lim);
    EXPECT(forced.base.dense_fits && forced.base.slots_per_layer == 32);

    const tona::backend::PassCosts pc_res = cuda_pass_costs_kolibri1(448.0, true);
    const tona::backend::PassCosts pc_off = cuda_pass_costs_kolibri1(448.0, false);
    for (int i = 1; i < tona::backend::BMAX; ++i) {
        EXPECT(pc_res.pass[i + 1] > pc_res.pass[i]);
        EXPECT(pc_off.pass[i + 1] > pc_off.pass[i]);
        EXPECT(pc_res.pass[i] < pc_off.pass[i]);
    }
}

void test_sigmoid_raw_routing() {
    using namespace tona::backend;
    constexpr int E = 16, K = 6, U = 16;
    const float logits[E] = {-2.0f, 0.5f, 1.2f, -0.3f, 0.5f, 2.0f, -1.0f, 0.1f,
                             0.0f,  0.8f, 0.8f, -0.5f, 1.5f, 0.2f, -3.0f, 0.9f};
    const float bias[E] = {5.0f, 0.0f, 0.0f, 0.0f, 0.0f, -1.0f, 0.0f, 0.0f,
                           0.0f, 0.1f, 0.1f, 0.0f, 0.0f, 0.0f,  0.0f, 0.0f};
    const RoutePolicy pol{Gate::SigmoidRaw, 1.0f, bias};
    ExpertRoute route({E, K, 1, U, pol});
    EXPECT(route.rank_token(0, logits, [](int) { return true; }) == 0);
    float ew[U] = {};
    uint32_t umask[U] = {};
    route.build_union(ew, umask);
    const auto& uni = route.uni();
    EXPECT(uni.size() == static_cast<size_t>(K));
    EXPECT(uni[0] == 0 && uni[1] == 12 && uni[2] == 2 && uni[3] == 5);
    for (int k = 0; k < K; ++k) {
        const float expected = sigmoid_route::score(logits[uni[k]]);
        EXPECT(std::fabs(ew[k] - expected) <= 1e-6f);
    }
}

void test_nll_strip_tiling() {
    // Standard Kolibri 1.1 shape (128000 x 2560, w_sc_ = 6144 * 2560 halves, q_ = 1024 * 6144 floats).
    const NllStripPlan full = plan_kolibri_nll_strips({128000, 2560, 16, 6144ull * 2560, 1024ull * 6144});
    EXPECT(full.row_tile == kKolibriNllRowTileCap);
    EXPECT(full.n_strips == 32);
    int covered = 0;
    for (int s = 0; s < full.n_strips; ++s) {
        const NllStripSlice sl = kolibri_nll_strip(128000, full.row_tile, 5120, s);
        EXPECT(sl.row_off == covered);
        EXPECT(sl.rows > 0 && sl.rows <= full.row_tile);
        EXPECT(sl.byte_off == static_cast<int64_t>(sl.row_off) * 5120);
        covered += sl.rows;
    }
    EXPECT(covered == 128000);
    EXPECT(kolibri_nll_strip(128000, full.row_tile, 5120, full.n_strips).rows == 0);

    // Odd vocab + non-multiple-of-64 d, bounded by w_sc_ capacity.
    const NllStripPlan odd = plan_kolibri_nll_strips({513, 48, 16, 64ull * 48, 64ull * 64});
    EXPECT(odd.row_tile == 64 && odd.n_strips == 9);
    const NllStripSlice tail = kolibri_nll_strip(513, odd.row_tile, 192, 8);
    EXPECT(tail.row_off == 512 && tail.rows == 1 && tail.byte_off == int64_t{512} * 192);

    // Bounded by tile output scratch (floats / sub_toks).
    const NllStripPlan y_lim = plan_kolibri_nll_strips({200, 32, 16, 1024ull * 32, 16ull * 15});
    EXPECT(y_lim.row_tile == 15 && y_lim.n_strips == 14);

    // Single strip when vocab fits below both scratch caps.
    const NllStripPlan one = plan_kolibri_nll_strips({127, 40, 8, 512ull * 40, 2048});
    EXPECT(one.row_tile == 127 && one.n_strips == 1);
    const NllStripSlice s0 = kolibri_nll_strip(127, one.row_tile, 80, 0);
    EXPECT(s0.row_off == 0 && s0.rows == 127 && s0.byte_off == 0);

    // Invalid inputs and undersized scratch yield empty plans and slices.
    EXPECT(plan_kolibri_nll_strips({0, 64, 16, 4096, 4096}).row_tile == 0);
    EXPECT(plan_kolibri_nll_strips({128, 0, 16, 4096, 4096}).row_tile == 0);
    EXPECT(plan_kolibri_nll_strips({128, 64, 0, 4096, 4096}).row_tile == 0);
    EXPECT(plan_kolibri_nll_strips({128, 64, 16, 4096, 4096, 0}).row_tile == 0);
    EXPECT(plan_kolibri_nll_strips({128, 64, 16, 63, 4096}).row_tile == 0);
    EXPECT(plan_kolibri_nll_strips({128, 64, 16, 4096, 15}).row_tile == 0);
    EXPECT(kolibri_nll_strip(0, 64, 128, 0).rows == 0);
    EXPECT(kolibri_nll_strip(128, 0, 128, 0).rows == 0);
    EXPECT(kolibri_nll_strip(128, 64, -1, 0).rows == 0);
    EXPECT(kolibri_nll_strip(128, 64, 128, -1).rows == 0);
}

void test_prefill_max_w_elems() {
    // Standard Kolibri 1.1 shape: aq (6144) > dense_ff (3584) > shexp_ff (512) > n_expert (384).
    const Kolibri1Hparams base = kolibri_hp();
    EXPECT(kolibri_prefill_max_w_elems(base) == size_t{6144} * 2560);

    // Regression (#1240): shared expert wider than max(aq, dense_ff) must fit in w_sc_.
    Kolibri1Hparams wide_sh = base;
    wide_sh.shexp_ff = 8192;
    EXPECT(kolibri_prefill_max_w_elems(wide_sh) == size_t{8192} * 2560);

    // Regression (#1240): MoE router with n_expert > max(aq, dense_ff) must fit in w_sc_.
    Kolibri1Hparams wide_router = base;
    wide_router.n_head = 2;
    wide_router.n_head_kv = 1;
    wide_router.head_dim = 128;  // aq = 256
    wide_router.dense_ff = 256;
    wide_router.shexp_ff = 256;
    wide_router.d = 128;
    wide_router.n_expert = 512;
    EXPECT(kolibri_prefill_max_w_elems(wide_router) == size_t{512} * 128);

    // Dense FFN dominates when larger than aq, shexp_ff, and n_expert.
    Kolibri1Hparams wide_dense = base;
    wide_dense.dense_ff = 7168;
    EXPECT(kolibri_prefill_max_w_elems(wide_dense) == size_t{7168} * 2560);

    // K/V projection dominates if n_head_kv > n_head in a degenerate config.
    Kolibri1Hparams wide_kv = wide_router;
    wide_kv.n_head_kv = 8;  // akv = 1024 > n_expert (512)
    EXPECT(kolibri_prefill_max_w_elems(wide_kv) == size_t{1024} * 128);

    // Overflow guard on huge dimensions.
    bool threw = false;
    try {
        (void)checked_f16_elems(std::numeric_limits<size_t>::max() / 2 + 1, "test");
    } catch (const std::overflow_error&) {
        threw = true;
    }
    EXPECT(threw);
}

void test_prefill_moe_supported() {
    // 64-aligned hidden/expert dims with supported quantized expert types (homogeneous and mixed).
    for (uint32_t t : {8u, 12u, 13u, 14u, 16u, 19u, 20u, 23u, 29u, 40u, 42u}) {
        EXPECT(kolibri_prefill_moe_supported(2560, 512, t, t, t));
        EXPECT(kolibri_prefill_moe_supported(64, 64, t, t, t));
    }
    EXPECT(kolibri_prefill_moe_supported(2560, 512, 19, 16, 12));

    // Float expert weights (F32=0, F16=1, BF16=30) must fall back to chunked decode prefill.
    for (uint32_t ft : {0u, 1u, 30u}) {
        EXPECT(!kolibri_prefill_moe_supported(2560, 512, ft, ft, ft));
        EXPECT(!kolibri_prefill_moe_supported(2560, 512, ft, 12, 12));
        EXPECT(!kolibri_prefill_moe_supported(2560, 512, 12, ft, 12));
        EXPECT(!kolibri_prefill_moe_supported(2560, 512, 12, 12, ft));
    }

    // Legacy quant types unsupported by GroupedExperts must also fall back.
    for (uint32_t lt : {2u, 3u, 6u, 7u}) {
        EXPECT(!kolibri_prefill_moe_supported(2560, 512, lt, lt, lt));
    }

    // Odd multiples of 32 (32, 96, 160) are valid for decode but unsupported by 64-wide GroupedExperts.
    for (uint32_t odd32 : {32u, 96u, 160u}) {
        EXPECT(!kolibri_prefill_moe_supported(odd32, 64, 12, 12, 12));
        EXPECT(!kolibri_prefill_moe_supported(64, odd32, 12, 12, 12));
        EXPECT(!kolibri_prefill_moe_supported(odd32, odd32, 8, 8, 8));
    }

    // Zero or unaligned dimensions are rejected.
    EXPECT(!kolibri_prefill_moe_supported(0, 64, 12, 12, 12));
    EXPECT(!kolibri_prefill_moe_supported(64, 0, 12, 12, 12));
    EXPECT(!kolibri_prefill_moe_supported(48, 64, 12, 12, 12));
    EXPECT(!kolibri_prefill_moe_supported(64, 100, 12, 12, 12));
}

}  // namespace

int main() {
    return tona::test::run("cuda kolibri ops", [] {
        test_nvfp4_pack_matches_ref();
        test_kolibri_layout_and_plan();
        test_sigmoid_raw_routing();
        test_nll_strip_tiling();
        test_prefill_max_w_elems();
        test_prefill_moe_supported();
    });
}
