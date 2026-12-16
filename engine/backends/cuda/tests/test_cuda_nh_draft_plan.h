// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host-side unit tests for CUDA NhDrafter Q8 scratch sizing, DFlash validation, and offload calibration modulo
// indexing.
#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "backends/cuda/models/nemotron_h/nh_draft_plan.h"
#include "backends/cuda/share_model.h"
#include "testing/test_support.h"

namespace tona::cuda::test_nh_draft_plan {

template <class Fn>
inline bool throws_runtime(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::runtime_error&) {
        return true;
    }
}

template <class Fn>
inline bool throws_overflow(Fn&& fn) {
    try {
        (void)fn();
        return false;
    } catch (const std::overflow_error&) {
        return true;
    }
}

inline NhDrafterHparams valid_bolt_drafter_hp() {
    NhDrafterHparams h;
    h.d = 4096;
    h.nh = 32;
    h.nkv = 8;
    h.hd = 128;
    h.ff = 12288;
    h.n_layer = 5;
    h.group = 64;
    h.conv_kernel = 2;
    h.swa = 1024;
    h.block_size = 8;
    h.n_taps = 5;
    h.target_d = 4096;
    h.has_lilicorr = true;
    h.has_markov_context = false;
    return h;
}

inline void test_q8_scratch_sizing() {
    // Stock Bolt shape: taps * d (20480) exceeds ff (12288) and nh * 128 (4096).
    EXPECT(nh_drafter_max_q8_k(5, 4096, 12288, 32) == 20480);
    // ff > taps * d: ffn_down input width must govern Q8 scratch.
    EXPECT(nh_drafter_max_q8_k(2, 2048, 12288, 16) == 12288);
    // nh * 128 > taps * d and > ff: attn_output input width must govern Q8 scratch.
    EXPECT(nh_drafter_max_q8_k(1, 1024, 2048, 32) == 4096);
    // d dominates when taps == 1 and both ff and nh * 128 are smaller.
    EXPECT(nh_drafter_max_q8_k(1, 4096, 2048, 8) == 4096);

    // Metadata block count rounds up to 32-element sub-blocks.
    EXPECT(nh_drafter_q8_meta_count(8, 32) == 8);
    EXPECT(nh_drafter_q8_meta_count(8, 33) == 16);
    EXPECT(nh_drafter_q8_meta_count(8, 64) == 16);

    // Overflow checks on huge products.
    EXPECT(throws_overflow([] { return nh_drafter_max_q8_k(std::numeric_limits<size_t>::max() / 2 + 1, 2, 64, 1); }));
    EXPECT(throws_overflow([] { return nh_drafter_max_q8_k(1, 64, 64, std::numeric_limits<size_t>::max() / 64 + 1); }));
}

inline void test_hparam_validation() {
    const NhDrafterHparams base = valid_bolt_drafter_hp();
    validate_nh_drafter_hparams(base);

    auto bad = base;
    bad.has_markov_context = true;
    EXPECT(throws_runtime([&] { validate_nh_drafter_hparams(bad); }));

    bad = base;
    bad.has_lilicorr = false;
    EXPECT(throws_runtime([&] { validate_nh_drafter_hparams(bad); }));

    bad = base;
    bad.group = 0;
    EXPECT(throws_runtime([&] { validate_nh_drafter_hparams(bad); }));

    bad = base;
    bad.group = 3;
    EXPECT(throws_runtime([&] { validate_nh_drafter_hparams(bad); }));

    bad = base;
    bad.nh = 0;
    EXPECT(throws_runtime([&] { validate_nh_drafter_hparams(bad); }));

    bad = base;
    bad.nkv = 0;
    EXPECT(throws_runtime([&] { validate_nh_drafter_hparams(bad); }));

    bad = base;
    bad.nkv = 3;
    EXPECT(throws_runtime([&] { validate_nh_drafter_hparams(bad); }));

    bad = base;
    bad.ff = 0;
    EXPECT(throws_runtime([&] { validate_nh_drafter_hparams(bad); }));

    bad = base;
    bad.n_layer = 0;
    EXPECT(throws_runtime([&] { validate_nh_drafter_hparams(bad); }));

    bad = base;
    bad.n_layer = 257;
    EXPECT(throws_runtime([&] { validate_nh_drafter_hparams(bad); }));

    bad = base;
    bad.n_taps = 0;
    EXPECT(throws_runtime([&] { validate_nh_drafter_hparams(bad); }));

    bad = base;
    bad.swa = 0;
    EXPECT(throws_runtime([&] { validate_nh_drafter_hparams(bad); }));

    // 48 KiB default shared memory boundary: (swa + 16 + 8) * 4 + 4224 <= 49152 => swa <= 11208.
    auto max_swa = base;
    max_swa.swa = 11208;
    EXPECT(nh_drafter_attn_smem_bytes(max_swa.swa) == kCudaDefaultMaxSmemBytes);
    validate_nh_drafter_hparams(max_swa);

    bad = base;
    bad.swa = 11209;
    EXPECT(nh_drafter_attn_smem_bytes(bad.swa) > kCudaDefaultMaxSmemBytes);
    EXPECT(throws_runtime([&] { validate_nh_drafter_hparams(bad); }));

    bad = base;
    bad.swa = static_cast<uint64_t>(std::numeric_limits<int>::max()) + 1ULL;
    EXPECT(throws_runtime([&] { validate_nh_drafter_hparams(bad); }));
}

inline void test_tensor_dim_validation() {
    TensorInfo t{};
    t.name = "blk.0.ffn_gate.weight";
    t.dims = {4096, 12288};
    validate_nh_drafter_mat(t, 4096, 12288);

    // Reject 1D tensor, 3D tensor, and mismatched k or out_rows.
    TensorInfo t1d{};
    t1d.name = "blk.0.ffn_gate.weight";
    t1d.dims = {4096};
    EXPECT(throws_runtime([&] { validate_nh_drafter_mat(t1d, 4096, 12288); }));

    TensorInfo t3d{};
    t3d.name = "blk.0.ffn_gate.weight";
    t3d.dims = {4096, 12288, 1};
    EXPECT(throws_runtime([&] { validate_nh_drafter_mat(t3d, 4096, 12288); }));

    EXPECT(throws_runtime([&] { validate_nh_drafter_mat(t, 2048, 12288); }));
    EXPECT(throws_runtime([&] { validate_nh_drafter_mat(t, 4096, 8192); }));

    TensorInfo base{};
    base.name = "blk.0.attn_conv_base";
    base.dims = {4096, 2, 2};
    validate_nh_drafter_shape(base, {4096, 2, 2});
    EXPECT(throws_runtime([&] { validate_nh_drafter_shape(base, {4096, 2}); }));
    EXPECT(throws_runtime([&] { validate_nh_drafter_shape(base, {4096, 2, 3}); }));
}

inline void test_calibrate_share_modulo() {
    std::vector<int> exps;
    fill_calibration_experts(exps, 4, 1);
    EXPECT(exps == std::vector<int>({0, 0, 0, 0}));

    fill_calibration_experts(exps, 4, 2);
    EXPECT(exps == std::vector<int>({0, 1, 0, 1}));

    fill_calibration_experts(exps, 4, 3);
    EXPECT(exps == std::vector<int>({0, 1, 2, 0}));

    fill_calibration_experts(exps, 4, 4);
    EXPECT(exps == std::vector<int>({0, 1, 2, 3}));

    fill_calibration_experts(exps, 4, 0);
    EXPECT(exps.empty());
    EXPECT(calibration_expert_index(5, 0) == 0);
}

inline void test_target_layers_validation() {
    nh_check_target_layers({0, 20, 40, 60, 87}, 88);
    nh_check_target_layers({0, 1}, 2, 2);
    nh_check_target_layers({87, 0}, 88);

    EXPECT(throws_runtime([] { nh_check_target_layers({0}, 0); }));
    EXPECT(throws_runtime([] { nh_check_target_layers({}, 88); }));
    EXPECT(throws_runtime([] { nh_check_target_layers({0, 1}, 88, 5); }));
    EXPECT(throws_runtime([] { nh_check_target_layers({-1, 0}, 88); }));
    EXPECT(throws_runtime([] { nh_check_target_layers({0, 88}, 88); }));
    EXPECT(throws_runtime([] { nh_check_target_layers({0, 99}, 88); }));
    EXPECT(throws_runtime([] { nh_check_target_layers({0, 10, 10, 20}, 88); }));
}

inline void run_all() {
    test_q8_scratch_sizing();
    test_hparam_validation();
    test_tensor_dim_validation();
    test_calibrate_share_modulo();
    test_target_layers_validation();
}

}  // namespace tona::cuda::test_nh_draft_plan
