// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for overflow-safe prefill dequantization scratch sizing across CUDA MoE prefill engines.
#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>

#include "backends/cuda/models/nemotron_h/nh_plan.h"
#include "backends/cuda/models/qwen4exp/q4_plan.h"
#include "backends/cuda/plan.h"
#include "backends/cuda/tests/unit/test_cuda_early_bank.h"
#include "testing/test_support.h"

namespace test_prefill_scratch {

template <typename Fn>
inline bool throws_overflow(Fn&& fn) {
    try {
        (void)fn();
        return false;
    } catch (const std::overflow_error&) {
        return true;
    }
}

inline void test_qwen35_scratch() {
    tona::Qwen35Hparams h{};
    h.d = 256;
    h.dn_k_heads = 2;
    h.dn_v_heads = 2;
    h.dn_head_dim = 64;
    h.n_head = 4;
    h.n_head_kv = 2;
    h.head_dim = 64;
    h.shexp_ff = 128;
    h.expert_ff = 128;
    h.n_expert = 16;
    // Floor covers 4096-row LM head NLL tile.
    EXPECT(tona::cuda::qwen35_prefill_max_w_elems(h) == size_t{4096} * 256);

    // Shared expert wider than ch, 2*aq, and 4096.
    tona::Qwen35Hparams sh = h;
    sh.shexp_ff = 6144;
    EXPECT(tona::cuda::qwen35_prefill_max_w_elems(sh) == size_t{6144} * 256);

    // Routed expert wider than ch, 2*aq, and 4096.
    tona::Qwen35Hparams ex = h;
    ex.expert_ff = 5120;
    EXPECT(tona::cuda::qwen35_prefill_max_w_elems(ex) == size_t{5120} * 256);

    // Router n_expert wider than ch, 2*aq, and 4096.
    tona::Qwen35Hparams rt = h;
    rt.n_expert = 8192;
    EXPECT(tona::cuda::qwen35_prefill_max_w_elems(rt) == size_t{8192} * 256);

    // MTP eh_proj [d, 2*d] when 2*d exceeds other dims.
    tona::Qwen35Hparams mtp = h;
    mtp.d = 3072;
    EXPECT(tona::cuda::qwen35_prefill_max_w_elems(mtp) == size_t{6144} * 3072);

    // Overflow guard on huge dimensions.
    EXPECT(throws_overflow(
        [] { return tona::cuda::checked_mul_size(std::numeric_limits<size_t>::max() / 2 + 1, 2, "test"); }));
    EXPECT(throws_overflow(
        [] { return tona::cuda::checked_f16_elems(std::numeric_limits<size_t>::max() / 2 + 1, "test"); }));
}

inline void test_q4_scratch() {
    tona::Hparams h{};
    h.d = 2560;
    h.n_hc = 4;
    h.hc_rank = 64;
    h.dn_k_heads = 16;
    h.dn_v_heads = 32;
    h.dn_head_dim = 128;
    h.n_head = 16;
    h.n_head_kv = 2;
    h.head_dim = 256;
    h.idx_heads = 16;
    h.idx_dim = 128;
    h.shexp_ff = 768;
    h.expert_ff = 768;
    h.n_expert = 512;
    // Real Coder 72B shape: PLE key is [n_hc * d, d] = 10240 * 2560 > ch * d (8192 * 2560).
    EXPECT(tona::cuda::q4_prefill_max_w_elems(h) == size_t{10240} * 2560);

    tona::Hparams sh = h;
    sh.shexp_ff = 12288;
    EXPECT(tona::cuda::q4_prefill_max_w_elems(sh) == size_t{12288} * 2560);

    tona::Hparams ex = h;
    ex.expert_ff = 14336;
    EXPECT(tona::cuda::q4_prefill_max_w_elems(ex) == size_t{14336} * 2560);

    tona::Hparams rt = h;
    rt.n_expert = 16384;
    EXPECT(tona::cuda::q4_prefill_max_w_elems(rt) == size_t{16384} * 2560);

    tona::Hparams iq = h;
    iq.idx_heads = 128;
    iq.idx_dim = 128;
    EXPECT(tona::cuda::q4_prefill_max_w_elems(iq) == size_t{16384} * 2560);
}

inline void test_nh_scratch() {
    tona::NemotronHparams h{};
    h.d = 256;
    h.latent = 128;
    h.ssm_inner = 256;
    h.ssm_state = 64;
    h.ssm_heads = 4;
    h.ssm_groups = 2;
    h.n_head = 4;
    h.head_dim = 64;
    h.shexp_ff = 256;
    h.n_expert_max = 64;
    EXPECT(tona::cuda::nh_prefill_max_w_elems(h, 256, 2) == size_t{4096} * 256);

    tona::NemotronHparams rt = h;
    rt.n_expert_max = 6144;
    EXPECT(tona::cuda::nh_prefill_max_w_elems(rt, 256, 2) == size_t{6144} * 256);

    tona::NemotronHparams lt = h;
    lt.latent = 5120;
    EXPECT(tona::cuda::nh_prefill_max_w_elems(lt, 256, 2) == size_t{5120} * 256);

    // Routed expert [max_eff, lat] dominates when max_eff * lat > max_d_rows * d.
    EXPECT(tona::cuda::nh_prefill_max_w_elems(h, 16384, 2) == size_t{16384} * 128);
}

inline void run_all() {
    tona::cuda::test_early_bank::borrow_edges();
    test_qwen35_scratch();
    test_q4_scratch();
    test_nh_scratch();
}

}  // namespace test_prefill_scratch
