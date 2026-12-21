// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "cpu/ops/attn.h"
#include "cpu/ops/conv.h"
#include "cpu/ops/gemm_f16.h"
#include "cpu/ops/gemm_q8.h"
#include "cpu/ops/norm_act.h"
#include "gguf/quant.h"

namespace {

using namespace tona;
using namespace tona::cpu::ops;

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

float det_val(int idx) { return std::sin(static_cast<float>(idx) * 0.37f) * 1.5f; }

std::vector<BlockQ8_0> make_q8_weights(const std::vector<float>& w_f32, int64_t n, int64_t k) {
    const int64_t nb = k / kQ8Block;
    std::vector<BlockQ8_0> blocks(static_cast<size_t>(n * nb));
    for (int64_t r = 0; r < n; ++r) {
        for (int64_t b = 0; b < nb; ++b) {
            const float* src = w_f32.data() + r * k + b * kQ8Block;
            float amax = 0.0f;
            for (int j = 0; j < kQ8Block; ++j) amax = std::max(amax, std::fabs(src[j]));
            const float d = amax / 127.0f;
            const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
            BlockQ8_0& blk = blocks[static_cast<size_t>(r * nb + b)];
            blk.d = fp32_to_fp16(d);
            for (int j = 0; j < kQ8Block; ++j) {
                blk.qs[j] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lroundf(src[j] * id)), -127, 127));
            }
        }
    }
    return blocks;
}

void test_gemm_q8_and_simd_parity() {
    constexpr int64_t kM = 17;
    constexpr int64_t kK = 160;  // 5 blocks (odd count exercises both pair-512 and tail-256)
    constexpr int64_t kN = 19;
    std::vector<float> a_f32(static_cast<size_t>(kM * kK));
    std::vector<float> w_f32(static_cast<size_t>(kN * kK));
    std::vector<float> bias(static_cast<size_t>(kN));
    for (size_t i = 0; i < a_f32.size(); ++i) a_f32[i] = det_val(static_cast<int>(i));
    for (size_t i = 0; i < w_f32.size(); ++i) w_f32[i] = det_val(static_cast<int>(i) + 1000);
    for (size_t i = 0; i < bias.size(); ++i) bias[i] = 0.1f * static_cast<float>(i);

    auto w_blocks = make_q8_weights(w_f32, kN, kK);
    TensorInfo w_info;
    w_info.dims = {static_cast<uint64_t>(kK), static_cast<uint64_t>(kN)};
    w_info.type = 8;
    w_info.data = reinterpret_cast<const uint8_t*>(w_blocks.data());

    // Exact F32 oracle.
    std::vector<float> ref(static_cast<size_t>(kM * kN), 0.0f);
    gemm_f32(GemmF32Args{a_f32.data(), w_f32.data(), bias.data(), ref.data(), kM, kK, kN, 1, false});

    Q8Matrix qa;
    quantize_f32_to_q8(a_f32.data(), kM, kK, qa, 2);

    std::vector<float> out_scalar(static_cast<size_t>(kM * kN));
    std::vector<float> out_auto_1t(static_cast<size_t>(kM * kN));
    std::vector<float> out_auto_4t(static_cast<size_t>(kM * kN));
    gemm_q8_0(GemmQ8Args{&qa, &w_info, bias.data(), out_scalar.data(), 1, false, Q8Kernel::Scalar});
    gemm_q8_0(GemmQ8Args{&qa, &w_info, bias.data(), out_auto_1t.data(), 1, false, Q8Kernel::Auto});
    gemm_q8_0(GemmQ8Args{&qa, &w_info, bias.data(), out_auto_4t.data(), 4, false, Q8Kernel::Auto});

    // Bit-exact across SIMD kernels and thread counts.
    check(std::memcmp(out_scalar.data(), out_auto_1t.data(), out_scalar.size() * sizeof(float)) == 0,
          "Q8_0 SIMD kernel bit-exact vs scalar");
    check(std::memcmp(out_auto_1t.data(), out_auto_4t.data(), out_auto_1t.size() * sizeof(float)) == 0,
          "Q8_0 GEMM bit-identical across 1 vs 4 threads");

    // Relative error vs F32 oracle < 1e-2.
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(out_auto_1t[i]) - static_cast<double>(ref[i]);
        diff_sq += d * d;
        ref_sq += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    const double rel = std::sqrt(diff_sq / std::max(ref_sq, 1e-12));
    check(rel < 1e-2, "Q8_0 GEMM relative L2 error vs F32 oracle < 1e-2");
}

void verify_q8_int8_min_case(int64_t m, int64_t k, int64_t n, const TensorInfo& w_info) {
    const int64_t nb = k / kQ8Block;
    Q8Matrix qa;
    qa.resize(m, k);
    for (int64_t r = 0; r < m; ++r) {
        for (int64_t b = 0; b < nb; ++b) qa.d[static_cast<size_t>(r * nb + b)] = 1.0f;
        for (int64_t j = 0; j < k; ++j) {
            // Row 0 is all -127 to maximize -128 * -127 sign-flip sensitivity; other rows mix negative and positive.
            const int v = (r == 0) ? -127 : ((((static_cast<int>(r * 7 + j * 13)) % 255) - 127));
            qa.q[static_cast<size_t>(r * k + j)] = static_cast<int8_t>(std::clamp(v, -127, 127));
        }
    }

    const size_t out_n = static_cast<size_t>(m * n);
    std::vector<float> ref(out_n, 0.0f);
    gemm_q8_0(GemmQ8Args{&qa, &w_info, nullptr, ref.data(), 1, false, Q8Kernel::Scalar});
    // Row 0, col 0 has all weights == -128 and all activations == -127 -> positive product.
    const float expected_r0c0 = static_cast<float>(k) * 128.0f * 127.0f;
    check(ref[0] == expected_r0c0, "Q8_0 scalar handles -128 weight * -127 activation");

    auto check_kernel = [&](Q8Kernel kind, const char* label) {
        std::vector<float> out(out_n, 0.0f);
        gemm_q8_0(GemmQ8Args{&qa, &w_info, nullptr, out.data(), 1, false, kind});
        check(std::memcmp(ref.data(), out.data(), out_n * sizeof(float)) == 0, label);
    };
    check_kernel(Q8Kernel::Auto, "Q8_0 Auto matches scalar with -128 weights and negative activations");
    if (has_q8_avx2()) {
        check_kernel(Q8Kernel::Avx2, "Q8_0 AVX2 matches scalar with -128 weights and negative activations");
    }
    if (has_q8_avx512_vnni()) {
        check_kernel(Q8Kernel::Avx512Vnni,
                     "Q8_0 AVX-512 VNNI matches scalar with -128 weights and negative activations");
    }
}

void test_gemm_q8_int8_min_weight() {
    constexpr int64_t kK = 96;  // 3 blocks (pair + tail)
    constexpr int64_t kN = 6;
    const int64_t nb = kK / kQ8Block;
    std::vector<BlockQ8_0> w_blocks(static_cast<size_t>(kN * nb));
    for (int64_t c = 0; c < kN; ++c) {
        for (int64_t b = 0; b < nb; ++b) {
            BlockQ8_0& blk = w_blocks[static_cast<size_t>(c * nb + b)];
            blk.d = fp32_to_fp16(c == 0 ? 1.0f : 0.25f);
            for (int j = 0; j < kQ8Block; ++j) {
                blk.qs[j] = (c == 0 || (j & 1) == 0) ? static_cast<int8_t>(-128) : static_cast<int8_t>((j * 9) - 120);
            }
        }
    }
    TensorInfo w_info;
    w_info.dims = {static_cast<uint64_t>(kK), static_cast<uint64_t>(kN)};
    w_info.type = 8;
    w_info.data = reinterpret_cast<const uint8_t*>(w_blocks.data());

    verify_q8_int8_min_case(1, kK, kN, w_info);
    verify_q8_int8_min_case(5, kK, kN, w_info);
}

void test_gemm_f16() {
    constexpr int64_t kM = 8, kK = 64, kN = 12;
    std::vector<float> a(kM * kK), w_f32(kN * kK), bias(kN);
    std::vector<uint16_t> w_f16(kN * kK);
    for (size_t i = 0; i < a.size(); ++i) a[i] = det_val(static_cast<int>(i));
    for (size_t i = 0; i < w_f32.size(); ++i) {
        w_f16[i] = fp32_to_fp16(det_val(static_cast<int>(i) + 50));
        w_f32[i] = fp16_to_fp32(w_f16[i]);
    }
    for (size_t i = 0; i < bias.size(); ++i) bias[i] = 0.25f;

    std::vector<float> out_f16(kM * kN), out_ref(kM * kN);
    gemm_f16(GemmF16Args{a.data(), w_f16.data(), bias.data(), out_f16.data(), kM, kK, kN, 2, false});
    gemm_f32(GemmF32Args{a.data(), w_f32.data(), bias.data(), out_ref.data(), kM, kK, kN, 1, false});
    for (size_t i = 0; i < out_f16.size(); ++i) {
        check(std::fabs(out_f16[i] - out_ref[i]) < 1e-4f, "F16 GEMM matches dequantized F32");
    }
}

void test_conv_and_bn_folding() {
    const std::vector<float> w = {2.0f, 0.5f};
    const std::vector<float> b = {0.1f, -0.3f};
    const std::vector<float> mean = {0.25f, -0.5f};
    const std::vector<float> var = {4.0f, 0.25f};
    const auto bn = fold_batch_norm_1d(w.data(), b.data(), mean.data(), var.data(), 2, 1e-5f);

    // Depthwise 1D conv k=3 pad=1 with identity kernel [0, 1, 0] + folded BN equals exact BN formula.
    const std::vector<float> in = {1.0f, 2.0f, -1.0f, 0.5f, 3.0f, -2.0f};
    const std::vector<float> kw = {0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    std::vector<float> out(in.size());
    dw_conv1d_f32(Conv1dArgs{in.data(), kw.data(), nullptr, out.data(), 3, 2, 2, 3, 1, 1, 1, &bn, 1});
    for (int t = 0; t < 3; ++t) {
        for (int c = 0; c < 2; ++c) {
            const float x = in[static_cast<size_t>(t) * 2 + c];
            const float expected = (x - mean[static_cast<size_t>(c)]) / std::sqrt(var[static_cast<size_t>(c)] + 1e-5f) *
                                       w[static_cast<size_t>(c)] +
                                   b[static_cast<size_t>(c)];
            check(std::fabs(out[static_cast<size_t>(t) * 2 + c] - expected) < 1e-5f, "DWConv1D + folded BN exact");
        }
    }

    // Conv2D 3x3 s2 output dimension and ReLU.
    std::vector<float> img(size_t{6} * 8, 1.0f);
    std::vector<float> cw(size_t{2} * 9, 1.0f);
    std::vector<float> cb = {-100.0f, 0.0f};
    std::vector<float> c2_out(size_t{3} * 4 * 2);
    conv2d_3x3_s2_f32(Conv2dArgs{img.data(), cw.data(), cb.data(), c2_out.data(), 6, 8, 1, 2, true, 2});
    check(c2_out[0] == 0.0f && c2_out[1] == 4.0f, "Conv2D 3x3 s2 ReLU and corner sum");
}

void test_relpos_rope_and_groupnorm() {
    // rel_shift: verify out[0, i, j] = in[0, i, (T - 1) - i + j]
    constexpr int kT = 4;
    constexpr size_t kRawCols = static_cast<size_t>(2 * kT - 1);
    std::vector<float> raw(static_cast<size_t>(kT) * kRawCols);
    for (int i = 0; i < kT; ++i) {
        for (int m = 0; m < 2 * kT - 1; ++m)
            raw[static_cast<size_t>(i) * kRawCols + m] = static_cast<float>((kT - 1) - m);
    }
    std::vector<float> shifted(static_cast<size_t>(kT) * kT);
    rel_shift(raw.data(), shifted.data(), 1, kT);
    for (int i = 0; i < kT; ++i) {
        for (int j = 0; j < kT; ++j) {
            check(shifted[static_cast<size_t>(i) * kT + j] == static_cast<float>(i - j), "rel_shift distance i - j");
        }
    }

    // NeoX RoPE preserves L2 norm of every vector.
    std::vector<float> rx = {1.0f, 2.0f, 3.0f, 4.0f, -1.0f, 0.5f, 2.0f, -0.5f};
    const float norm_before = rx[0] * rx[0] + rx[1] * rx[1] + rx[2] * rx[2] + rx[3] * rx[3];
    rope_neox_inplace(RopeNeoxArgs{rx.data(), 2, 1, 4, 3, 10000.0f});
    const float norm_after = rx[0] * rx[0] + rx[1] * rx[1] + rx[2] * rx[2] + rx[3] * rx[3];
    check(std::fabs(norm_before - norm_after) < 1e-4f, "NeoX RoPE preserves norm");

    // GroupNorm(1) produces zero mean, unit variance across [T, C].
    std::vector<float> gx = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    std::vector<float> gy(6);
    group_norm(GroupNormArgs{gx.data(), nullptr, nullptr, gy.data(), 2, 3, 1, 1e-5f});
    double mean = 0.0;
    for (float v : gy) mean += v;
    check(std::fabs(mean / 6.0) < 1e-5, "GroupNorm(1) zero mean");

    // RelPos SDPA determinism across 1 vs 2 threads.
    constexpr int kH = 2, kD = 8;
    constexpr size_t kHd = static_cast<size_t>(kH) * kD;
    constexpr size_t kQSize = static_cast<size_t>(kT) * kHd;
    std::vector<float> q(kQSize), k(kQSize), v(kQSize), p(kRawCols * kHd);
    std::vector<float> u(kHd, 0.1f), vb(kHd, -0.1f);
    for (size_t i = 0; i < q.size(); ++i) q[i] = det_val(static_cast<int>(i));
    for (size_t i = 0; i < k.size(); ++i) k[i] = det_val(static_cast<int>(i) + 17);
    for (size_t i = 0; i < v.size(); ++i) v[i] = det_val(static_cast<int>(i) + 31);
    for (size_t i = 0; i < p.size(); ++i) p[i] = det_val(static_cast<int>(i) + 53);
    std::vector<float> o1(kQSize), o2(kQSize);
    sdpa_relpos(RelPosSdpaArgs{q.data(), k.data(), v.data(), p.data(), u.data(), vb.data(), o1.data(), kT, kH, kD, 1});
    sdpa_relpos(RelPosSdpaArgs{q.data(), k.data(), v.data(), p.data(), u.data(), vb.data(), o2.data(), kT, kH, kD, 2});
    check(std::memcmp(o1.data(), o2.data(), o1.size() * sizeof(float)) == 0, "RelPos SDPA bit-exact 1 vs 2 threads");
}

void test_conv_variants() {
    // Multi-channel Conv2D 3x3 s2 (c_in=2), DWConv2D 3x3 s2, PWConv2D 1x1, dilated Conv1D, and multi-thread DWConv1D.
    constexpr int kH = 16, kW = 8, kC = 4;
    std::vector<float> img(static_cast<size_t>(kH) * kW * 2, 0.5f);
    std::vector<float> w_mc(static_cast<size_t>(kC) * 2 * 9, 0.1f);
    std::vector<float> b_mc(kC, 0.05f);
    std::vector<float> out_mc1(static_cast<size_t>(8) * 4 * kC);
    std::vector<float> out_mc2(out_mc1.size());
    conv2d_3x3_s2_f32(Conv2dArgs{img.data(), w_mc.data(), b_mc.data(), out_mc1.data(), kH, kW, 2, kC, true, 1});
    conv2d_3x3_s2_f32(Conv2dArgs{img.data(), w_mc.data(), b_mc.data(), out_mc2.data(), kH, kW, 2, kC, true, 2});
    check(std::memcmp(out_mc1.data(), out_mc2.data(), out_mc1.size() * sizeof(float)) == 0,
          "Multi-channel Conv2D 1 vs 2 threads bit-exact");

    std::vector<float> dw_w(static_cast<size_t>(kC) * 9, 0.2f);
    std::vector<float> dw_out(static_cast<size_t>(4) * 2 * kC);
    dw_conv2d_3x3_s2_f32(Conv2dArgs{out_mc1.data(), dw_w.data(), b_mc.data(), dw_out.data(), 8, 4, kC, kC, true, 2});
    std::vector<float> pw_w(static_cast<size_t>(kC) * kC, 0.25f);
    std::vector<float> pw_out(dw_out.size());
    pw_conv2d_1x1_f32(Conv2dArgs{dw_out.data(), pw_w.data(), b_mc.data(), pw_out.data(), 4, 2, kC, kC, true, 2});
    for (float v : pw_out) check(v >= 0.0f && std::isfinite(v), "DWConv2D + PWConv2D ReLU finite");

    // Dilated general Conv1D (dilation=2, t_in=20, 1 vs 2 threads) and parallel DWConv1D.
    constexpr int kT = 20;
    std::vector<float> seq(static_cast<size_t>(kT) * kC);
    for (size_t i = 0; i < seq.size(); ++i) seq[i] = det_val(static_cast<int>(i));
    std::vector<float> c1_w(static_cast<size_t>(kC) * kC * 3, 0.1f);
    std::vector<float> c1_o1(seq.size()), c1_o2(seq.size());
    conv1d_f32(Conv1dArgs{seq.data(), c1_w.data(), b_mc.data(), c1_o1.data(), kT, kC, kC, 3, 1, 2, 2, nullptr, 1});
    conv1d_f32(Conv1dArgs{seq.data(), c1_w.data(), b_mc.data(), c1_o2.data(), kT, kC, kC, 3, 1, 2, 2, nullptr, 2});
    check(std::memcmp(c1_o1.data(), c1_o2.data(), c1_o1.size() * sizeof(float)) == 0,
          "Dilated Conv1D 1 vs 2 threads bit-exact");

    std::vector<float> dw1_w(static_cast<size_t>(kC) * 3, 0.3f);
    std::vector<float> dw1_o1(seq.size()), dw1_o2(seq.size());
    dw_conv1d_f32(Conv1dArgs{seq.data(), dw1_w.data(), b_mc.data(), dw1_o1.data(), kT, kC, kC, 3, 1, 1, 1, nullptr, 1});
    dw_conv1d_f32(Conv1dArgs{seq.data(), dw1_w.data(), b_mc.data(), dw1_o2.data(), kT, kC, kC, 3, 1, 1, 1, nullptr, 2});
    check(std::memcmp(dw1_o1.data(), dw1_o2.data(), dw1_o1.size() * sizeof(float)) == 0,
          "Parallel DWConv1D 1 vs 2 threads bit-exact");
}

void test_sdpa_and_norm_variants() {
    // Bidirectional SDPA, Causal GQA SDPA (4 Q heads, 2 KV heads), and Cross-Attention SDPA.
    constexpr int kTq = 4, kTkv = 6, kHq = 4, kHkv = 2, kDim = 8;
    std::vector<float> q(static_cast<size_t>(kTq) * kHq * kDim);
    std::vector<float> k(static_cast<size_t>(kTkv) * kHkv * kDim);
    std::vector<float> v(static_cast<size_t>(kTkv) * kHkv * kDim);
    for (size_t i = 0; i < q.size(); ++i) q[i] = det_val(static_cast<int>(i));
    for (size_t i = 0; i < k.size(); ++i) k[i] = det_val(static_cast<int>(i) + 11);
    for (size_t i = 0; i < v.size(); ++i) v[i] = det_val(static_cast<int>(i) + 29);

    std::vector<float> o_bi1(q.size()), o_bi2(q.size());
    sdpa_bidirectional(SdpaArgs{q.data(), k.data(), v.data(), o_bi1.data(), kTq, kTkv, kHq, kHkv, kDim, 0, 1});
    sdpa_bidirectional(SdpaArgs{q.data(), k.data(), v.data(), o_bi2.data(), kTq, kTkv, kHq, kHkv, kDim, 0, 2});
    check(std::memcmp(o_bi1.data(), o_bi2.data(), o_bi1.size() * sizeof(float)) == 0, "Bidirectional SDPA 1 vs 2t");

    std::vector<float> o_c1(q.size()), o_c2(q.size());
    sdpa_causal_gqa(SdpaArgs{q.data(), k.data(), v.data(), o_c1.data(), kTq, kTkv, kHq, kHkv, kDim, 0, 2});
    // Mutating future key/value at j=5 must not affect query i=0 under causal masking.
    std::vector<float> v_mod = v;
    for (size_t i = static_cast<size_t>(5) * kHkv * kDim; i < v_mod.size(); ++i) v_mod[i] = 99.0f;
    sdpa_causal_gqa(SdpaArgs{q.data(), k.data(), v_mod.data(), o_c2.data(), kTq, kTkv, kHq, kHkv, kDim, 0, 1});
    const size_t first_row = static_cast<size_t>(kHq) * kDim;
    check(std::equal(o_c1.begin(), o_c1.begin() + static_cast<ptrdiff_t>(first_row), o_c2.begin()),
          "Causal GQA masks future positions");

    std::vector<float> o_x(q.size());
    sdpa_cross(SdpaArgs{q.data(), k.data(), v.data(), o_x.data(), kTq, kTkv, kHq, kHkv, kDim, 0, 2});
    check(std::memcmp(o_bi1.data(), o_x.data(), o_x.size() * sizeof(float)) == 0, "Cross-attention matches full SDPA");

    // RMSNorm, GELU, ReLU, SwiGLU, parallel SiLU, parallel GLU.
    std::vector<float> act(8192);
    for (size_t i = 0; i < act.size(); ++i) act[i] = det_val(static_cast<int>(i));
    std::vector<float> rms_out(16), w_rms(8, 1.0f);
    rms_norm(act.data(), w_rms.data(), rms_out.data(), 2, 8, 1e-5f);
    check(std::isfinite(rms_out[0]), "RMSNorm finite");
    silu_inplace(act.data(), act.size(), 2);
    gelu_erf_inplace(act.data(), 64);
    relu_inplace(act.data(), 64);
    std::vector<float> sw(64);
    swiglu(act.data(), act.data() + 64, sw.data(), 64);
    std::vector<float> glu_out(static_cast<size_t>(20) * 8);
    glu(act.data(), glu_out.data(), 20, 8, 2);
    check(std::isfinite(sw[0]) && std::isfinite(glu_out[0]), "SwiGLU and parallel GLU finite");
}

// Output channels in blocks of eight plus a tail, dilation and padding: within the float bound of the exact sum,
// and the same bits for any thread count
void test_conv1d_blocks() {
    constexpr int kTb = 40, kCi = 24, kCo = 19, kKb = 5, kDil = 2, kPad = 4;
    std::vector<float> in(static_cast<size_t>(kTb) * kCi), w(static_cast<size_t>(kCo) * kCi * kKb), b(kCo);
    for (size_t i = 0; i < in.size(); ++i) in[i] = det_val(static_cast<int>(i) + 3);
    for (size_t i = 0; i < w.size(); ++i) w[i] = det_val(static_cast<int>(i) + 11);
    for (int i = 0; i < kCo; ++i) b[static_cast<size_t>(i)] = det_val(i + 5);
    std::vector<float> o1(static_cast<size_t>(kTb) * kCo), o4(o1.size());
    conv1d_f32(Conv1dArgs{in.data(), w.data(), b.data(), o1.data(), kTb, kCi, kCo, kKb, 1, kPad, kDil, nullptr, 1});
    conv1d_f32(Conv1dArgs{in.data(), w.data(), b.data(), o4.data(), kTb, kCi, kCo, kKb, 1, kPad, kDil, nullptr, 4});
    check(std::memcmp(o1.data(), o4.data(), o1.size() * sizeof(float)) == 0, "Conv1D blocks: threads, same bits");
    bool within = true;
    for (int t = 0; t < kTb; ++t) {
        for (int oc = 0; oc < kCo; ++oc) {
            double sum = b[static_cast<size_t>(oc)], mag = std::fabs(sum);
            for (int k = 0; k < kKb; ++k) {
                const int ti = t + k * kDil - kPad;
                if (ti < 0 || ti >= kTb) continue;
                for (int ic = 0; ic < kCi; ++ic) {
                    const double p = static_cast<double>(in[static_cast<size_t>(ti) * kCi + ic]) *
                                     w[(static_cast<size_t>(oc) * kCi + ic) * kKb + k];
                    sum += p;
                    mag += std::fabs(p);
                }
            }
            const double err = std::fabs(o1[static_cast<size_t>(t) * kCo + oc] - sum);
            if (err > 2.0 * kKb * kCi * std::ldexp(1.0, -24) * mag) within = false;
        }
    }
    check(within, "Conv1D blocks: within the float bound of the exact result");
}

void test_audit_edge_cases_and_packed_conv() {
    // CORE-P2-3: NaN / Inf / subnormal 1e-40f in quantize_f32_to_q8 must not cause UB.
    std::vector<float> bad(128, 0.0f);
    bad[0] = std::numeric_limits<float>::quiet_NaN();
    bad[32] = std::numeric_limits<float>::infinity();
    bad[64] = -std::numeric_limits<float>::infinity();
    bad[96] = 1e-40f;
    Q8Matrix qm;
    quantize_f32_to_q8(bad.data(), 1, 128, qm, 1);
    check(qm.d.size() == 4, "quantize_f32_to_q8 outputs 4 blocks");
    for (size_t b = 0; b < 4; ++b) {
        check(qm.d[b] == 0.0f, "NaN/Inf/subnormal overflow block zeroes scale");
        for (size_t j = 0; j < 32; ++j) check(qm.q[b * 32 + j] == 0, "bad block zeroes quants");
    }

    // CORE-P2-4: group_norm returns cleanly on empty or invalid dimensions without div-by-zero or throw.
    std::vector<float> gx(6, 1.0f), gy(6, 7.0f);
    group_norm(GroupNormArgs{gx.data(), nullptr, nullptr, gy.data(), 0, 3, 1, 1e-5f});
    group_norm(GroupNormArgs{gx.data(), nullptr, nullptr, gy.data(), 2, 0, 1, 1e-5f});
    group_norm(GroupNormArgs{gx.data(), nullptr, nullptr, gy.data(), 2, 3, 0, 1e-5f});
    group_norm(GroupNormArgs{gx.data(), nullptr, nullptr, gy.data(), 2, 3, 2, 1e-5f});
    check(gy[0] == 7.0f, "group_norm leaves output untouched on invalid/empty dims");

    // CORE-P1-6: pre-packed conv weights match unpacked conv bit-for-bit.
    constexpr int kT = 16, kC = 4, kK = 3;
    std::vector<float> seq(static_cast<size_t>(kT) * kC);
    for (size_t i = 0; i < seq.size(); ++i) seq[i] = det_val(static_cast<int>(i));
    std::vector<float> c1_w(static_cast<size_t>(kC) * kC * kK);
    for (size_t i = 0; i < c1_w.size(); ++i) c1_w[i] = det_val(static_cast<int>(i) + 7);
    const std::vector<float> c1_pk = pack_conv1d_okc(c1_w.data(), kC, kC, kK);
    std::vector<float> o_raw(seq.size()), o_pk(seq.size());
    conv1d_f32(Conv1dArgs{seq.data(), c1_w.data(), nullptr, o_raw.data(), kT, kC, kC, kK, 1, 1, 1, nullptr, 2, false});
    conv1d_f32(Conv1dArgs{seq.data(), c1_pk.data(), nullptr, o_pk.data(), kT, kC, kC, kK, 1, 1, 1, nullptr, 2, true});
    check(std::memcmp(o_raw.data(), o_pk.data(), o_raw.size() * sizeof(float)) == 0,
          "Pre-packed Conv1D matches unpacked bit-for-bit");

    test_conv1d_blocks();

    std::vector<float> dw_w(static_cast<size_t>(kC) * kK);
    for (size_t i = 0; i < dw_w.size(); ++i) dw_w[i] = det_val(static_cast<int>(i) + 19);
    const std::vector<float> dw_pk = pack_dw_conv1d_kc(dw_w.data(), kC, kK);
    dw_conv1d_f32(
        Conv1dArgs{seq.data(), dw_w.data(), nullptr, o_raw.data(), kT, kC, kC, kK, 1, 1, 1, nullptr, 2, false});
    dw_conv1d_f32(
        Conv1dArgs{seq.data(), dw_pk.data(), nullptr, o_pk.data(), kT, kC, kC, kK, 1, 1, 1, nullptr, 2, true});
    check(std::memcmp(o_raw.data(), o_pk.data(), o_raw.size() * sizeof(float)) == 0,
          "Pre-packed DWConv1D matches unpacked bit-for-bit");

    // Reusable SDPA scratch matches fresh scratch bit-for-bit across multiple calls.
    std::vector<SdpaScratch> sdpa_sc;
    std::vector<float> q(size_t{4} * 2 * 8, 0.25f), o1(q.size()), o2(q.size());
    sdpa_bidirectional(SdpaArgs{q.data(), q.data(), q.data(), o1.data(), 4, 4, 2, 2, 8, 0, 2, nullptr});
    sdpa_bidirectional(SdpaArgs{q.data(), q.data(), q.data(), o2.data(), 4, 4, 2, 2, 8, 0, 2, &sdpa_sc});
    sdpa_bidirectional(SdpaArgs{q.data(), q.data(), q.data(), o2.data(), 4, 4, 2, 2, 8, 0, 2, &sdpa_sc});
    check(std::memcmp(o1.data(), o2.data(), o1.size() * sizeof(float)) == 0,
          "Reusable SdpaScratch bit-identical across calls");
}

void test_conv1d_large_dilation_no_overflow() {
    constexpr int kT = 4, kC = 2, kK = 5, kDil = 1073741825;
    constexpr int64_t kPad = static_cast<int64_t>(kK / 2) * kDil;
    const std::vector<float> in = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    // Only the center tap (k=2) lands in [0, kT); set center tap weights to 2.0 for both channels.
    std::vector<float> w_gen(static_cast<size_t>(kC) * kC * kK, 0.0f);
    w_gen[0 * kC * kK + 0 * kK + 2] = 2.0f;
    w_gen[1 * kC * kK + 1 * kK + 2] = 2.0f;
    std::vector<float> out(in.size(), 0.0f);
    conv1d_f32(Conv1dArgs{in.data(), w_gen.data(), nullptr, out.data(), kT, kC, kC, kK, 1, kPad, kDil, nullptr, 1});
    bool gen_ok = true;
    for (size_t i = 0; i < in.size(); ++i) gen_ok = gen_ok && (std::fabs(out[i] - 2.0f * in[i]) < 1e-6f);
    check(gen_ok, "conv1d_f32 large dilation computes center tap in 64-bit without overflow");

    std::vector<float> w_dw(static_cast<size_t>(kC) * kK, 0.0f);
    w_dw[0 * kK + 2] = 3.0f;
    w_dw[1 * kK + 2] = 3.0f;
    std::fill(out.begin(), out.end(), 0.0f);
    dw_conv1d_f32(Conv1dArgs{in.data(), w_dw.data(), nullptr, out.data(), kT, kC, kC, kK, 1, kPad, kDil, nullptr, 1});
    bool dw_ok = true;
    for (size_t i = 0; i < in.size(); ++i) dw_ok = dw_ok && (std::fabs(out[i] - 3.0f * in[i]) < 1e-6f);
    check(dw_ok, "dw_conv1d_f32 large dilation computes center tap in 64-bit without overflow");
}

}  // namespace

int main() {
    test_gemm_q8_and_simd_parity();
    test_gemm_q8_int8_min_weight();
    test_gemm_f16();
    test_conv_and_bn_folding();
    test_relpos_rope_and_groupnorm();
    test_conv_variants();
    test_sdpa_and_norm_variants();
    test_audit_edge_cases_and_packed_conv();
    test_conv1d_large_dilation_no_overflow();
    if (g_failures > 0) {
        std::fprintf(stderr, "test_audio_ops: %d failure(s)\n", g_failures);
        return EXIT_FAILURE;
    }
    std::printf("test_audio_ops: ok\n");
    return EXIT_SUCCESS;
}
