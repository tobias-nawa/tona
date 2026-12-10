// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit test of the portable AVX2 CPU expert path across all 11 supported quant formats, gated and ungated FFNs,
// verified against dequantize_row and (on AVX-512 CPUs) bit-for-bit against the AVX-512 path. No model, no GPU.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <random>
#include <vector>

#include "cpu/experts/experts.h"
#include "gguf/gguf.h"
#include "gguf/quant.h"

#if defined(__x86_64__) || defined(_M_X64)
#include "cpu/experts/experts_internal.h"
#endif

namespace {

#if defined(__x86_64__) || defined(_M_X64)

int fails = 0;
void expect(bool ok, const char* what) {
    if (!ok) std::fprintf(stderr, "FAIL: %s\n", what), fails++;
}

void set_fp16(uint8_t* p, float v) {
    const uint16_t h = tona::fp32_to_fp16(v);
    std::memcpy(p, &h, 2);
}

// Fill random valid blocks for type so scales are finite and non-NaN
std::vector<uint8_t> random_weights(std::mt19937& gen, uint32_t type, int64_t rows, int64_t in) {
    const int64_t rb = tona::cpu::row_bytes(type, in);
    const tona::GgmlTypeInfo* ti = tona::ggml_type_info(type);
    std::vector<uint8_t> w(static_cast<size_t>(rows * rb));
    for (uint8_t& b : w) b = static_cast<uint8_t>(gen());
    auto scale = [&] { return 0.002f + 0.0005f * static_cast<float>(gen() % 40); };
    for (size_t off = 0; off < w.size(); off += ti->block_bytes) {
        if (type == 12) {
            set_fp16(&w[off], scale());
            set_fp16(&w[off + 2], scale());
        } else if (type == 14) {
            set_fp16(&w[off + 208], scale());
        } else if (type == 29) {
            // IQ1_M packs the FP16 super-scale across the top 4 bits of each uint16_t in scales[0..3]
            const uint16_t h = tona::fp32_to_fp16(scale());
            uint16_t sc[4];
            std::memcpy(sc, &w[off + 48], 8);
            for (int k = 0; k < 4; k++)
                sc[k] = static_cast<uint16_t>((sc[k] & 0x0fffu) | (((h >> (4 * k)) & 0xfu) << 12));
            std::memcpy(&w[off + 48], sc, 8);
        } else {
            set_fp16(&w[off], scale());
        }
    }
    return w;
}

void check_format(std::mt19937& gen, uint32_t type, int64_t in) {
    constexpr int NB = 4;
    const int64_t out = 19, rb = tona::cpu::row_bytes(type, in);
    const std::vector<uint8_t> w = random_weights(gen, type, out, in);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> xf(static_cast<size_t>(NB * in)), dq(static_cast<size_t>(NB * in));
    for (float& v : xf) v = dist(gen);
    std::vector<int8_t> xq(static_cast<size_t>(NB * in));
    std::vector<tona::cpu::Q8Meta> xm(static_cast<size_t>(NB * in / 32));
    for (int b = 0; b < NB; b++) tona::cpu::quantize_q8(&xf[b * in], in, &xq[b * in], &xm[b * in / 32]);
    for (int64_t i = 0; i < NB * in; i++) dq[i] = xq[i] * xm[i / 32].d;

    std::vector<float> row(static_cast<size_t>(in));
    for (uint32_t mask : {0b1111u, 0b0111u, 0b0011u, 0b1011u, 0b0001u}) {
        std::vector<float> y2(static_cast<size_t>(NB * out), -7.0f);
        // r0 = 2, r1 = out - 2 gives 15 rows (3x4 + 3x1) so both R=4 pair/quad and R=1 tail paths run
        const tona::cpu::MatvecArgs a2{type,      w.data(), rb, in,   2,         out - 2, xq.data(),
                                       xm.data(), in,       NB, mask, y2.data(), out};
        tona::cpu::detail::avx2::matvec_q8(a2);
#if !defined(_MSC_VER) || defined(__clang__)
        if (tona::cpu::has_avx512_experts()) {
            std::vector<float> y5(static_cast<size_t>(NB * out), -7.0f);
            tona::cpu::MatvecArgs a5 = a2;
            a5.y = y5.data();
            tona::cpu::detail::avx512::matvec_q8(a5);
            expect(std::memcmp(y2.data(), y5.data(), y2.size() * sizeof(float)) == 0,
                   "AVX2 matvec_q8 is bit-identical to AVX-512");
        }
#endif
        double worst = 0;
        for (int64_t r = 2; r < out - 2; r++) {
            tona::dequantize_row(type, w.data() + r * rb, row.data(), in);
            for (int b = 0; b < NB; b++) {
                if (!(mask >> b & 1)) continue;
                double ref = 0, mag = 0;
                for (int64_t i = 0; i < in; i++)
                    ref += static_cast<double>(row[i]) * dq[b * in + i],
                        mag += std::fabs(static_cast<double>(row[i]) * dq[b * in + i]);
                worst = std::max(worst, std::fabs(y2[b * out + r] - ref) / std::max(mag, 1e-20));
            }
        }
        expect(worst < 1e-5, "AVX2 matvec_q8 matches dequantize_row reference");
    }
}

void check_ffn_vs_avx512(const tona::cpu::FfnArgs& args, const std::vector<int64_t>& y2, bool gated) {
#if !defined(_MSC_VER) || defined(__clang__)
    if (!tona::cpu::has_avx512_experts()) return;
    std::vector<int64_t> y5(y2.size());
    tona::cpu::ExpertScratch s5;
    tona::cpu::detail::avx512::experts_ffn_fix(args, y5.data(), s5);
    expect(y2 == y5,
           gated ? "AVX2 gated FFN is bit-identical to AVX-512" : "AVX2 ungated FFN is bit-identical to AVX-512");
#else
    (void)args, (void)y2, (void)gated;
#endif
}

void check_ffn_bitexact(std::mt19937& gen, bool gated) {
    constexpr int NB = 4, NE = 3;
    const int64_t d = 256, ff = 256;
    const uint32_t t_up = gated ? 12u : 16u, t_dn = gated ? 14u : 16u;
    std::vector<std::vector<uint8_t>> wg, wu, wd;
    std::vector<tona::cpu::ExpertW> E;
    for (int e = 0; e < NE; e++) {
        if (gated) wg.push_back(random_weights(gen, t_up, ff, d));
        wu.push_back(random_weights(gen, t_up, ff, d));
        wd.push_back(random_weights(gen, t_dn, d, ff));
        E.push_back(
            {gated ? t_up : 0u, t_up, t_dn, gated ? wg.back().data() : nullptr, wu.back().data(), wd.back().data()});
    }
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> xf(static_cast<size_t>(NB * d)), wgt(static_cast<size_t>(NB * NE), 0.0f);
    for (float& v : xf) v = dist(gen);
    for (int b = 0; b < NB; b++)
        for (int e = 0; e < NE; e++)
            if ((b + e) % 2 == 0) wgt[b * NE + e] = 0.25f + 0.1f * static_cast<float>(e);
    std::vector<int8_t> xq(static_cast<size_t>(NB * d));
    std::vector<tona::cpu::Q8Meta> xm(static_cast<size_t>(NB * d / 32));
    for (int b = 0; b < NB; b++) tona::cpu::quantize_q8(&xf[b * d], d, &xq[b * d], &xm[b * d / 32]);

    std::vector<int64_t> y2(static_cast<size_t>(NB * d));
    tona::cpu::ExpertScratch s2;
    const tona::cpu::FfnArgs args{E, d, ff, xq.data(), xm.data(), NB, wgt.data()};
    tona::cpu::detail::avx2::experts_ffn_fix(args, y2.data(), s2);
    check_ffn_vs_avx512(args, y2, gated);
    std::vector<float> yd(static_cast<size_t>(NB * d));
    tona::cpu::experts_ffn(args, yd.data(), s2);
    bool nonzero = false;
    for (float v : yd) nonzero |= v != 0.0f;
    expect(nonzero, "dispatched experts_ffn produces non-zero output");
}

void check_kquant_row_bytes_and_quantize_edge_cases() {
    // All K-quant types must reject row widths that are not multiples of 256.
    for (uint32_t type : {16u, 17u, 18u, 19u, 21u, 22u, 23u, 29u, 12u, 14u}) {
        bool threw = false;
        try {
            (void)tona::cpu::row_bytes(type, 128);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        expect(threw, "K-quant row_bytes rejects non-multiple of 256");
        expect(tona::cpu::row_bytes(type, 256) > 0, "K-quant row_bytes accepts 256");
    }

    // quantize_q8 must not invoke float-to-int UB on NaN, +/-Inf, or subnormal 1e-40f.
    std::vector<float> bad(128, 0.0f);
    bad[0] = std::numeric_limits<float>::quiet_NaN();
    bad[32] = std::numeric_limits<float>::infinity();
    bad[64] = -std::numeric_limits<float>::infinity();
    bad[96] = 1e-40f;
    std::vector<int8_t> q(128, 42);
    std::vector<tona::cpu::Q8Meta> m(4);
    tona::cpu::quantize_q8(bad.data(), 128, q.data(), m.data());
    for (size_t b = 0; b < 3; ++b) {
        expect(m[b].d == 0.0f && m[b].s0 == 0 && m[b].s1 == 0, "NaN/Inf block zeroes scale and sums");
        for (size_t k = 0; k < 32; ++k) expect(q[b * 32 + k] == 0, "NaN/Inf block zeroes quants");
    }
    expect(std::isfinite(m[3].d), "subnormal block produces finite scale");
}

#endif

}  // namespace

int main() {
    try {
#if defined(__x86_64__) || defined(_M_X64)
        std::mt19937 gen(42);
        for (uint32_t type : {16u, 17u, 19u, 29u, 22u, 18u, 21u, 23u, 20u, 42u, 12u, 14u}) {
            expect(tona::cpu::expert_type_supported(type), "type supported");
            check_format(gen, type, 256);
        }
        // Tail cases (subs % 8 != 0) for formats with 32/64-element blocks
        for (uint32_t type : {20u, 42u})
            for (int64_t in : {64, 128, 192, 320, 384, 448}) check_format(gen, type, in);
        for (uint32_t type : {16u, 17u, 18u, 19u, 29u, 21u, 22u})
            for (int64_t in : {512, 768}) check_format(gen, type, in);
        // Sweep enough rows/blocks of IQ2/IQ3/IQ1_M (1024 cols -> 4 super-blocks/row x 15 rows) to exercise all grid
        // indices
        for (uint32_t type : {16u, 17u, 18u, 21u, 22u, 29u}) check_format(gen, type, 1024);
        check_ffn_bitexact(gen, true);
        check_ffn_bitexact(gen, false);
        check_kquant_row_bytes_and_quantize_edge_cases();
        if (fails) return 1;
#else
        std::puts("cpu_experts_avx2: skipped on non-x86_64");
#endif
        std::puts("cpu_experts_avx2: all passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: exception: %s\n", e.what());
        return 1;
    }
}
