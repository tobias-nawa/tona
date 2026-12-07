// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host verification helpers for M0: bit-exact dequant, matvec determinism/accuracy, GQA and DeltaNet CPU oracles.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "m0_attn.h"
#include "m0_deltanet.h"
#include "m0_matvec.h"
#include "model/quant.h"

namespace tona::cuda_m0 {

struct QuantSpec {
    uint32_t type;
    const char* name;
    int block_elems;
    int block_bytes;
};

constexpr QuantSpec kAllFormats[] = {
    {1, "F16", 1, 2},        {30, "BF16", 1, 2},     {8, "Q8_0", 32, 34},      {12, "Q4_K", 256, 144},
    {14, "Q6_K", 256, 210},  {20, "IQ4_NL", 32, 18}, {23, "IQ4_XS", 256, 136}, {18, "IQ3_XXS", 256, 98},
    {21, "IQ3_S", 256, 110}, {22, "IQ2_S", 256, 82}, {16, "IQ2_XXS", 256, 66}, {42, "Q2_0", 64, 18},
};

inline void scrub_fp16(uint8_t* p, std::mt19937& rng) {
    uint16_t h = static_cast<uint16_t>(rng());
    // Avoid NaN/Inf exponent (0x1F) and tiny/huge overflow scales so every dequantized float is finite.
    uint16_t exp = (h >> 10) & 0x1Fu;
    if (exp == 0x1Fu || exp > 20u) exp = static_cast<uint16_t>(rng() % 18u + 1u);
    h = static_cast<uint16_t>((h & 0x83FFu) | (exp << 10));
    std::memcpy(p, &h, 2);
}

inline void fill_valid_blocks(const QuantSpec& qs, std::vector<uint8_t>& buf, int n_elems, uint32_t seed) {
    const int n_blks = n_elems / qs.block_elems;
    buf.resize(static_cast<size_t>(n_blks) * qs.block_bytes);
    std::mt19937 rng(seed);
    for (auto& b : buf) b = static_cast<uint8_t>(rng() & 0xFFu);
    for (int i = 0; i < n_blks; ++i) {
        uint8_t* p = buf.data() + static_cast<size_t>(i) * qs.block_bytes;
        if (qs.type == 1) {
            scrub_fp16(p, rng);
        } else if (qs.type == 30) {
            uint16_t bf = static_cast<uint16_t>(rng());
            uint16_t exp = (bf >> 7) & 0xFFu;
            if (exp == 0xFFu || exp > 135u || exp < 115u) exp = static_cast<uint16_t>(120u + (rng() % 12u));
            bf = static_cast<uint16_t>((bf & 0x807Fu) | (exp << 7));
            std::memcpy(p, &bf, 2);
        } else if (qs.type == 12) {
            scrub_fp16(p, rng);
            scrub_fp16(p + 2, rng);
        } else if (qs.type == 14) {
            scrub_fp16(p + 208, rng);
        } else {
            scrub_fp16(p, rng);
        }
    }
}

inline void verify_dequant_all() {
    for (const auto& qs : kAllFormats) {
        const int n = std::max(4096, qs.block_elems * 32);
        std::vector<uint8_t> raw;
        fill_valid_blocks(qs, raw, n, 1000u + qs.type);
        std::vector<float> cpu(n, 0.0f);
        std::vector<float> gpu(n, 0.0f);
        tona::dequantize_row(qs.type, raw.data(), cpu.data(), n);

        uint8_t* d_src = nullptr;
        float* d_dst = nullptr;
        M0_CHECK(cudaMalloc(&d_src, raw.size()));
        M0_CHECK(cudaMalloc(&d_dst, static_cast<size_t>(n) * sizeof(float)));
        M0_CHECK(cudaMemcpy(d_src, raw.data(), raw.size(), cudaMemcpyHostToDevice));
        launch_dequant_f32(qs.type, d_src, d_dst, n);
        M0_CHECK(cudaDeviceSynchronize());
        M0_CHECK(cudaMemcpy(gpu.data(), d_dst, static_cast<size_t>(n) * sizeof(float), cudaMemcpyDeviceToHost));
        M0_CHECK(cudaFree(d_dst));
        M0_CHECK(cudaFree(d_src));

        int diffs = 0;
        float max_err = 0.0f;
        for (int i = 0; i < n; ++i) {
            if (std::memcmp(&cpu[i], &gpu[i], 4) != 0) {
                ++diffs;
                max_err = std::max(max_err, std::fabs(cpu[i] - gpu[i]));
            }
        }
        printf(
            "{\"test\":\"verify_deq\",\"format\":\"%s\",\"type\":%u,\"elems\":%d,\"bit_diffs\":%d,\"max_err\":%.6g}\n",
            qs.name, qs.type, n, diffs, max_err);
        if (diffs != 0) {
            fprintf(stderr, "FAIL: dequant %s had %d bit diffs (max_err=%g)\n", qs.name, diffs, max_err);
            exit(4);
        }
    }
}

inline void verify_matvec_one(const QuantSpec& qs, const std::vector<float>& hx, float* d_xf, int8_t* d_xq,
                              Q8Meta* d_meta, float* d_y) {
    const int k = static_cast<int>(hx.size());
    const int out = 128;
    const int64_t row_bytes = static_cast<int64_t>(k / qs.block_elems) * qs.block_bytes;
    std::vector<uint8_t> raw;
    fill_valid_blocks(qs, raw, out * k, 2000u + qs.type);

    std::vector<float> ref(out, 0.0f);
    std::vector<float> row_f(k);
    for (int r = 0; r < out; ++r) {
        tona::dequantize_row(qs.type, raw.data() + r * row_bytes, row_f.data(), k);
        double acc = 0.0;
        for (int j = 0; j < k; ++j) acc += static_cast<double>(row_f[j]) * hx[j];
        ref[r] = static_cast<float>(acc);
    }
    uint8_t* d_w = nullptr;
    M0_CHECK(cudaMalloc(&d_w, raw.size()));
    M0_CHECK(cudaMemcpy(d_w, raw.data(), raw.size(), cudaMemcpyHostToDevice));
    std::vector<float> y1(out);
    MatvecArgs a{d_w, d_xq, d_meta, d_xf, d_y, row_bytes, row_bytes * out, k, out, 1, 1};
    launch_matvec(qs.type, a);
    M0_CHECK(cudaDeviceSynchronize());
    M0_CHECK(cudaMemcpy(y1.data(), d_y, out * sizeof(float), cudaMemcpyDeviceToHost));

    int det_diffs = 0;
    for (int nb : {2, 4, 8}) {
        a.nb = nb;
        launch_matvec(qs.type, a);
        M0_CHECK(cudaDeviceSynchronize());
        std::vector<float> yb(out * nb);
        M0_CHECK(cudaMemcpy(yb.data(), d_y, yb.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int b = 0; b < nb; ++b) {
            if (std::memcmp(y1.data(), yb.data() + b * out, out * sizeof(float)) != 0) ++det_diffs;
        }
    }
    double num = 0.0;
    double den = 0.0;
    for (int r = 0; r < out; ++r) {
        double d = static_cast<double>(y1[r]) - ref[r];
        num += d * d;
        den += static_cast<double>(ref[r]) * ref[r];
    }
    const double rel_l2 = std::sqrt(num / std::max(den, 1e-12));
    printf("{\"test\":\"verify_mv\",\"format\":\"%s\",\"det_diffs\":%d,\"rel_l2\":%.6g}\n", qs.name, det_diffs, rel_l2);
    M0_CHECK(cudaFree(d_w));
    if (det_diffs != 0 || rel_l2 > 0.02) {
        fprintf(stderr, "FAIL: matvec %s det_diffs=%d rel_l2=%g\n", qs.name, det_diffs, rel_l2);
        exit(4);
    }
}

inline void verify_matvec_all() {
    const int k = 1024;
    const int out = 128;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> hx(k);
    for (float& v : hx) v = dist(rng);
    std::vector<float> hx8(static_cast<size_t>(k) * 8);
    for (int b = 0; b < 8; ++b) std::memcpy(hx8.data() + b * k, hx.data(), k * sizeof(float));

    float *d_xf = nullptr, *d_y = nullptr;
    int8_t* d_xq = nullptr;
    Q8Meta* d_meta = nullptr;
    M0_CHECK(cudaMalloc(&d_xf, hx8.size() * sizeof(float)));
    M0_CHECK(cudaMalloc(&d_xq, hx8.size()));
    M0_CHECK(cudaMalloc(&d_meta, (hx8.size() / 32) * sizeof(Q8Meta)));
    M0_CHECK(cudaMalloc(&d_y, static_cast<size_t>(out) * 8 * sizeof(float)));
    M0_CHECK(cudaMemcpy(d_xf, hx8.data(), hx8.size() * sizeof(float), cudaMemcpyHostToDevice));
    const int subs = static_cast<int>(hx8.size() / 32);
    k_quantize_x_q8<<<(subs + 7) / 8, 256>>>(d_xf, d_xq, d_meta, k, 8);
    M0_CHECK(cudaDeviceSynchronize());
    for (const auto& qs : kAllFormats) verify_matvec_one(qs, hx, d_xf, d_xq, d_meta, d_y);
    M0_CHECK(cudaFree(d_y));
    M0_CHECK(cudaFree(d_meta));
    M0_CHECK(cudaFree(d_xq));
    M0_CHECK(cudaFree(d_xf));
}

inline void verify_gqa() {
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    const int nh = 16, nkv = 2, hd = 256, ctx = 512, splits = 16;
    const int ns = hd / 32;
    const int64_t kv_row = static_cast<int64_t>(nkv) * (2 * hd + 2 * ns * 4);
    std::vector<float> hq(nh * hd);
    for (float& v : hq) v = dist(rng);
    std::vector<uint8_t> hkv(static_cast<size_t>(ctx) * kv_row);
    for (int c = 0; c < ctx; ++c) {
        uint8_t* row = hkv.data() + static_cast<size_t>(c) * kv_row;
        for (int i = 0; i < nkv * 2 * hd; ++i) row[i] = static_cast<uint8_t>(static_cast<int8_t>((rng() % 201) - 100));
        float* sc = reinterpret_cast<float*>(row + nkv * 2 * hd);
        for (int i = 0; i < nkv * 2 * ns; ++i) sc[i] = 0.005f + 0.005f * std::fabs(dist(rng));
    }
    std::vector<float> ref_o(nh * hd, 0.0f);
    const float qscale = 1.0f / std::sqrt(static_cast<float>(hd));
    for (int h = 0; h < nh; ++h) {
        const int kvh = h / (nh / nkv);
        std::vector<double> scs(ctx);
        double mx = -INFINITY;
        for (int c = 0; c < ctx; ++c) {
            const uint8_t* row = hkv.data() + static_cast<size_t>(c) * kv_row;
            const int8_t* kc = reinterpret_cast<const int8_t*>(row) + kvh * 2 * hd;
            const float* sc = reinterpret_cast<const float*>(row + nkv * 2 * hd) + kvh * 2 * ns;
            double dot = 0.0;
            for (int d = 0; d < hd; ++d) dot += static_cast<double>(hq[h * hd + d]) * kc[d] * sc[d / 32];
            scs[c] = dot * qscale;
            mx = std::max(mx, scs[c]);
        }
        double sum = 0.0;
        for (double& s : scs) sum += (s = std::exp(s - mx));
        for (int c = 0; c < ctx; ++c) {
            const uint8_t* row = hkv.data() + static_cast<size_t>(c) * kv_row;
            const int8_t* vc = reinterpret_cast<const int8_t*>(row) + kvh * 2 * hd + hd;
            const float* sc = reinterpret_cast<const float*>(row + nkv * 2 * hd) + kvh * 2 * ns + ns;
            const double p = scs[c] / sum;
            for (int d = 0; d < hd; ++d) ref_o[h * hd + d] += static_cast<float>(p * vc[d] * sc[d / 32]);
        }
    }
    float *dq, *dpo, *dpml, *dout;
    uint8_t* dkv;
    M0_CHECK(cudaMalloc(&dq, hq.size() * 4));
    M0_CHECK(cudaMalloc(&dkv, hkv.size()));
    M0_CHECK(cudaMalloc(&dpo, static_cast<size_t>(nh) * splits * hd * 4));
    M0_CHECK(cudaMalloc(&dpml, static_cast<size_t>(nh) * splits * 2 * 4));
    M0_CHECK(cudaMalloc(&dout, ref_o.size() * 4));
    M0_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    M0_CHECK(cudaMemcpy(dkv, hkv.data(), hkv.size(), cudaMemcpyHostToDevice));
    launch_gqa_decode({dq, dkv, dpo, dpml, dout, nh, nkv, hd, ctx, splits});
    M0_CHECK(cudaDeviceSynchronize());
    std::vector<float> gpu_o(ref_o.size());
    M0_CHECK(cudaMemcpy(gpu_o.data(), dout, ref_o.size() * 4, cudaMemcpyDeviceToHost));
    float max_attn_err = 0.0f;
    for (size_t i = 0; i < ref_o.size(); ++i) max_attn_err = std::max(max_attn_err, std::fabs(ref_o[i] - gpu_o[i]));
    printf("{\"test\":\"verify_gqa\",\"ctx\":%d,\"max_err\":%.6g}\n", ctx, max_attn_err);
    M0_CHECK(cudaFree(dout));
    M0_CHECK(cudaFree(dpml));
    M0_CHECK(cudaFree(dpo));
    M0_CHECK(cudaFree(dkv));
    M0_CHECK(cudaFree(dq));
    if (max_attn_err > 1e-4f) {
        fprintf(stderr, "FAIL: GQA max_err=%g\n", max_attn_err);
        exit(4);
    }
}

struct DnCpuHead {
    int S;
    float al;
    float bt;
    const float* qj;
    const float* kj;
    const float* vj;
    const float* zj;
    const float* nw;
    float* st;
    float* oj;
};

inline void deltanet_cpu_head(const DnCpuHead& h) {
    const float dn_qs = 1.0f / std::sqrt(static_cast<float>(h.S));
    for (int i = 0; i < h.S * h.S; ++i) h.st[i] *= h.al;
    for (int vi = 0; vi < h.S; ++vi) {
        double sk = 0.0;
        for (int ki = 0; ki < h.S; ++ki) sk += static_cast<double>(h.st[vi * h.S + ki]) * h.kj[ki];
        const float dlt = (h.vj[vi] - static_cast<float>(sk)) * h.bt;
        double ov = 0.0;
        for (int ki = 0; ki < h.S; ++ki) {
            h.st[vi * h.S + ki] += h.kj[ki] * dlt;
            ov += static_cast<double>(h.st[vi * h.S + ki]) * h.qj[ki];
        }
        h.oj[vi] = static_cast<float>(ov) * dn_qs;
    }
    double ss = 0.0;
    for (int vi = 0; vi < h.S; ++vi) ss += static_cast<double>(h.oj[vi]) * h.oj[vi];
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / h.S) + 1e-6f);
    for (int vi = 0; vi < h.S; ++vi) h.oj[vi] *= inv * h.nw[vi] * (h.zj[vi] / (1.0f + std::exp(-h.zj[vi])));
}

inline void verify_deltanet() {
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    const int kh = 16, vh = 32, S = 128, nb = 4;
    std::vector<float> hq_dn(nb * kh * S), hk_dn(nb * kh * S), hv_dn(nb * vh * S), hz_dn(nb * vh * S);
    std::vector<float> hbeta(nb * vh), halpha(nb * vh), hdtb(vh), halog(vh), hnw(S), hst(vh * S * S);
    for (auto* vec : {&hq_dn, &hk_dn, &hv_dn, &hz_dn, &hbeta, &halpha, &hdtb, &hnw, &hst}) {
        for (float& v : *vec) v = dist(rng);
    }
    for (float& v : halog) v = -0.2f - std::fabs(dist(rng));

    std::vector<float> st_cpu = hst;
    std::vector<float> o_cpu(nb * vh * S, 0.0f);
    for (int b = 0; b < nb; ++b) {
        for (int j = 0; j < vh; ++j) {
            const float bt = 1.0f / (1.0f + std::exp(-hbeta[b * vh + j]));
            const float raw_a = halpha[b * vh + j] + hdtb[j];
            const float al = std::exp((raw_a > 20.0f ? raw_a : std::log1pf(std::exp(raw_a))) * halog[j]);
            deltanet_cpu_head({S, al, bt, &hq_dn[(b * kh + (j % kh)) * S], &hk_dn[(b * kh + (j % kh)) * S],
                               &hv_dn[(b * vh + j) * S], &hz_dn[(b * vh + j) * S], hnw.data(), &st_cpu[j * S * S],
                               &o_cpu[(b * vh + j) * S]});
        }
    }

    auto up_f = [](const std::vector<float>& h) {
        float* d = nullptr;
        M0_CHECK(cudaMalloc(&d, h.size() * 4));
        M0_CHECK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        return d;
    };
    float *dqd = up_f(hq_dn), *dkd = up_f(hk_dn), *dvd = up_f(hv_dn), *dzd = up_f(hz_dn);
    float *dbet = up_f(hbeta), *dalp = up_f(halpha), *ddtb = up_f(hdtb), *dal = up_f(halog), *dnw = up_f(hnw);
    float* dst = up_f(hst);
    float* dod = nullptr;
    M0_CHECK(cudaMalloc(&dod, o_cpu.size() * 4));
    launch_deltanet({dqd, dkd, dvd, dzd, dbet, dalp, ddtb, dal, dnw, dst, dod, kh, vh, S, nb, 1e-6f});
    M0_CHECK(cudaDeviceSynchronize());
    std::vector<float> o_gpu(o_cpu.size());
    M0_CHECK(cudaMemcpy(o_gpu.data(), dod, o_cpu.size() * 4, cudaMemcpyDeviceToHost));
    float max_dn_err = 0.0f;
    for (size_t i = 0; i < o_cpu.size(); ++i) max_dn_err = std::max(max_dn_err, std::fabs(o_cpu[i] - o_gpu[i]));
    printf("{\"test\":\"verify_dn\",\"nb\":%d,\"max_err\":%.6g}\n", nb, max_dn_err);
    for (float* p : {dqd, dkd, dvd, dzd, dbet, dalp, ddtb, dal, dnw, dst, dod}) M0_CHECK(cudaFree(p));
    if (max_dn_err > 1e-4f) {
        fprintf(stderr, "FAIL: DeltaNet max_err=%g\n", max_dn_err);
        exit(4);
    }
}

inline void verify_seq_kernels() {
    verify_gqa();
    verify_deltanet();
}

}  // namespace tona::cuda_m0
