// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Each CUDA kernel of the Qwen3 embedder against its CPU primitive on random data (the GEMM and the quantizers bit for
// bit, the kernels with exp or a different summation order within a stated tolerance). Needs a CUDA GPU.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "backends/cuda/models/qwen3_embed/attn.h"
#include "backends/cuda/models/qwen3_embed/gemm.h"
#include "backends/cuda/models/qwen3_embed/ops.h"
#include "gguf/quant.h"
#include "models/qwen3_embed/embedder.h"
#include "models/qwen3_embed/q8.h"
#include "models/ref/ref_ops.h"
#include "testing/test_support.h"

namespace {

using namespace tona::qwen3_embed;
using tona::qwen3_embed::cu::Buf;

struct Rng {
    uint64_t s = 0x9E3779B97F4A7C15ull;
    uint32_t next() { return (uint32_t)((s = s * 6364136223846793005ull + 1442695040888963407ull) >> 33); }
    float uni() { return (float)next() / 1073741824.0f - 1.0f; }  // [-1, 1)
};

std::vector<float> random_floats(Rng& r, size_t n, float scale) {
    std::vector<float> v(n);
    for (float& x : v) x = r.uni() * scale;
    return v;
}

template <class T>
Buf<T> up(const std::vector<T>& v) {
    Buf<T> b(v.size());
    b.upload(v.data(), v.size());
    return b;
}

template <class T>
std::vector<T> down(const Buf<T>& b, size_t n) {
    std::vector<T> v(n);
    TONA_CK(cudaMemcpy(v.data(), b.get(), n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

double max_rel_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double worst = 0;
    for (size_t i = 0; i < a.size(); i++)
        worst = std::max(worst, std::fabs((double)a[i] - b[i]) / (1.0 + std::fabs((double)b[i])));
    return worst;
}

// A Q8_0 weight matrix [n][k] as the GGUF holds it, with a TensorInfo pointing at the blocks
struct Weights {
    std::vector<BlockQ8> blocks;
    tona::TensorInfo info;
    Weights(Rng& r, int n, int k) : blocks((size_t)n * k / kBlock) {
        for (BlockQ8& b : blocks) {
            b.d = tona::fp32_to_fp16(0.001f + 0.01f * (r.uni() + 1.0f));
            for (int8_t& q : b.qs) q = (int8_t)(r.next() % 255 - 127);
        }
        info.dims = {(uint64_t)k, (uint64_t)n};
        info.type = 8;
        info.data = reinterpret_cast<const uint8_t*>(blocks.data());
    }
};

// Scales [rows][nb] as the CPU primitives hold them to the block-major [nb][ld] of the device kernels (rows >= `rows`
// are 0)
std::vector<float> block_major(const std::vector<float>& d, int rows, int nb, int ld) {
    std::vector<float> out((size_t)nb * ld, 0.0f);
    for (int r = 0; r < rows; r++)
        for (int b = 0; b < nb; b++) out[(size_t)b * ld + r] = d[(size_t)r * nb + b];
    return out;
}

// The device result q [rows][k] and block-major scales d [nb][rows] against the CPU rows
bool same_q8(const Q8Rows& cpu, const std::vector<int8_t>& q, const std::vector<float>& d, int rows) {
    const int nb = (int)(cpu.d.size() / rows);
    const auto want = block_major(cpu.d, rows, nb, rows);
    return std::memcmp(cpu.q.data(), q.data(), cpu.q.size()) == 0 &&
           std::memcmp(want.data(), d.data(), want.size() * 4) == 0;
}

void test_gemm(Rng& r, int m, int n, int k, bool accumulate) {
    Weights w(r, n, k);
    const auto x = random_floats(r, (size_t)m * k, 2.0f);
    Q8Rows a;
    quantize_rows(x.data(), m, k, a);
    auto base = random_floats(r, (size_t)m * n, 1.0f);
    std::vector<float> want = base;
    matmul_q8(a, w.info, want.data(), accumulate);

    Q8Rows wq;
    unpack_q8_0(w.info, 0, n, wq);
    const int mpad = (m + 127) / 128 * 128;
    a.q.resize((size_t)mpad * k);
    Buf<int8_t> da = up(a.q), dw = up(wq.q);
    Buf<float> dad = up(block_major(a.d, m, k / 32, mpad)), dwd = up(block_major(wq.d, n, k / 32, n)), out = up(base);
    cu::GemmArgs ga{da.get(), dw.get(), dad.get(), dwd.get(), out.get(), m, n, k, accumulate ? 1 : 0};
    ga.ad_ld = mpad;
    cu::launch_gemm(ga, nullptr);
    TONA_CK(cudaDeviceSynchronize());
    const auto got = down(out, (size_t)m * n);
    EXPECT(std::memcmp(got.data(), want.data(), got.size() * 4) == 0);
}

// The FP16 result of a product against the CPU product rounded to FP16
void test_gemm_half(Rng& r) {
    const int m = 150, n = 128, k = 1024;
    Weights w(r, n, k);
    const auto x = random_floats(r, (size_t)m * k, 2.0f);
    Q8Rows a;
    quantize_rows(x.data(), m, k, a);
    std::vector<float> want((size_t)m * n, 0.0f);
    matmul_q8(a, w.info, want.data(), false);
    Q8Rows wq;
    unpack_q8_0(w.info, 0, n, wq);
    const int mpad = (m + 127) / 128 * 128;
    a.q.resize((size_t)mpad * k);
    Buf<int8_t> da = up(a.q), dw = up(wq.q);
    Buf<float> dad = up(block_major(a.d, m, k / 32, mpad)), dwd = up(block_major(wq.d, n, k / 32, n));
    Buf<__half> out((size_t)m * n);
    cu::GemmArgs ga{da.get(), dw.get(), dad.get(), dwd.get(), nullptr, m, n, k, 0};
    ga.ad_ld = mpad, ga.out16 = out.get();
    cu::launch_gemm(ga, nullptr);
    TONA_CK(cudaDeviceSynchronize());
    const auto got = down(out, (size_t)m * n);
    bool same = true;
    for (size_t i = 0; i < got.size(); i++)
        same = same && __half_as_ushort(got[i]) == __half_as_ushort(__float2half_rn(want[i]));
    EXPECT(same);
}

void test_embed(Rng& r) {
    const int d = 256, vocab = 40, t = 9;
    Weights w(r, vocab, d);
    Q8Rows rows;
    unpack_q8_0(w.info, 0, vocab, rows);
    std::vector<int32_t> ids = {3, 0, 39, 17, 17, 5, 22, 8, 1};
    Buf<int8_t> tq = up(rows.q);
    Buf<float> td = up(rows.d), h((size_t)t * d);
    Buf<int32_t> did = up(ids);
    cu::k_embed<<<t, 256>>>(tq.get(), td.get(), did.get(), h.get(), d);
    TONA_CK(cudaDeviceSynchronize());
    const auto got = down(h, (size_t)t * d);
    std::vector<float> want((size_t)t * d);
    for (int i = 0; i < t; i++)
        tona::dequantize_row(8, &w.blocks[(size_t)ids[(size_t)i] * d / 32], &want[(size_t)i * d], d);
    EXPECT(std::memcmp(got.data(), want.data(), got.size() * 4) == 0);
}

void test_norm_quant(Rng& r) {
    const int t = 5, d = 1024;
    const float eps = 1e-6f;
    auto x = random_floats(r, (size_t)t * d, 4.0f);
    const auto w = random_floats(r, d, 1.5f);
    std::vector<float> y = x;
    for (int i = 0; i < t; i++) tona::ref::rms_norm(&y[(size_t)i * d], d, eps, w.data());
    Q8Rows cpu;
    quantize_rows(y.data(), t, d, cpu);
    const auto dx = up(x), dw = up(w);
    Buf<int8_t> q((size_t)t * d);
    Buf<float> sc((size_t)t * d / 32);
    cu::k_norm_quant<<<(t + 7) / 8, 256>>>({dx.get(), dw.get(), q.get(), sc.get(), t, d, eps, t});
    TONA_CK(cudaDeviceSynchronize());
    EXPECT(same_q8(cpu, down(q, (size_t)t * d), down(sc, (size_t)t * d / 32), t));
}

// The gate and up products with silu(gate) * up quantized in the epilogue against the CPU primitives
void test_gemm_swiglu(Rng& r) {
    const int m = 150, ff = 192, k = 1024;
    Weights wg(r, ff, k), wu(r, ff, k);
    const auto x = random_floats(r, (size_t)m * k, 2.0f);
    Q8Rows a;
    quantize_rows(x.data(), m, k, a);
    std::vector<float> g((size_t)m * ff, 0.0f), u = g, y(g.size());
    matmul_q8(a, wg.info, g.data(), false);
    matmul_q8(a, wu.info, u.data(), false);
    for (size_t i = 0; i < y.size(); i++) y[i] = tona::ref::silu(g[i]) * u[i];
    Q8Rows cpu;
    quantize_rows(y.data(), m, ff, cpu);

    Q8Rows qg, qu;
    unpack_q8_0(wg.info, 0, ff, qg);
    unpack_q8_0(wu.info, 0, ff, qu);
    const int mpad = (m + 127) / 128 * 128;
    a.q.resize((size_t)mpad * k);
    Buf<int8_t> da = up(a.q), dg = up(qg.q), du = up(qu.q), oq((size_t)m * ff);
    Buf<float> dad = up(block_major(a.d, m, k / 32, mpad)), dgd = up(block_major(qg.d, ff, k / 32, ff));
    Buf<float> dud = up(block_major(qu.d, ff, k / 32, ff)), od((size_t)ff / 32 * mpad);
    cu::GemmArgs ga{da.get(), dg.get(), dad.get(), dgd.get(), nullptr, m, ff, k, 0};
    ga.ad_ld = mpad, ga.swiglu = 1, ga.wq2 = du.get(), ga.wd2 = dud.get(), ga.oq = oq.get(), ga.od = od.get();
    cu::launch_gemm(ga, nullptr);
    TONA_CK(cudaDeviceSynchronize());
    const auto gq = down(oq, (size_t)m * ff);
    const auto gd = down(od, (size_t)ff / 32 * mpad), want_d = block_major(cpu.d, m, ff / 32, mpad);
    size_t diff = 0;
    for (size_t i = 0; i < gq.size(); i++) diff += std::abs((int)gq[i] - (int)cpu.q[i]) > 1;
    for (size_t i = 0; i < gd.size(); i++) diff += std::fabs(gd[i] - want_d[i]) > 1e-3 * std::fabs(want_d[i]);
    EXPECT(diff == 0);  // expf of the device and of libm may differ by one ulp: at most one step in a value
}

void test_qk_norm_rope(Rng& r) {
    const int t = 11, nh = 4, hd = 128;
    const float eps = 1e-6f;
    auto x = random_floats(r, (size_t)t * nh * hd, 2.0f);
    const auto w = random_floats(r, hd, 1.2f);
    std::vector<int32_t> pos(t);
    for (int i = 0; i < t; i++) pos[(size_t)i] = i < 6 ? i : i - 6;  // two sequences
    const RopeTable rt = make_rope_table(hd, 1e6f, 64);
    std::vector<float> want = x;
    for (int i = 0; i < t * nh; i++) {
        float* v = &want[(size_t)i * hd];
        tona::ref::rms_norm(v, hd, eps, w.data());
        for (int j = 0; j < hd / 2; j++) {
            const float c = rt.cos[(size_t)pos[(size_t)(i / nh)] * 64 + j],
                        s = rt.sin[(size_t)pos[(size_t)(i / nh)] * 64 + j];
            const float x0 = v[j], x1 = v[j + 64];
            v[j] = x0 * c - x1 * s;
            v[j + 64] = x0 * s + x1 * c;
        }
    }
    Buf<float> dx = up(x), dw = up(w), dc = up(rt.cos), ds = up(rt.sin);
    Buf<int32_t> dp = up(pos);
    Buf<__half> dout(x.size());
    cu::k_qk_norm_rope<<<(t * nh + 7) / 8, 256>>>(
        {dx.get(), dout.get(), dw.get(), dc.get(), ds.get(), dp.get(), t, nh, hd, eps});
    TONA_CK(cudaDeviceSynchronize());
    const auto got = down(dout, x.size());
    bool same = true;
    for (size_t i = 0; i < got.size(); i++)
        same = same && __half_as_ushort(got[i]) == __half_as_ushort(__float2half_rn(want[i]));
    EXPECT(same);
}

// RMS norm and NeoX RoPE of the query rows as the engine's CPU path does them, in place
void norm_rope_rows(std::vector<float>& q, const std::vector<int>& pos, int nh, const std::vector<float>& w, float eps,
                    const RopeTable& rt) {
    for (size_t i = 0; i < pos.size() * (size_t)nh; i++) {
        float* v = &q[i * 128];
        tona::ref::rms_norm(v, 128, eps, w.data());
        for (int j = 0; j < 64; j++) {
            const float c = rt.cos[(size_t)pos[i / nh] * 64 + j], s = rt.sin[(size_t)pos[i / nh] * 64 + j];
            const float x0 = v[j], x1 = v[j + 64];
            v[j] = x0 * c - x1 * s;
            v[j + 64] = x0 * s + x1 * c;
        }
    }
}

std::vector<float> double_attention(const std::vector<float>& q, const std::vector<float>& k,
                                    const std::vector<float>& v, const std::vector<int>& seq0, int nh, int nkv) {
    const int hd = 128, t = (int)seq0.size();
    const float scale = 1.0f / std::sqrt((float)hd);
    std::vector<float> want((size_t)t * nh * hd);
    for (int i = 0; i < t; i++) {
        for (int h = 0; h < nh; h++) {
            const int kvh = h / (nh / nkv);
            std::vector<double> s;
            double mx = -1e30;
            for (int j = seq0[(size_t)i]; j <= i; j++) {
                double dot = 0;
                for (int c = 0; c < hd; c++)
                    dot += (double)q[((size_t)i * nh + h) * hd + c] * k[((size_t)j * nkv + kvh) * hd + c];
                s.push_back(dot * scale), mx = std::max(mx, s.back());
            }
            double sum = 0;
            for (double& e : s) sum += (e = std::exp(e - mx));
            for (int c = 0; c < hd; c++) {
                double o = 0;
                for (size_t j = 0; j < s.size(); j++)
                    o += s[j] / sum * v[((size_t)(seq0[(size_t)i] + (int)j) * nkv + kvh) * hd + c];
                want[((size_t)i * nh + h) * hd + c] = (float)o;
            }
        }
    }
    return want;
}

std::vector<__half> to_half(std::vector<float>& x) {
    std::vector<__half> h(x.size());
    for (size_t i = 0; i < x.size(); i++) h[i] = __float2half_rn(x[i]), x[i] = __half2float(h[i]);
    return h;
}

void test_attention(Rng& r) {
    const int nh = 4, nkv = 2, hd = 128, lens[2] = {45, 130}, t = 175;
    const float eps = 1e-6f;
    auto q = random_floats(r, (size_t)t * nh * hd, 1.5f), k = random_floats(r, (size_t)t * nkv * hd, 1.5f),
         v = random_floats(r, (size_t)t * nkv * hd, 1.0f);
    const auto qw = random_floats(r, hd, 1.2f);
    std::vector<int> seq0(t), pos(t);
    for (int i = 0; i < t; i++) seq0[(size_t)i] = i < lens[0] ? 0 : lens[0], pos[(size_t)i] = i - seq0[(size_t)i];
    const RopeTable rt = make_rope_table(hd, 1e6f, 256);
    const auto dq = up(q), dqw = up(qw), dcos = up(rt.cos), dsin = up(rt.sin);
    norm_rope_rows(q, pos, nh, qw, eps, rt);
    const auto hk = to_half(k), hv = to_half(v);  // K and V arrive as FP16: the reference reads the rounded values
    const auto want = double_attention(q, k, v, seq0, nh, nkv);
    const auto dk = up(hk), dv = up(hv);
    const auto tiles = cu::build_attn_tiles({lens[0], lens[1]}, nh / nkv);
    Buf<cu::AttnTile> dt = up(tiles);
    Buf<float> out(want.size());
    cu::AttnArgs args{dq.get(), dk.get(),  dv.get(), dqw.get(), dcos.get(), dsin.get(), eps,
                      dt.get(), out.get(), nullptr,  nullptr,   nh,         nkv,        1.0f / std::sqrt((float)hd),
                      t};
    cu::launch_attention(args, (int)tiles.size(), nullptr);
    TONA_CK(cudaDeviceSynchronize());
    const auto got = down(out, want.size());
    EXPECT(max_rel_diff(got, want) < 3e-3);  // FP16 products, FP32 accumulation
    // The quantizing epilogue: the Q8_0 rows of the very same values
    Q8Rows cpu;
    quantize_rows(got.data(), t, nh * hd, cpu);
    Buf<int8_t> oq(want.size());
    Buf<float> od(want.size() / 32);
    args.oq = oq.get(), args.od = od.get();
    cu::launch_attention(args, (int)tiles.size(), nullptr);
    TONA_CK(cudaDeviceSynchronize());
    EXPECT(same_q8(cpu, down(oq, want.size()), down(od, want.size() / 32), t));
}

void test_final(Rng& r) {
    const int d = 1024, t = 12;
    const float eps = 1e-6f;
    const auto h = random_floats(r, (size_t)t * d, 5.0f), w = random_floats(r, d, 1.3f);
    const std::vector<int32_t> last = {4, 11};
    std::vector<float> want;
    for (int s : last) {
        std::vector<float> y(h.begin() + (size_t)s * d, h.begin() + (size_t)(s + 1) * d);
        tona::ref::rms_norm(y.data(), d, eps, w.data());
        double ss = 0;
        for (float e : y) ss += (double)e * e;
        const float inv = (float)(1.0 / std::sqrt(ss));
        for (float& e : y) e *= inv;
        want.insert(want.end(), y.begin(), y.end());
    }
    const auto dh = up(h), dw = up(w);
    Buf<int32_t> dl = up(last);
    Buf<float> out(want.size());
    cu::k_final<<<2, 256>>>(dh.get(), dl.get(), dw.get(), out.get(), d, eps);
    TONA_CK(cudaDeviceSynchronize());
    const auto got = down(out, want.size());
    EXPECT(std::memcmp(got.data(), want.data(), got.size() * 4) == 0);
}

}  // namespace

int main() {
    return tona::test::run("qwen3_embed_cuda", [] {
        Rng r;
        test_embed(r);
        test_norm_quant(r);
        test_gemm_swiglu(r);
        test_qk_norm_rope(r);
        test_attention(r);
        test_final(r);
        test_gemm(r, 64, 128, 128, false);
        test_gemm(r, 100, 256, 1024, false);
        test_gemm(r, 333, 128, 3072, true);
        test_gemm(r, 17, 128, 2048, true);
        test_gemm_half(r);
    });
}
