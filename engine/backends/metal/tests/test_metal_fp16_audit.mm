// FP16 KV cache (TONA_METAL_KV_FP16): verifies that f32_to_f16_v4 rounds f32 to IEEE half (clamping finite overflow to
// +-65504 while preserving NaN and +-inf) and that every FP16 attention kernel produces bitwise identical results to
// its f32 twin over the same values widened back to f32. Pass --bench to time f32 vs FP16 decode attention on the GPU.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "backends/metal/device.h"
#include "backends/metal/kernels/params.h"

static int g_fail = 0;
#define EXPECT(c)                                                                       \
    do {                                                                                \
        if (!(c)) {                                                                     \
            fprintf(stderr, "%s:%d: expectation failed: %s\n", __FILE__, __LINE__, #c); \
            g_fail++;                                                                   \
        }                                                                               \
    } while (0)

using tona::metal::ATTN_GPARTS;
using tona::metal::AttnGParams;
using tona::metal::AttnPParams;
using tona::metal::Buf;
using tona::metal::Device;
using tona::metal::Dispatch;

namespace {

uint16_t fp16_ref(float f) {
    float v = f;
    if (std::isfinite(v)) v = std::clamp(v, -65504.0f, 65504.0f);
    const _Float16 h = (_Float16)v;
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

float widen_fp16(uint16_t bits) {
    _Float16 h = 0;
    std::memcpy(&h, &bits, 2);
    return (float)h;
}

Buf upload_f32(Device& dev, const std::vector<float>& v) {
    const Buf b = dev.floats(v.size());
    std::memcpy(b.f32(), v.data(), v.size() * 4);
    return b;
}

template <class F>
double encode_gpu_us(Device& dev, F&& f) {
    double us = 0.0;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        Dispatch d{enc, dev};
        f(d);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        us = (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
    }
    return us;
}

struct KvPair {
    Buf k16, v16, k32, v32;
};

KvPair make_kv(Device& dev, uint64_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<uint16_t> kh(n), vh(n);
    std::vector<float> kf(n), vf(n);
    for (uint64_t i = 0; i < n; i++) {
        kh[i] = fp16_ref(nd(rng)), vh[i] = fp16_ref(nd(rng));
        kf[i] = widen_fp16(kh[i]), vf[i] = widen_fp16(vh[i]);
    }
    const Buf k16 = dev.floats((n + 1) / 2), v16 = dev.floats((n + 1) / 2);
    std::memcpy(k16.f32(), kh.data(), n * 2);
    std::memcpy(v16.f32(), vh.data(), n * 2);
    return {k16, v16, upload_f32(dev, kf), upload_f32(dev, vf)};
}

std::vector<float> rand_vec(uint64_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> v(n);
    for (float& x : v) x = nd(rng);
    return v;
}

bool same_bits(const Buf& a, const Buf& b, uint64_t n) { return std::memcmp(a.f32(), b.f32(), n * 4) == 0; }

void test_store_fp16(Device& dev) {
    std::vector<float> v = {0.f,    -0.f,  1.f,    -1.f,   3.14159265f, -2.71828183f, 65504.f, -65504.f, 100000.f,
                            -1e20f, 1e-6f, -1e-6f, 1e-10f, INFINITY,    -INFINITY,    NAN,     0.5f,     0.0009765625f};
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.f, 4.f);
    while (v.size() < 4096) v.push_back(nd(rng));
    const Buf src = upload_f32(dev, v), dst = dev.floats(v.size() / 2);
    const uint32_t n4 = (uint32_t)v.size() / 4;
    encode_gpu_us(dev, [&](Dispatch& d) {
        d.run("f32_to_f16_v4", {src, dst}, n4, MTLSizeMake((n4 + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
    });
    const auto* got = (const uint16_t*)dst.f32();
    int wrong = 0, nan_lost = 0;
    for (size_t i = 0; i < v.size(); i++) {
        if (std::isnan(v[i])) {
            nan_lost += !std::isnan(widen_fp16(got[i]));
            continue;
        }
        wrong += got[i] != fp16_ref(v[i]);
    }
    EXPECT(wrong == 0);
    EXPECT(nan_lost == 0);
}

struct DecodeCase {
    const char* f32_kn;
    const char* f16_kn;
    uint32_t nh, nkv, hd, n0, nb;
    bool gated, multi;
};

void check_decode_case(Device& dev, const DecodeCase& c) {
    const uint32_t qstride = c.nh * (c.gated ? 2u : 1u) * c.hd;
    const uint32_t cells = c.n0 + c.nb;
    const KvPair kv = make_kv(dev, (uint64_t)cells * c.nkv * c.hd, c.n0 * 17 + c.nb);
    const Buf q = upload_f32(dev, rand_vec((uint64_t)c.nb * qstride, c.n0 * 31 + 3));
    const uint64_t part_n = (uint64_t)c.nb * c.nh * ATTN_GPARTS * (c.hd + 2);
    const Buf p32 = dev.floats(part_n), p16 = dev.floats(part_n);
    const Buf o32 = dev.floats((uint64_t)c.nb * c.nh * c.hd), o16 = dev.floats((uint64_t)c.nb * c.nh * c.hd);
    const AttnGParams p{c.nh, c.nkv, c.hd, c.n0, ATTN_GPARTS, c.nb, qstride, 1.0f / std::sqrt((float)c.hd)};
    const MTLSize grid = MTLSizeMake(tona::metal::attn_gparts_of(p), c.nkv, c.multi ? 1u : c.nb);
    const MTLSize tg = MTLSizeMake(32ull * (c.nh / c.nkv), 1, 1);
    const char* join = c.gated ? "attend_gjoin" : "attend_gjoin_plain";
    encode_gpu_us(dev, [&](Dispatch& d) {
        d.run(c.f32_kn, {q, kv.k32, kv.v32, p32}, p, grid, tg);
        d.run(join, {q, p32, o32}, p, MTLSizeMake(c.nh, c.nb, 1), MTLSizeMake(256, 1, 1));
        d.run(c.f16_kn, {q, kv.k16, kv.v16, p16}, p, grid, tg);
        d.run(join, {q, p16, o16}, p, MTLSizeMake(c.nh, c.nb, 1), MTLSizeMake(256, 1, 1));
    });
    EXPECT(same_bits(o32, o16, (uint64_t)c.nb * c.nh * c.hd));
}

void test_decode_bitwise(Device& dev) {
    // Normal positions plus part-boundary crossing n0 = 31, B = 4 (verifies c1_all = max(c0, min(n0, c1_max)))
    const DecodeCase cases[] = {
        {"attend_gpart", "attend_gpart_f16", 16, 2, 256, 73, 3, true, false},
        {"attend_gpart_m2", "attend_gpart_f16_m2", 16, 2, 256, 73, 2, true, true},
        {"attend_gpart_plain", "attend_gpart_plain_f16", 32, 2, 128, 73, 4, false, false},
        {"attend_gpart_plain_m2", "attend_gpart_plain_f16_m2", 32, 2, 128, 73, 2, false, true},
        {"attend_gpart_plain_m3", "attend_gpart_plain_f16_m3", 32, 2, 128, 31, 3, false, true},
        {"attend_gpart_plain_m4", "attend_gpart_plain_f16_m4", 32, 2, 128, 31, 4, false, true},
    };
    for (const DecodeCase& c : cases) check_decode_case(dev, c);

    // Cross-check m4 vs single-token gpart across part boundary n0 = 31 (c0 = 32 > n0)
    const uint32_t nh = 32, nkv = 2, hd = 128, n0 = 31, nb = 4, qstride = nh * hd;
    const KvPair kv = make_kv(dev, (uint64_t)(n0 + nb) * nkv * hd, 999);
    const Buf q = upload_f32(dev, rand_vec((uint64_t)nb * qstride, 1001));
    const uint64_t part_n = (uint64_t)nb * nh * ATTN_GPARTS * (hd + 2);
    const Buf p1 = dev.floats(part_n), pm = dev.floats(part_n);
    const Buf o1 = dev.floats((uint64_t)nb * qstride), om = dev.floats((uint64_t)nb * qstride);
    const AttnGParams p{nh, nkv, hd, n0, ATTN_GPARTS, nb, qstride, 1.0f / std::sqrt((float)hd)};
    const uint32_t gp = tona::metal::attn_gparts_of(p);
    encode_gpu_us(dev, [&](Dispatch& d) {
        d.run("attend_gpart_plain_f16", {q, kv.k16, kv.v16, p1}, p, MTLSizeMake(gp, nkv, nb), MTLSizeMake(512, 1, 1));
        d.run("attend_gjoin_plain", {q, p1, o1}, p, MTLSizeMake(nh, nb, 1), MTLSizeMake(256, 1, 1));
        d.run("attend_gpart_plain_f16_m4", {q, kv.k16, kv.v16, pm}, p, MTLSizeMake(gp, nkv, 1), MTLSizeMake(512, 1, 1));
        d.run("attend_gjoin_plain", {q, pm, om}, p, MTLSizeMake(nh, nb, 1), MTLSizeMake(256, 1, 1));
    });
    EXPECT(same_bits(o1, om, (uint64_t)nb * qstride));
}

void test_prefill_bitwise(Device& dev) {
    // Bolt: attend_prefill_128 vs _f16
    {
        const uint32_t nh = 32, nkv = 2, hd = 128, pos0 = 40, nb = 37, qrow = nh * hd;
        const KvPair kv = make_kv(dev, (uint64_t)(pos0 + nb) * nkv * hd, 71);
        const Buf q = upload_f32(dev, rand_vec((uint64_t)nb * qrow, 72));
        const Buf o32 = dev.floats((uint64_t)nb * qrow), o16 = dev.floats((uint64_t)nb * qrow);
        const AttnPParams p{nh, nkv, hd, qrow, qrow, pos0, 0, nb, 1.0f / std::sqrt((float)hd)};
        const MTLSize grid = MTLSizeMake((nb + 7) / 8, nkv, (nh / nkv + 7) / 8);
        encode_gpu_us(dev, [&](Dispatch& d) {
            d.run("attend_prefill_128", {q, kv.k32, kv.v32, o32}, p, grid, MTLSizeMake(256, 1, 1));
            d.run("attend_prefill_128_f16", {q, kv.k16, kv.v16, o16}, p, grid, MTLSizeMake(256, 1, 1));
        });
        EXPECT(same_bits(o32, o16, (uint64_t)nb * qrow));
    }
    // Ornith: attend_prefill_256_g vs _f16
    {
        const uint32_t nh = 16, nkv = 2, hd = 256, pos0 = 33, nb = 29, nq = nh * hd;
        const KvPair kv = make_kv(dev, (uint64_t)(pos0 + nb) * nkv * hd, 81);
        const Buf q = upload_f32(dev, rand_vec((uint64_t)nb * 2 * nq, 82));
        const Buf o32 = dev.floats((uint64_t)nb * nq), o16 = dev.floats((uint64_t)nb * nq);
        const AttnPParams p{nh, nkv, hd, 2 * nq, nq, pos0, 0, nb, 1.0f / std::sqrt((float)hd)};
        const MTLSize grid = MTLSizeMake((nb + 7) / 8, nkv, (nh / nkv + 7) / 8);
        encode_gpu_us(dev, [&](Dispatch& d) {
            d.run("attend_prefill_256_g", {q, kv.k32, kv.v32, o32}, p, grid, MTLSizeMake(512, 1, 1));
            d.run("attend_prefill_256_g_f16", {q, kv.k16, kv.v16, o16}, p, grid, MTLSizeMake(512, 1, 1));
        });
        EXPECT(same_bits(o32, o16, (uint64_t)nb * nq));
    }
}

void bench_one(Device& dev, const char* label, const DecodeCase& c, int layers) {
    const uint32_t qstride = c.nh * (c.gated ? 2u : 1u) * c.hd;
    const uint64_t kv_n = (uint64_t)(c.n0 + c.nb) * c.nkv * c.hd;
    const Buf k32 = dev.floats(kv_n), v32 = dev.floats(kv_n);
    const Buf k16 = dev.floats((kv_n + 1) / 2), v16 = dev.floats((kv_n + 1) / 2);
    const Buf q = dev.floats((uint64_t)c.nb * qstride);
    const Buf part = dev.floats((uint64_t)c.nb * c.nh * ATTN_GPARTS * (c.hd + 2));
    const Buf out = dev.floats((uint64_t)c.nb * c.nh * c.hd);
    const AttnGParams p{c.nh, c.nkv, c.hd, c.n0, ATTN_GPARTS, c.nb, qstride, 1.0f / std::sqrt((float)c.hd)};
    const MTLSize grid = MTLSizeMake(tona::metal::attn_gparts_of(p), c.nkv, c.multi ? 1u : c.nb);
    const MTLSize tg = MTLSizeMake(32ull * (c.nh / c.nkv), 1, 1);
    const char* join = c.gated ? "attend_gjoin" : "attend_gjoin_plain";
    auto measure = [&](const char* kn, const Buf& k, const Buf& v) {
        std::vector<double> ts;
        for (int r = 0; r < 25; r++) {
            const double us = encode_gpu_us(dev, [&](Dispatch& d) {
                for (int l = 0; l < layers; l++) {
                    d.run(kn, {q, k, v, part}, p, grid, tg);
                    d.run(join, {q, part, out}, p, MTLSizeMake(c.nh, c.nb, 1), MTLSizeMake(256, 1, 1));
                }
            });
            if (r >= 5) ts.push_back(us);
        }
        std::sort(ts.begin(), ts.end());
        return ts[ts.size() / 2];
    };
    const double t32 = measure(c.f32_kn, k32, v32);
    const double t16 = measure(c.f16_kn, k16, v16);
    printf("%-22s  f32=%7.1f us  fp16=%7.1f us  delta=%+6.1f%%  (%.2fx)\n", label, t32, t16, (t16 - t32) / t32 * 100.0,
           t32 / t16);
}

void run_bench(Device& dev) {
    printf("=== Metal decode attention GPU microbench (all attn layers per pass) ===\n");
    bench_one(dev, "Ornith 16K B=1 (10L)", {"attend_gpart", "attend_gpart_f16", 16, 2, 256, 16384, 1, true, false}, 10);
    bench_one(dev, "Ornith 16K B=2 (10L)", {"attend_gpart_m2", "attend_gpart_f16_m2", 16, 2, 256, 16384, 2, true, true},
              10);
    bench_one(dev, "Ornith 64K B=1 (10L)", {"attend_gpart", "attend_gpart_f16", 16, 2, 256, 65536, 1, true, false}, 10);
    bench_one(dev, "Ornith 64K B=2 (10L)", {"attend_gpart_m2", "attend_gpart_f16_m2", 16, 2, 256, 65536, 2, true, true},
              10);
    bench_one(dev, "Bolt   16K B=1 (6L)",
              {"attend_gpart_plain", "attend_gpart_plain_f16", 32, 2, 128, 16384, 1, false, false}, 6);
    bench_one(dev, "Bolt   16K B=4 (6L)",
              {"attend_gpart_plain_m4", "attend_gpart_plain_f16_m4", 32, 2, 128, 16384, 4, false, true}, 6);
    bench_one(dev, "Bolt   64K B=1 (6L)",
              {"attend_gpart_plain", "attend_gpart_plain_f16", 32, 2, 128, 65536, 1, false, false}, 6);
    bench_one(dev, "Bolt   64K B=4 (6L)",
              {"attend_gpart_plain_m4", "attend_gpart_plain_f16_m4", 32, 2, 128, 65536, 4, false, true}, 6);
}

}  // namespace

int main(int argc, char** argv) {
    Device dev;
    test_store_fp16(dev);
    test_decode_bitwise(dev);
    test_prefill_bitwise(dev);
    if (g_fail != 0) {
        fprintf(stderr, "metal_fp16_audit: %d failure(s)\n", g_fail);
        return 1;
    }
    if (argc > 1 && std::string(argv[1]) == "--bench") run_bench(dev);
    printf("metal_fp16_audit: ok\n");
    return 0;
}
