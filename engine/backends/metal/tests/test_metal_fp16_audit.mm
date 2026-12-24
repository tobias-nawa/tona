// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// FP16 KV cache (TONA_METAL_KV_FP16) and lazy BK=4 decode attention (TONA_METAL_ATTN_LAZY): verifies f32_to_f16_v4
// rounding (clamping finite overflow to +-65504, preserving NaN and +-inf), bitwise equality between FP16 kernels and
// their f32 twins over widened values, bitwise width-identity between B=1 and B=2..4 across part/BK=4 boundaries, and
// numerical agreement (< 1e-6) against _legacy. Pass --bench to time legacy vs lazy BK=4 on f32 and FP16.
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
#include "testing/test_guard.h"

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

float max_abs_diff(const Buf& a, const Buf& b, uint64_t n) {
    float mx = 0.0f;
    for (uint64_t i = 0; i < n; i++) mx = std::max(mx, std::fabs(a.f32()[i] - b.f32()[i]));
    return mx;
}

void test_store_fp16(Device& dev) {
    std::vector<float> v = {0.f,    -0.f,  1.f,    -1.f,   3.14159265f, -2.71828183f, 65504.f, -65504.f, 100000.f,
                            -1e20f, 1e-6f, -1e-6f, 1e-10f, INFINITY,    -INFINITY,    NAN,     0.5f,     0.0009765625f};
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.f, 4.f);
    while (v.size() < 4096) v.push_back(nd(rng));
    const Buf src = upload_f32(dev, v), dst = dev.floats(v.size() / 2);
    const uint32_t n4 = (uint32_t)v.size() / 4;
    encode_gpu_us(dev, [&](Dispatch& d) {
        d.run("f32_to_f16_v4", {src, dst}, tona::metal::u32(n4), MTLSizeMake((n4 + 255) / 256, 1, 1),
              MTLSizeMake(256, 1, 1));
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

struct WidthCase {
    const char* single_kn;
    const char* multi_kn;
    const char* legacy_kn;
    uint32_t nh, nkv, hd, n0, nb;
    bool gated, fp16;
};

void check_width_and_accuracy(Device& dev, const WidthCase& c) {
    const uint32_t qstride = c.nh * (c.gated ? 2u : 1u) * c.hd;
    const KvPair kv = make_kv(dev, (uint64_t)(c.n0 + c.nb) * c.nkv * c.hd, c.n0 * 53 + c.nb * 7);
    const Buf q = upload_f32(dev, rand_vec((uint64_t)c.nb * qstride, c.n0 * 71 + 11));
    const Buf& k = c.fp16 ? kv.k16 : kv.k32;
    const Buf& v = c.fp16 ? kv.v16 : kv.v32;
    const uint64_t part_n = (uint64_t)c.nb * c.nh * ATTN_GPARTS * (c.hd + 2);
    const uint64_t out_n = (uint64_t)c.nb * c.nh * c.hd;
    const Buf p1 = dev.floats(part_n), pm = dev.floats(part_n), pl = dev.floats(part_n);
    const Buf o1 = dev.floats(out_n), om = dev.floats(out_n), ol = dev.floats(out_n);
    const AttnGParams p{c.nh, c.nkv, c.hd, c.n0, ATTN_GPARTS, c.nb, qstride, 1.0f / std::sqrt((float)c.hd)};
    const uint32_t gp = tona::metal::attn_gparts_of(p);
    const MTLSize tg = MTLSizeMake(32ull * (c.nh / c.nkv), 1, 1);
    const char* join = c.gated ? "attend_gjoin" : "attend_gjoin_plain";
    encode_gpu_us(dev, [&](Dispatch& d) {
        d.run(c.single_kn, {q, k, v, p1}, p, MTLSizeMake(gp, c.nkv, c.nb), tg);
        d.run(join, {q, p1, o1}, p, MTLSizeMake(c.nh, c.nb, 1), MTLSizeMake(256, 1, 1));
        d.run(c.multi_kn, {q, k, v, pm}, p, MTLSizeMake(gp, c.nkv, 1), tg);
        d.run(join, {q, pm, om}, p, MTLSizeMake(c.nh, c.nb, 1), MTLSizeMake(256, 1, 1));
        d.run(c.legacy_kn, {q, k, v, pl}, p, MTLSizeMake(gp, c.nkv, 1), tg);
        d.run(join, {q, pl, ol}, p, MTLSizeMake(c.nh, c.nb, 1), MTLSizeMake(256, 1, 1));
    });
    EXPECT(same_bits(o1, om, out_n));
    EXPECT(max_abs_diff(om, ol, out_n) < 1e-6f);
}

void test_decode_bitwise(Device& dev) {
    // FP16 vs widened f32 bit-identity on both lazy BK=4 and legacy kernels
    const DecodeCase cases[] = {
        {"attend_gpart", "attend_gpart_f16", 16, 2, 256, 73, 3, true, false},
        {"attend_gpart_m2", "attend_gpart_f16_m2", 16, 2, 256, 73, 2, true, true},
        {"attend_gpart_legacy", "attend_gpart_f16_legacy", 16, 2, 256, 73, 2, true, false},
        {"attend_gpart_plain", "attend_gpart_plain_f16", 32, 2, 128, 73, 4, false, false},
        {"attend_gpart_plain_m2", "attend_gpart_plain_f16_m2", 32, 2, 128, 73, 2, false, true},
        {"attend_gpart_plain_m3", "attend_gpart_plain_f16_m3", 32, 2, 128, 31, 3, false, true},
        {"attend_gpart_plain_m4", "attend_gpart_plain_f16_m4", 32, 2, 128, 31, 4, false, true},
        {"attend_gpart_plain_legacy_m4", "attend_gpart_plain_f16_legacy_m4", 32, 2, 128, 31, 4, false, true},
    };
    for (const DecodeCase& c : cases) check_decode_case(dev, c);

    // Width bit-identity (B=1 vs B=2..4) across BK=4 and part boundaries (n0 = 27, 31, 33, 73) plus accuracy vs legacy
    for (uint32_t n0 : {27u, 31u, 33u, 73u}) {
        check_width_and_accuracy(
            dev, {"attend_gpart", "attend_gpart_m2", "attend_gpart_legacy_m2", 16, 2, 256, n0, 2, true, false});
        check_width_and_accuracy(dev, {"attend_gpart_f16", "attend_gpart_f16_m2", "attend_gpart_f16_legacy_m2", 16, 2,
                                       256, n0, 2, true, true});
        check_width_and_accuracy(dev, {"attend_gpart_plain", "attend_gpart_plain_m3", "attend_gpart_plain_legacy_m3",
                                       32, 2, 128, n0, 3, false, false});
        check_width_and_accuracy(dev, {"attend_gpart_plain", "attend_gpart_plain_m4", "attend_gpart_plain_legacy_m4",
                                       32, 2, 128, n0, 4, false, false});
        check_width_and_accuracy(dev, {"attend_gpart_plain_f16", "attend_gpart_plain_f16_m4",
                                       "attend_gpart_plain_f16_legacy_m4", 32, 2, 128, n0, 4, false, true});
    }
}

void test_prefill_bitwise(Device& dev) {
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

struct BenchCase {
    const char* label;
    const char* leg32;
    const char* laz32;
    const char* leg16;
    const char* laz16;
    uint32_t nh, nkv, hd, n0, nb;
    bool gated, multi;
    int layers;
};

void bench_one(Device& dev, const BenchCase& c) {
    const uint32_t qstride = c.nh * (c.gated ? 2u : 1u) * c.hd;
    const uint64_t kv_n = (uint64_t)(c.n0 + c.nb) * c.nkv * c.hd;
    const KvPair kv = make_kv(dev, kv_n, 42);
    const Buf q = upload_f32(dev, rand_vec((uint64_t)c.nb * qstride, 43));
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
                for (int l = 0; l < c.layers; l++) {
                    d.run(kn, {q, k, v, part}, p, grid, tg);
                    d.run(join, {q, part, out}, p, MTLSizeMake(c.nh, c.nb, 1), MTLSizeMake(256, 1, 1));
                }
            });
            if (r >= 5) ts.push_back(us);
        }
        std::sort(ts.begin(), ts.end());
        return ts[ts.size() / 2];
    };
    const double l32 = measure(c.leg32, kv.k32, kv.v32), z32 = measure(c.laz32, kv.k32, kv.v32);
    const double l16 = measure(c.leg16, kv.k16, kv.v16), z16 = measure(c.laz16, kv.k16, kv.v16);
    printf("%-20s | f32: %7.1f -> %7.1f us (%+5.1f%%, %.2fx) | fp16: %7.1f -> %7.1f us (%+5.1f%%, %.2fx)\n", c.label,
           l32, z32, (z32 - l32) / l32 * 100.0, l32 / z32, l16, z16, (z16 - l16) / l16 * 100.0, l16 / z16);
}

void run_bench(Device& dev) {
    printf("=== Metal decode attention GPU microbench: legacy vs lazy BK=4 (all attn layers) ===\n");
    const BenchCase rows[] = {
        {"Ornith 16K B=1 (10L)", "attend_gpart_legacy", "attend_gpart", "attend_gpart_f16_legacy", "attend_gpart_f16",
         16, 2, 256, 16384, 1, true, false, 10},
        {"Ornith 16K B=2 (10L)", "attend_gpart_legacy_m2", "attend_gpart_m2", "attend_gpart_f16_legacy_m2",
         "attend_gpart_f16_m2", 16, 2, 256, 16384, 2, true, true, 10},
        {"Ornith 64K B=1 (10L)", "attend_gpart_legacy", "attend_gpart", "attend_gpart_f16_legacy", "attend_gpart_f16",
         16, 2, 256, 65536, 1, true, false, 10},
        {"Ornith 64K B=2 (10L)", "attend_gpart_legacy_m2", "attend_gpart_m2", "attend_gpart_f16_legacy_m2",
         "attend_gpart_f16_m2", 16, 2, 256, 65536, 2, true, true, 10},
        {"Bolt   16K B=1 (6L)", "attend_gpart_plain_legacy", "attend_gpart_plain", "attend_gpart_plain_f16_legacy",
         "attend_gpart_plain_f16", 32, 2, 128, 16384, 1, false, false, 6},
        {"Bolt   16K B=4 (6L)", "attend_gpart_plain_legacy_m4", "attend_gpart_plain_m4",
         "attend_gpart_plain_f16_legacy_m4", "attend_gpart_plain_f16_m4", 32, 2, 128, 16384, 4, false, true, 6},
        {"Bolt   64K B=1 (6L)", "attend_gpart_plain_legacy", "attend_gpart_plain", "attend_gpart_plain_f16_legacy",
         "attend_gpart_plain_f16", 32, 2, 128, 65536, 1, false, false, 6},
        {"Bolt   64K B=4 (6L)", "attend_gpart_plain_legacy_m4", "attend_gpart_plain_m4",
         "attend_gpart_plain_f16_legacy_m4", "attend_gpart_plain_f16_m4", 32, 2, 128, 65536, 4, false, true, 6},
    };
    for (const BenchCase& r : rows) bench_one(dev, r);
}

}  // namespace

static int test_main(int argc, char** argv) {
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

int main(int argc, char** argv) {
    return tona::test::guard("metal_fp16_audit", [&] { return test_main(argc, argv); });
}
