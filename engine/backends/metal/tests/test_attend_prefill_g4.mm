// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The prefill attention of Ministral 3 (GQA 4, head dimension 128, FP16 cache) alone, on random data:
// --bench times every kernel variant at the shapes of one layer of a 2,048-token chunk at depth 45K (the depth where
// attention is 64% of the chunk, research/measurements/2026-12-24-mac-ministral-prefill-depth.md) and prints TFLOPS.
// Without --bench: each variant against attend_prefill_128_g4_f16 on a short case (bits where the sums keep their
// order, else a tolerance), and every variant in two slices against one dispatch, bit for bit.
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

using tona::metal::AttnPParams;
using tona::metal::Buf;
using tona::metal::Device;
using tona::metal::Dispatch;

namespace {

// Ministral 3 14B (GGUF): 32 Q heads, 8 KV heads, head dimension 128
constexpr uint32_t NH = 32, NKV = 8, HD = 128, NQ = NH * HD;

struct Variant {
    const char* kernel;
    uint32_t bq;     // tokens per threadgroup
    bool same_sums;  // sums in the order of attend_prefill_128_g4_f16: bits, else a tolerance
};

const Variant kVariants[] = {
    {"attend_prefill_128_g4_f16", 16, true}, {"attend_prefill_g4_v1", 16, true},
    {"attend_prefill_g4_v2", 16, false},     {"attend_prefill_g4_v3", 16, false},
    {"attend_prefill_g4_v4", 16, false},     {"attend_prefill_g4_v5_32", 16, false},
    {"attend_prefill_g4_v5_64", 16, false},
};

struct Inputs {
    Buf q, k, v, o;
    uint32_t pos0 = 0, nb = 0;
};

Inputs make_inputs(Device& dev, uint32_t pos0, uint32_t nb, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    Inputs in;
    in.pos0 = pos0, in.nb = nb;
    const size_t cells = (size_t)pos0 + nb;
    in.q = dev.floats((size_t)(nb + 16) * NQ);
    for (size_t i = 0; i < (size_t)(nb + 16) * NQ; i++) in.q.f32()[i] = nd(rng);
    // the FP16 tiles of the cache: [position][kv head][dimension], two halves per float slot
    in.k = dev.floats((cells + 64) * NKV * HD / 2);
    in.v = dev.floats((cells + 64) * NKV * HD / 2);
    auto* kh = reinterpret_cast<_Float16*>(in.k.f32());
    auto* vh = reinterpret_cast<_Float16*>(in.v.f32());
    for (size_t i = 0; i < cells * NKV * HD; i++) kh[i] = (_Float16)nd(rng), vh[i] = (_Float16)nd(rng);
    in.o = dev.floats((size_t)nb * NQ);
    return in;
}

template <class F>
double run_gpu_s(Device& dev, F&& f) {
    double s = 0;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        Dispatch d{enc, dev};
        f(d);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        s = cb.GPUEndTime - cb.GPUStartTime;
    }
    return s;
}

// Tokens [t_base, t_base + n) of the chunk in one dispatch, as Pass::attention runs one slice
void attend(Dispatch& d, const Variant& var, const Inputs& in, uint32_t t_base, uint32_t n) {
    const AttnPParams p{NH, NKV, HD, NQ, NQ, in.pos0, t_base, t_base + n, 1.0f / std::sqrt((float)HD)};
    d.run(var.kernel, {in.q, in.k, in.v, in.o}, p, MTLSizeMake((n + var.bq - 1) / var.bq, NKV, 1),
          MTLSizeMake(256, 1, 1));
}

// FLOP of QK and PV for nb tokens after pos0 cached positions: 2 x 2 x HD per head and key, keys pos0 + t + 1
double flops(uint32_t pos0, uint32_t nb) {
    const double keys = (double)nb * pos0 + (double)nb * (nb + 1) / 2;
    return 4.0 * HD * NH * keys;
}

std::vector<float> out_of(const Inputs& in) { return {in.o.f32(), in.o.f32() + (size_t)in.nb * NQ}; }

// The attention of every token and head in double: the reference both kernels are measured against
std::vector<double> cpu_reference(const Inputs& in) {
    const auto* kh = reinterpret_cast<const _Float16*>(in.k.f32());
    const auto* vh = reinterpret_cast<const _Float16*>(in.v.f32());
    std::vector<double> out((size_t)in.nb * NQ, 0.0), sc;
    const double scale = 1.0 / std::sqrt((double)HD);
    for (uint32_t t = 0; t < in.nb; t++) {
        const uint32_t keys = in.pos0 + t + 1;
        sc.assign(keys, 0.0);
        for (uint32_t h = 0; h < NH; h++) {
            const uint32_t kvh = h / (NH / NKV);
            const float* qv = in.q.f32() + (size_t)t * NQ + (size_t)h * HD;
            double mx = -1e300;
            for (uint32_t c = 0; c < keys; c++) {
                const _Float16* kr = kh + ((size_t)c * NKV + kvh) * HD;
                double d = 0;
                for (uint32_t i = 0; i < HD; i++) d += (double)qv[i] * (double)kr[i];
                sc[c] = d * scale, mx = std::max(mx, sc[c]);
            }
            double sum = 0;
            for (uint32_t c = 0; c < keys; c++) sc[c] = std::exp(sc[c] - mx), sum += sc[c];
            double* orow = out.data() + (size_t)t * NQ + (size_t)h * HD;
            for (uint32_t c = 0; c < keys; c++) {
                const _Float16* vr = vh + ((size_t)c * NKV + kvh) * HD;
                for (uint32_t i = 0; i < HD; i++) orow[i] += sc[c] / sum * (double)vr[i];
            }
        }
    }
    return out;
}

// Per output row (token, head): |o - ref| / |ref|, the largest and the mean over all rows
struct RowError {
    double worst = 0, mean = 0;
};
RowError row_error(const std::vector<float>& o, const std::vector<double>& ref) {
    RowError e;
    const size_t rows = ref.size() / HD;
    for (size_t r = 0; r < rows; r++) {
        double dn = 0, rn = 0;
        for (uint32_t i = 0; i < HD; i++) {
            const double d = o[r * HD + i] - ref[r * HD + i];
            dn += d * d, rn += ref[r * HD + i] * ref[r * HD + i];
        }
        const double rel = std::sqrt(dn / std::max(rn, 1e-30));
        e.worst = std::max(e.worst, rel), e.mean += rel / (double)rows;
    }
    return e;
}

// K and V as the int8 cache holds them (models/kv_int8.h: groups of 32, scale max|x| / 127, round to nearest even),
// read back to the FP16 tiles the kernel takes: the error the cache adds before any kernel runs
void round_int8(Buf& b, size_t values) {
    auto* h = reinterpret_cast<_Float16*>(b.f32());
    for (size_t g = 0; g < values; g += 32) {
        float mx = 0;
        for (size_t i = g; i < g + 32; i++) mx = std::max(mx, std::fabs((float)h[i]));
        const float sc = mx > 0 ? mx / 127.0f : 1.0f;
        for (size_t i = g; i < g + 32; i++) h[i] = (_Float16)(std::nearbyint((float)h[i] / sc) * sc);
    }
}

// v5 with 32-key tiles widens half K/V blocks to float in registers; v4 widens them while staging. Same values, same
// sums: identical bits, unless the layout behind thread_elements() changes
void check_v5_against_v4(Device& dev, const Inputs& in) {
    const auto by_name = [](const char* n) {
        for (const Variant& v : kVariants)
            if (std::strcmp(v.kernel, n) == 0) return v;
        return kVariants[0];
    };
    run_gpu_s(dev, [&](Dispatch& d) { attend(d, by_name("attend_prefill_g4_v4"), in, 0, in.nb); });
    const std::vector<float> v4 = out_of(in);
    run_gpu_s(dev, [&](Dispatch& d) { attend(d, by_name("attend_prefill_g4_v5_32"), in, 0, in.nb); });
    const bool same = std::memcmp(out_of(in).data(), v4.data(), v4.size() * 4) == 0;
    EXPECT(same);
    printf("  attend_prefill_g4_v5_32 against v4: %s\n", same ? "bit for bit" : "DIFFERENT BITS");
}

void check_variants(Device& dev) {
    // 300 cached positions and 70 tokens: partial KV tiles and a partial token block
    Inputs in = make_inputs(dev, 300, 70, 1);
    run_gpu_s(dev, [&](Dispatch& d) { attend(d, kVariants[0], in, 0, in.nb); });
    const std::vector<float> ref = out_of(in);
    // 4,096 cached positions and 64 tokens: the error against the double reference, today's kernel first
    Inputs deep = make_inputs(dev, 4096, 64, 3);
    const std::vector<double> exact = cpu_reference(deep);
    for (const Variant& var : kVariants) {
        run_gpu_s(dev, [&](Dispatch& d) { attend(d, var, deep, 0, deep.nb); });
        const RowError e = row_error(out_of(deep), exact);
        printf("  %-34s against double at 4K: worst %.3g, mean %.3g (|o - ref| / |ref| per row)\n", var.kernel, e.worst,
               e.mean);
    }
    {
        Inputs q8 = make_inputs(dev, 4096, 64, 3);
        const size_t values = ((size_t)q8.pos0 + q8.nb) * NKV * HD;
        round_int8(q8.k, values), round_int8(q8.v, values);
        run_gpu_s(dev, [&](Dispatch& d) { attend(d, kVariants[0], q8, 0, q8.nb); });
        const RowError e = row_error(out_of(q8), exact);
        printf("  %-34s against double at 4K: worst %.3g, mean %.3g\n", "today's on int8-rounded K/V", e.worst, e.mean);
    }
    check_v5_against_v4(dev, deep);
    check_v5_against_v4(dev, in);
    for (const Variant& var : kVariants) {
        run_gpu_s(dev, [&](Dispatch& d) { attend(d, var, in, 0, in.nb); });
        const std::vector<float> one = out_of(in);
        double worst = 0;
        for (size_t i = 0; i < ref.size(); i++) worst = std::max(worst, (double)std::fabs(one[i] - ref[i]));
        if (var.same_sums)
            EXPECT(std::memcmp(one.data(), ref.data(), ref.size() * 4) == 0);
        else
            EXPECT(worst < 2e-3);
        run_gpu_s(dev, [&](Dispatch& d) {
            attend(d, var, in, 0, 32);
            attend(d, var, in, 32, in.nb - 32);
        });
        EXPECT(std::memcmp(out_of(in).data(), one.data(), one.size() * 4) == 0);
        printf("  %-34s against g4_f16: max |d| %.3g, two slices = one\n", var.kernel, worst);
    }
}

// One layer of a 2,048-token chunk after POS0 positions in slices of 512 (0.15 s each, under the 0.5 s
// command-buffer ceiling); the best of 3 runs after one warmup
void bench_at(Device& dev, uint32_t POS0) {
    constexpr uint32_t NB = 2048, SLICE = 512;
    Inputs in = make_inputs(dev, POS0, NB, 2);
    printf("depth %u:\n", POS0);
    for (const Variant& var : kVariants) {
        double best = 1e9;
        for (int r = 0; r < 4; r++) {
            double s = 0;
            for (uint32_t t = 0; t < NB; t += SLICE)
                s += run_gpu_s(dev, [&](Dispatch& d) { attend(d, var, in, t, SLICE); });
            if (r > 0) best = std::min(best, s);
        }
        printf("  %-34s %8.2f ms per layer, %.2f TFLOPS (x40 layers: %.2f s per chunk)\n", var.kernel, best * 1e3,
               flops(POS0, NB) / best / 1e12, best * 40);
    }
}

// 45K and 90K: attention is 64% and 74% of the chunk there
void bench(Device& dev) {
    bench_at(dev, 45056);
    bench_at(dev, 90112);
}

int test_main(int argc, char** argv) {
    Device dev;
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        bench(dev);
        return 0;
    }
    check_variants(dev);
    printf("attend_prefill_g4: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    return tona::test::guard("attend_prefill_g4", [&] { return test_main(argc, argv); });
}
