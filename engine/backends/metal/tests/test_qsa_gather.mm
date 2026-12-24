// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// attend_g (each token's own cells, kernels/qsa_gather.metal) against attend_t (the union of a tile of 8 tokens) on
// random selections: the first positions, the change from "all blocks" to top-k, block borders, fewer cells than
// top_k, partial tiles, one token, 64K and 256K, groups of 8 and 12; f32 and FP16 caches.
// Old against new: a tolerance, never bits. attend_g sums S in 4 parts of 64 dimensions, attend_t in one chain of 256,
// so no case computes the same sums in the same order. Bit for bit within each kernel: attend_g in two slices against
// one, and both kernels for one token when every other token of the chunk selects other blocks (a token's result
// depends on its own selection only). --bench times both at 4K, 16K and 64K.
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

using tona::metal::AttnTParams;
using tona::metal::Buf;
using tona::metal::Device;
using tona::metal::Dispatch;

namespace {

constexpr uint32_t NKV = 2, HD = 256, BLK = 4;

struct Case {
    const char* name;
    uint32_t pos0, nb, top_k, nh;  // nh 16: Qwen4 (group 8), 24: the mini model (group 12)
};

Buf upload(Device& dev, const std::vector<float>& v) {
    const Buf b = dev.floats(v.size());
    std::memcpy(b.f32(), v.data(), v.size() * 4);
    return b;
}

// The same values as IEEE half, two per float slot
Buf upload_half(Device& dev, const std::vector<float>& v) {
    const Buf b = dev.floats((v.size() + 1) / 2);
    auto* h = reinterpret_cast<_Float16*>(b.f32());
    for (size_t i = 0; i < v.size(); i++) h[i] = (_Float16)v[i];
    return b;
}

template <class F>
double run_gpu_us(Device& dev, F&& f) {
    double us = 0;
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

// Inputs of one case: q with gate, K and V of all positions, the bitmaps of the selection
struct Inputs {
    Buf q, k32, v32, k16, v16, bits;
    AttnTParams p;
};

// Random top-k block sets per token (all complete blocks while there are at most top_k / BLK), written into in.bits;
// token `keep` keeps its row
void select_blocks(Inputs& in, const Case& c, uint32_t seed, uint32_t keep) {
    std::mt19937 rng(seed);
    const uint32_t n_top = c.top_k / BLK, bm_row = in.p.bm_row;
    auto* bits = reinterpret_cast<uint32_t*>(in.bits.f32());
    for (uint32_t t = 0; t < c.nb; t++) {
        if (t == keep) continue;
        const uint32_t n = (c.pos0 + t + 1) / BLK;
        std::vector<uint32_t> ids(n);
        for (uint32_t b = 0; b < n; b++) ids[b] = b;
        if (n > n_top) std::shuffle(ids.begin(), ids.end(), rng), ids.resize(n_top);
        std::fill(bits + (size_t)t * bm_row, bits + (size_t)(t + 1) * bm_row, 0u);
        for (const uint32_t b : ids) bits[(size_t)t * bm_row + b / 32] |= 1u << (b % 32);
    }
}

Inputs make_inputs(Device& dev, const Case& c, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    // attend_t reads whole windows of 8 cells, up to 7 past the last position (masked): the cache has that slack, as in
    // seq.mm
    const uint64_t cells = (uint64_t)c.pos0 + c.nb + 8, row = (uint64_t)NKV * HD;
    std::vector<float> q((size_t)c.nb * 2 * c.nh * HD), k(cells * row), v(cells * row);
    for (float& x : q) x = nd(rng);
    for (float& x : k) x = 0.7f * nd(rng);
    for (float& x : v) x = nd(rng);
    const uint32_t bm_row = (uint32_t)((cells / BLK + 31) / 32 + 1);
    Inputs in{upload(dev, q),
              upload(dev, k),
              upload(dev, v),
              upload_half(dev, k),
              upload_half(dev, v),
              dev.floats((size_t)c.nb * bm_row),
              {}};
    in.p =
        AttnTParams{c.nh, NKV, HD, 2 * c.nh * HD, c.nh * HD, BLK, c.pos0, c.nb, bm_row, 0, 1.0f / std::sqrt((float)HD)};
    select_blocks(in, c, seed, UINT32_MAX);
    return in;
}

double run_old(Device& dev, const Inputs& in, bool f16, const Buf& o) {
    return run_gpu_us(dev, [&](Dispatch& d) {
        d.run(f16 ? "attend_t_f16" : "attend_t", {in.q, f16 ? in.k16 : in.k32, f16 ? in.v16 : in.v32, in.bits, o}, in.p,
              MTLSizeMake((in.p.nb + 7) / 8, NKV, in.p.nh / NKV), MTLSizeMake(128, 1, 1));
    });
}

// attend_g over tokens [t0, t0 + n)
double run_new(Device& dev, const Inputs& in, bool f16, const Buf& o, uint32_t t0, uint32_t n) {
    AttnTParams p = in.p;
    p.t_base = t0;
    return run_gpu_us(dev, [&](Dispatch& d) {
        const bool two = p.nh / NKV > 8;
        const char* kn = two ? (f16 ? "attend_g2_f16" : "attend_g2") : f16 ? "attend_g_f16" : "attend_g";
        d.run(kn, {in.q, f16 ? in.k16 : in.k32, f16 ? in.v16 : in.v32, in.bits, o}, p, MTLSizeMake(n, NKV, 1),
              MTLSizeMake(128, 1, 1));
    });
}

// Token k of both kernels, bit for bit, after every other token got another block set
bool same_token(const Buf& a, const Buf& b, const Case& c, uint32_t k) {
    const size_t row = (size_t)c.nh * HD;
    return std::memcmp(a.f32() + k * row, b.f32() + k * row, row * 4) == 0;
}

bool neighbours_free(Device& dev, Inputs& in, const Case& c, bool f16, const Buf& o_old, const Buf& o_new) {
    const uint32_t k = c.nb / 2;
    const size_t n_out = (size_t)c.nb * c.nh * HD;
    const Buf o2_old = dev.floats(n_out), o2_new = dev.floats(n_out);
    select_blocks(in, c, 777 + c.pos0, k);
    run_old(dev, in, f16, o2_old);
    run_new(dev, in, f16, o2_new, 0, c.nb);
    return same_token(o_old, o2_old, c, k) && same_token(o_new, o2_new, c, k);
}

void check_case(Device& dev, const Case& c, bool f16) {
    Inputs in = make_inputs(dev, c, 1234 + c.pos0);
    const size_t n_out = (size_t)c.nb * c.nh * HD;
    const Buf o_old = dev.floats(n_out), o_new = dev.floats(n_out), o_cut = dev.floats(n_out);
    run_old(dev, in, f16, o_old);
    run_new(dev, in, f16, o_new, 0, c.nb);
    const uint32_t half = c.nb / 2;
    run_new(dev, in, f16, o_cut, 0, half);
    run_new(dev, in, f16, o_cut, half, c.nb - half);
    // Tolerance: |new - old| <= 2e-5 + 1e-4 |old|. Both sum the same f32 products in another order: S over 256
    // dimensions (rounding about 256 * 6e-8 relative), then a softmax over up to 2,051 cells
    double worst = 0;
    bool finite = true, within = true;
    for (size_t i = 0; i < n_out; i++) {
        const double a = o_old.f32()[i], b = o_new.f32()[i];
        finite = finite && std::isfinite(b);
        within = within && std::fabs(b - a) <= 2e-5 + 1e-4 * std::fabs(a);
        worst = std::max(worst, std::fabs(b - a));
    }
    const bool same_cut = std::memcmp(o_new.f32(), o_cut.f32(), n_out * 4) == 0;
    const bool alone = c.nb > 1 && neighbours_free(dev, in, c, f16, o_old, o_new);
    printf("%-28s %s: max |new - old| %.2e, slices bit-identical %s, token alone %s\n", c.name, f16 ? "f16" : "f32",
           worst, same_cut ? "yes" : "NO", c.nb > 1 ? (alone ? "yes" : "NO") : "-");
    EXPECT(finite);
    EXPECT(within);
    EXPECT(same_cut);
    EXPECT(c.nb == 1 || alone);
}

void bench(Device& dev) {
    for (const uint32_t pos : {4096u, 16384u, 65536u}) {
        const Case c{"bench", pos, 256, 2048, 16};
        const Inputs in = make_inputs(dev, c, 99);
        const Buf o = dev.floats((size_t)c.nb * c.nh * HD);
        for (const bool f16 : {false, true}) {
            double t_old = 1e30, t_new = 1e30;
            for (int r = 0; r < 5; r++) {
                t_old = std::min(t_old, run_old(dev, in, f16, o));
                t_new = std::min(t_new, run_new(dev, in, f16, o, 0, c.nb));
            }
            printf("pos %6u, 256 tokens, %s: attend_t %8.0f us, attend_g %8.0f us (best of 5)\n", pos,
                   f16 ? "f16" : "f32", t_old, t_new);
        }
    }
}

}  // namespace

static int test_main(int argc, char** argv) {
    Device dev;
    const Case cases[] = {
        {"first positions", 0, 37, 2048, 16},           {"top-k starts (2041)", 2041, 50, 2048, 16},
        {"block borders (5003)", 5003, 19, 2048, 16},   {"fewer cells (top_k 64)", 700, 40, 64, 16},
        {"partial tile (12001)", 12001, 13, 2048, 16},  {"64K", 65530, 24, 2048, 16},
        {"group 12, top_k 64 (mini)", 300, 45, 64, 24}, {"group 12, 9000", 9000, 21, 2048, 24},
        {"one token (3000)", 3000, 1, 2048, 16},        {"256K", 262140, 3, 2048, 16},
    };
    for (const Case& c : cases)
        for (const bool f16 : {false, true}) check_case(dev, c, f16);
    if (g_fail != 0) {
        fprintf(stderr, "qsa_gather: %d failure(s)\n", g_fail);
        return 1;
    }
    if (argc > 1 && std::string(argv[1]) == "--bench") bench(dev);
    printf("qsa_gather: ok\n");
    return 0;
}

int main(int argc, char** argv) {
    return tona::test::guard("qsa_gather", [&] { return test_main(argc, argv); });
}
