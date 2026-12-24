// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The int8 K and V planes of the Ornith family (kernels/kv_q8.metal, attend_gpart*_q8 in kernels/attend_group.metal),
// on random data in the shapes of Ornith (gated, head 256) and Bolt (plain, head 128):
//   kvq8_commit writes the bytes and scales of kv8::quantize_vec (models/kv_int8.h), bit for bit;
//   attend_gpart*_q8 and attend_prefill_*_q8 on the planes give the bits of the f32 kernels on the dequantized
//   values, for a decode of 1 and 3 tokens, the multi-token decode kernels and a prefill of 64 tokens.
//   against the f16 kernel on the values before rounding it stays within the int8 rounding (printed).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/metal/device.h"
#include "backends/metal/kernels/params.h"
#include "models/kv_int8.h"
#include "testing/test_guard.h"

static int g_fail = 0;
#define EXPECT(c)                                                                       \
    do {                                                                                \
        if (!(c)) {                                                                     \
            fprintf(stderr, "%s:%d: expectation failed: %s\n", __FILE__, __LINE__, #c); \
            g_fail++;                                                                   \
        }                                                                               \
    } while (0)

using namespace tona::metal;

namespace {

struct Shape {
    const char* name;
    const char* base;     // the decode kernel without format suffix
    const char* prefill;  // the prefill kernel without format suffix
    uint32_t prefill_threads;
    uint32_t max_m;  // the widest multi-token decode kernel (_m2 .. _m4)
    uint32_t nh, nkv, hd;
    bool gated;  // Q rows hold Q and the gate (attend_gpart with G)
};
// Ornith 1.5: 16 Q heads, 2 KV heads, 256; Bolt: 32 Q heads, 2 KV heads, 128
constexpr Shape kShapes[] = {{"ornith", "attend_gpart", "attend_prefill_256_g", 512, 2, 16, 2, 256, true},
                             {"bolt", "attend_gpart_plain", "attend_prefill_128", 256, 4, 32, 2, 128, false}};
constexpr uint32_t kCells = 3000;

void run(Device& dev, const auto& f) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        Dispatch d{enc, dev};
        f(d);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

uint64_t vec_bytes(uint32_t hd) { return hd + hd / 32 * 4; }

// The planes of one of K or V: commit on the GPU, the same bytes by kv8::quantize_vec on the host, and the values
// read back as q * scale
Buf commit_and_check(Device& dev, const Shape& s, const std::vector<float>& x, std::vector<float>& deq) {
    const uint64_t vecs = (uint64_t)kCells * s.nkv;
    Buf src = dev.floats(vecs * s.hd), plane = dev.floats((vecs * vec_bytes(s.hd) + 3) / 4);
    std::memcpy(src.f32(), x.data(), x.size() * 4);
    run(dev, [&](Dispatch& d) {
        d.run("kvq8_commit", {src, plane}, M3Kv8Params{s.nkv, s.hd, kCells, 0}, MTLSizeMake(kCells, s.nkv, 1),
              MTLSizeMake(32, 1, 1));
    });
    std::vector<int8_t> q(s.hd);
    std::vector<float> sc(s.hd / 32);
    deq.resize(x.size());
    int bad = 0;
    for (uint64_t v = 0; v < vecs; v++) {
        tona::kv8::quantize_vec(x.data() + v * s.hd, (int)s.hd, q.data(), sc.data());
        const uint8_t* g = (const uint8_t*)plane.b.contents + v * vec_bytes(s.hd);
        bad += std::memcmp(g, q.data(), s.hd) != 0 || std::memcmp(g + s.hd, sc.data(), sc.size() * 4) != 0;
        for (uint32_t i = 0; i < s.hd; i++) deq[v * s.hd + i] = tona::kv8::dequantize(q[i], sc[i / 32]);
    }
    EXPECT(bad == 0);
    return plane;
}

// The parts of the decode kernel `kn` for nb tokens ending at kCells cells
struct Qkv {
    Buf q, k, v;
};

// grid_z: nb for the one-token kernel (a token per threadgroup row), 1 for the nb-token kernel _m<nb>
std::vector<float> parts(Device& dev, const Shape& s, const std::string& kn, const Qkv& in, uint32_t nb,
                         uint32_t grid_z) {
    const uint32_t nq = s.nh * s.hd;
    const AttnGParams p{
        s.nh, s.nkv, s.hd, kCells - nb + 1, ATTN_GPARTS, nb, (s.gated ? 2 : 1) * nq, 1.0f / std::sqrt((float)s.hd)};
    Buf out = dev.floats((uint64_t)nb * s.nh * ATTN_GPARTS * (s.hd + 2));
    run(dev, [&](Dispatch& d) {
        d.run(kn, {in.q, in.k, in.v, out}, p, MTLSizeMake(attn_gparts_of(p), s.nkv, grid_z),
              MTLSizeMake(uint64_t{32} * (s.nh / s.nkv), 1, 1));
    });
    return {out.f32(), out.f32() + out.b.length / 4};
}

// The prefill kernel `kn` for the last nb tokens of kCells cells, its output rows
std::vector<float> prefill(Device& dev, const Shape& s, const std::string& kn, const Qkv& in, uint32_t nb) {
    const uint32_t nq = s.nh * s.hd, group = s.nh / s.nkv;
    const AttnPParams p{s.nh,        s.nkv, s.hd, (s.gated ? 2 : 1) * nq,       nq,
                        kCells - nb, 0,     nb,   1.0f / std::sqrt((float)s.hd)};
    Buf out = dev.floats((uint64_t)(nb + 16) * nq);
    run(dev, [&](Dispatch& d) {
        d.run(kn, {in.q, in.k, in.v, out}, p, MTLSizeMake((nb + 7) / 8, s.nkv, (group + 7) / 8),
              MTLSizeMake(s.prefill_threads, 1, 1));
    });
    return {out.f32(), out.f32() + (uint64_t)nb * nq};
}

Buf upload(Device& dev, const std::vector<float>& x) {
    Buf b = dev.floats(x.size());
    std::memcpy(b.f32(), x.data(), x.size() * 4);
    return b;
}

Buf upload_f16(Device& dev, const std::vector<float>& x) {
    Buf b = dev.floats((x.size() + 1) / 2);
    auto* h = reinterpret_cast<_Float16*>(b.f32());
    for (size_t i = 0; i < x.size(); i++) h[i] = (_Float16)x[i];
    return b;
}

struct Planes {
    Buf q, kq, vq, kf, vf, k16, v16;
};

// Decode of 1 and 3 tokens: q8 against f32 on the read-back values (bits) and against f16 (deviation)
void check_decode(Device& dev, const Shape& s, const Planes& b) {
    for (const uint32_t nb : {1u, 3u}) {
        const auto a8 = parts(dev, s, std::string(s.base) + "_q8", {b.q, b.kq, b.vq}, nb, nb);
        const auto a32 = parts(dev, s, s.base, {b.q, b.kf, b.vf}, nb, nb);
        const auto a16 = parts(dev, s, std::string(s.base) + "_f16", {b.q, b.k16, b.v16}, nb, nb);
        const bool same = std::memcmp(a8.data(), a32.data(), a8.size() * 4) == 0;
        EXPECT(same);
        double worst = 0, top = 0;
        for (size_t i = 0; i < a8.size(); i++) {
            worst = std::max(worst, (double)std::fabs(a8[i] - a16[i]));
            top = std::max(top, (double)std::fabs(a16[i]));
        }
        std::printf("  %-6s %u tokens: q8 = f32 on the read-back values %s, max |q8 - f16| / max |f16| %.2e\n", s.name,
                    nb, same ? "bit for bit" : "DIFFERS", worst / top);
    }
}

// Decode of 2 to max_m tokens in one pass (the _m kernels of speculative decoding)
void check_multi(Device& dev, const Shape& s, const Planes& b) {
    for (uint32_t m = 2; m <= s.max_m; m++) {
        const std::string w = "_m" + std::to_string(m);
        const auto a8 = parts(dev, s, std::string(s.base) + "_q8" + w, {b.q, b.kq, b.vq}, m, 1);
        const auto a32 = parts(dev, s, std::string(s.base) + w, {b.q, b.kf, b.vf}, m, 1);
        const bool same = std::memcmp(a8.data(), a32.data(), a8.size() * 4) == 0;
        EXPECT(same);
        std::printf("  %-6s %u tokens in one pass (_m%u): q8 = f32 on the read-back values %s\n", s.name, m, m,
                    same ? "bit for bit" : "DIFFERS");
    }
}

void check_prefill(Device& dev, const Shape& s, const Planes& b) {
    const auto pa = prefill(dev, s, std::string(s.prefill) + "_q8", {b.q, b.kq, b.vq}, 64);
    const auto pb = prefill(dev, s, s.prefill, {b.q, b.kf, b.vf}, 64);
    const bool same = std::memcmp(pa.data(), pb.data(), pa.size() * 4) == 0;
    EXPECT(same);
    std::printf("  %-6s prefill of 64 tokens: q8 = f32 on the read-back values %s\n", s.name,
                same ? "bit for bit" : "DIFFERS");
}

void check_shape(Device& dev, const Shape& s) {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    const uint64_t n = (uint64_t)kCells * s.nkv * s.hd;
    std::vector<float> k(n), v(n), kd, vd, q((uint64_t)(64 + 16) * s.nh * s.hd * (s.gated ? 2 : 1));
    for (float& x : k) x = nd(rng) * 2.0f;
    for (float& x : v) x = nd(rng);
    for (float& x : q) x = nd(rng);
    Planes b;
    b.kq = commit_and_check(dev, s, k, kd);
    b.vq = commit_and_check(dev, s, v, vd);
    b.q = upload(dev, q);
    b.kf = upload(dev, kd);
    b.vf = upload(dev, vd);
    b.k16 = upload_f16(dev, k);
    b.v16 = upload_f16(dev, v);
    check_decode(dev, s, b);
    check_multi(dev, s, b);
    check_prefill(dev, s, b);
}

// A threadgroup over the pipeline's limit throws with the kernel's name instead of running no thread
void check_too_large(Device& dev) {
    const std::string kn = std::string(kShapes[0].base) + "_q8";  // compiled for at most 512 threads
    const Buf b = dev.floats(16);
    bool threw = false;
    run(dev, [&](Dispatch& d) {
        try {
            d.run(kn, {b, b, b, b}, AttnGParams{}, MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()).contains(kn);
        }
    });
    EXPECT(threw);
    std::printf("  %s with 1024 threads per threadgroup: %s\n", kn.c_str(), threw ? "refused" : "NOT REFUSED");
}

}  // namespace

int main() {
    return tona::test::guard("kv_q8", [] {
        Device dev;
        for (const Shape& s : kShapes) check_shape(dev, s);
        check_too_large(dev);
        std::printf("kv_q8: %s\n", g_fail ? "FAILED" : "ok");
        return g_fail ? 1 : 0;
    });
}
