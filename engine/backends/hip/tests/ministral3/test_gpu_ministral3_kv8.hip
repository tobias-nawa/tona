// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The quantized KV cache of Ministral 3 (models/kv_int8.h; int8, K8V4 and K4V4 rows) at the real shapes (32 Q heads, 8
// KV heads, head dim 128):
//   1. The rows the write kernels produce are byte-identical to the host rounding when the rotation is the identity
//      (n_rot 0), through both rope kernels (one token, a pass of 5 tokens), and within half a step with RoPE.
//   2. Decode (tile kernel, scalar kernel) and prefill (WMMA kernel, scalar kernel) attention over int8 rows agree with
//      the same kernels over an F16 cache that holds the dequantized values. Bound: 2e-3 of the largest magnitude of
//      the F16 result (the F16 cache rounds the values once more, the int8 path reads them as f32 in the scalar
//      kernels).
// Needs the GPU, no model.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "backends/hip/models/ministral3/kernels.h"
#include "backends/hip/tools/tona_hip_check.h"
#include "models/kv_int8.h"

namespace m3 = tona::gpu::ministral3;
using tona::tools::DeviceBuffer;

namespace {

constexpr int kNh = 32, kNkv = 8, kHd = 128;
int fails = 0;
tona::kv8::RowFormat g_fmt = tona::kv8::kInt8;  // the format under test: main runs every check for each format

std::vector<float> random_vec(size_t n, float scale) {
    static std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return v;
}

// Device memory holding a copy of a host vector (DeviceBuffer cannot be moved, so the copy happens in the constructor)
struct Uploaded : DeviceBuffer {
    template <class T>
    explicit Uploaded(const std::vector<T>& v) : DeviceBuffer(std::max<size_t>(v.size() * sizeof(T), 4)) {
        CHECK(hipMemcpy(get(), v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    }
};

template <class T>
std::vector<T> download(const DeviceBuffer& b, size_t n) {
    CHECK(hipDeviceSynchronize());
    std::vector<T> v(n);
    CHECK(hipMemcpy(v.data(), b.get(), n * sizeof(T), hipMemcpyDeviceToHost));
    return v;
}

// Tokens [0, n) of random K and V through the rope kernel (rotation n_rot) and the int8 write kernel at pos0
struct Written {
    std::vector<uint8_t> rows;
    std::vector<float> k, v;  // what went in
};

Written write_rows(int n, int64_t pos0, int n_rot) {
    Written w;
    w.k = random_vec((size_t)n * kNkv * kHd, 2.0f), w.v = random_vec((size_t)n * kNkv * kHd, 1.0f);
    std::vector<float> q = random_vec((size_t)n * kNh * kHd, 1.0f);
    std::vector<double> inv(128);
    for (int i = 0; i < 128; ++i) inv[i] = std::pow(10000.0, -2.0 * i / kHd);
    const int64_t rb = tona::kv8::row_bytes(kNkv, kHd, g_fmt);
    Uploaded dq(q), dk(w.k), dv(w.v), dinv(inv);
    DeviceBuffer d8(((size_t)pos0 + n) * rb);
    CHECK(hipMemset(d8.get(), 0, ((size_t)pos0 + n) * rb));
    m3::RopeKvArgs ra{dq.get<float>(),
                      dk.get<float>(),
                      dv.get<float>(),
                      nullptr,
                      nullptr,
                      dinv.get<double>(),
                      kNh,
                      kNkv,
                      kHd,
                      n_rot,
                      n,
                      pos0,
                      0,
                      0.0f,
                      nullptr,
                      nullptr,
                      {}};
    ra.kv8 = d8.get<uint8_t>();
    ra.kv8_fmt = g_fmt;
    // more than one token takes the shared kernel, one token the per-head kernel
    m3::launch_rope_kv(ra, nullptr);
    m3::launch_kv8_write(ra, nullptr);
    w.rows = download<uint8_t>(d8, ((size_t)pos0 + n) * rb);
    return w;
}

// 1 when a value of the row is more than half a step (plus the rounding of the angle) from the host value
int rope_row_off(const Written& w, const uint8_t* row, int t, int h, int d) {
    const size_t at = ((size_t)t * kNkv + h) * kHd;
    float want_k = w.k[at + d];
    if (d < kHd) {  // n_rot = 128: every pair is rotated by pos * 10000^(-2i / 128)
        const int i = d / 2;
        const double ang = (double)(3 + t) * std::pow(10000.0, -2.0 * i / kHd);
        const float c = (float)std::cos(ang), s = (float)std::sin(ang);
        const float x0 = w.k[at + 2 * i], x1 = w.k[at + 2 * i + 1];
        want_k = d % 2 == 0 ? x0 * c - x1 * s : x0 * s + x1 * c;
    }
    const auto step = [&](bool is_v) {
        return reinterpret_cast<const float*>(
            row + tona::kv8::scale_offset(kNkv, kHd, h, is_v, g_fmt))[d / tona::kv8::kGroup];
    };
    const float got_k = tona::kv8::read_value(row, {kNkv, kHd, g_fmt}, h, false, d);
    const float got_v = tona::kv8::read_value(row, {kNkv, kHd, g_fmt}, h, true, d);
    return (std::fabs(got_k - want_k) > step(false) * 0.51f + 1e-4f) +
           (std::fabs(got_v - w.v[at + d]) > step(true) * 0.51f);
}

void check_rows(const char* what, int n, bool identity) {
    const Written w = write_rows(n, 3, identity ? 0 : 128);
    const int64_t rb = tona::kv8::row_bytes(kNkv, kHd, g_fmt);
    int bad = 0;
    for (int t = 0; t < n; ++t) {
        const uint8_t* row = w.rows.data() + (3 + t) * rb;
        if (identity) {
            std::vector<uint8_t> want(rb);
            tona::kv8::write_row(&w.k[(size_t)t * kNkv * kHd], &w.v[(size_t)t * kNkv * kHd], kNkv, kHd, want.data(),
                                 g_fmt);
            bad += std::memcmp(row, want.data(), rb) != 0;
        } else {  // V as it is, K rotated on the host in double; each within half a step of the cache
            for (int h = 0; h < kNkv; ++h)
                for (int d = 0; d < kHd; ++d) bad += rope_row_off(w, row, t, h, d);
        }
    }
    std::printf("%-44s %d of %d tokens differ, %s\n", what, bad, n, bad ? "FAILED" : "ok");
    fails += bad != 0;
}

void compare(const char* what, const std::vector<float>& got, const std::vector<float>& want) {
    float mx = 0, diff = 0;
    for (size_t i = 0; i < want.size(); i++) {
        mx = std::max(mx, std::fabs(want[i]));
        diff = std::max(diff, std::fabs(got[i] - want[i]));
    }
    const bool ok = diff <= 2e-3f * std::max(mx, 1e-3f);
    std::printf("%-44s max|ref| %.4g  max diff %.3g  %s\n", what, mx, diff, ok ? "ok" : "FAILED");
    fails += !ok;
}

enum class Kernel { DecodeGqa, DecodeScalar, PrefillWmma };

// The attention of nt queries at pos0 over a cache of ctx positions, from int8 rows or from the F16 copy
struct F16Cache {  // the F16 copy of the cache; empty: attend over the int8 rows
    const DeviceBuffer* k = nullptr;
    const DeviceBuffer* v = nullptr;
};

std::vector<float> attend(Kernel kind, int nt, int64_t pos0, const std::vector<float>& q, const DeviceBuffer& rows8,
                          const F16Cache& f16) {
    const DeviceBuffer *kc = f16.k, *vc = f16.v;
    constexpr int kSplits = 8;
    Uploaded dq(q);
    DeviceBuffer out((size_t)nt * kNh * kHd * 4), po((size_t)kNh * kSplits * kHd * 4), pm((size_t)kNh * kSplits * 4),
        ps((size_t)kNh * kSplits * 4);
    m3::AttnArgs a{dq.get<float>(),
                   kc ? kc->get<_Float16>() : nullptr,
                   vc ? vc->get<_Float16>() : nullptr,
                   po.get<float>(),
                   pm.get<float>(),
                   ps.get<float>(),
                   out.get<float>(),
                   nullptr,
                   kNh,
                   kNkv,
                   kHd,
                   nt,
                   kSplits,
                   pos0};
    if (!kc) a.kv8 = rows8.get<uint8_t>();
    a.kv8_fmt = g_fmt;
    const bool decode = kind == Kernel::DecodeGqa || kind == Kernel::DecodeScalar;
    if (!decode) a.splits = 1;
    if (kind == Kernel::DecodeGqa) {
        if (!m3::launch_attn_decode_gqa(a, nullptr)) m3::launch_attn_decode(a, nullptr);
    } else if (kind == Kernel::DecodeScalar) {
        m3::launch_attn_decode(a, nullptr);
    } else {
        m3::launch_attn_prefill(a, nullptr);
    }
    return download<float>(out, (size_t)nt * kNh * kHd);
}

void check_attention(const char* what, Kernel kind, int nt, int64_t ctx) {
    const int64_t pos0 = ctx - nt;
    const Written w = write_rows((int)ctx, 0, 0);
    const int64_t rb = tona::kv8::row_bytes(kNkv, kHd, g_fmt);
    std::vector<_Float16> k16((size_t)ctx * kNkv * kHd), v16(k16.size());
    for (int64_t p = 0; p < ctx; ++p)
        for (int h = 0; h < kNkv; ++h)
            for (int d = 0; d < kHd; ++d) {
                const uint8_t* row = w.rows.data() + p * rb;
                k16[((size_t)p * kNkv + h) * kHd + d] =
                    (_Float16)tona::kv8::read_value(row, {kNkv, kHd, g_fmt}, h, false, d);
                v16[((size_t)p * kNkv + h) * kHd + d] =
                    (_Float16)tona::kv8::read_value(row, {kNkv, kHd, g_fmt}, h, true, d);
            }
    Uploaded d8(w.rows), dk(k16), dv(v16);
    const auto q = random_vec((size_t)nt * kNh * kHd, 1.0f);
    compare(what, attend(kind, nt, pos0, q, d8, {}), attend(kind, nt, pos0, q, d8, {&dk, &dv}));
}

}  // namespace

// Every check for one row format
void run_format(const char* name) {
    std::printf("== rows of %s ==\n", name);
    check_rows("rows, identity rotation, 1 token", 1, true);
    check_rows("rows, identity rotation, 5 tokens", 5, true);
    check_rows("rows, identity rotation, 200 tokens", 200, true);
    check_rows("rows, RoPE, 1 token", 1, false);
    check_rows("rows, RoPE, 5 tokens", 5, false);
    check_attention("decode, tile kernel, 700 positions", Kernel::DecodeGqa, 1, 700);
    check_attention("decode, scalar kernel, 700 positions", Kernel::DecodeScalar, 1, 700);
    check_attention("prefill, WMMA kernel, 40 of 700", Kernel::PrefillWmma, 40, 700);
    check_attention("prefill, WMMA kernel, 3 of 33", Kernel::PrefillWmma, 3, 33);
}

int main() {
    g_fmt = tona::kv8::kInt8, run_format("int8");
    g_fmt = tona::kv8::kK8V4, run_format("K8V4");
    g_fmt = tona::kv8::kInt4, run_format("K4V4");
    if (fails != 0) {
        std::fprintf(stderr, "ministral3_kv8: %d failure(s)\n", fails);
        return 1;
    }
    std::printf("ministral3_kv8: ok\n");
    return 0;
}
