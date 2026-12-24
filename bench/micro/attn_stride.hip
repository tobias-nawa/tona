// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Prefill attention (k_fattn_prefill_wave, hd 256, 16 heads over 2 KV heads) with other row strides of K and V^T in the
// LDS. The strides decide the bank pattern of the 16-byte fragment reads (bench/micro/lds_wmma.hip sweep: the rate
// depends on the stride mod 32 dwords). Times each pair and compares the output bits with the strides of the kernel.
// Usage: attn_stride [reps]
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "backends/hip/kernels/fattn_wave.h"
#include "backends/hip/kernels/prefill_fattn.h"

static void ck(hipError_t e, int line) {
    if (e != hipSuccess) {
        std::printf("hip error %s at line %d\n", hipGetErrorString(e), line);
        std::exit(1);
    }
}
#define CK(x) ck((x), __LINE__)

namespace tona::gpu {
namespace {

// Row strides in halves: K [cell][LQ] and V^T [dimension][VS]
template <int HD, int CCB, int LQ, int VS>
struct Lay {
    static constexpr int BYTES = CCB * LQ * 2 + HD * VS * 2;
};

template <int HD, int CCB, int THREADS, int LQ, int VS>
__device__ __forceinline__ void stage_ls(const fa::KvHead k, _Float16* Ks, _Float16* Vt, int64_t c0, int cn) {
    constexpr int GROUPS = HD / 8, ITEMS = CCB * GROUPS;
#pragma unroll
    for (int i = 0; i < ITEMS / THREADS; i++) {
        const int it = threadIdx.x + i * THREADS;
        const int cc = it % CCB, gq = it / CCB;
        fa::half8 kh8 = {}, vh8 = {};
        if (cc < cn) {
            const uint8_t* r = fa::kv_row_at(k, c0 + cc);
            const int8_t* kc = (const int8_t*)r + (int64_t)k.kvh * 2 * HD + gq * 8;
            const float* sc = (const float*)(r + (int64_t)k.nkv * 2 * HD) + k.kvh * 2 * (HD / 32);
            const float ks = sc[gq / 4], vs = sc[HD / 32 + gq / 4];
            const uint2 k8 = *reinterpret_cast<const uint2*>(kc);
            const uint2 v8 = *reinterpret_cast<const uint2*>(kc + HD);
            const int8_t* kb = (const int8_t*)&k8;
            const int8_t* vb = (const int8_t*)&v8;
#pragma unroll
            for (int j = 0; j < 8; j++) kh8[j] = (_Float16)((float)kb[j] * ks), vh8[j] = (_Float16)((float)vb[j] * vs);
        }
        *reinterpret_cast<fa::half8*>(&Ks[cc * LQ + gq * 8]) = kh8;
#pragma unroll
        for (int j = 0; j < 8; j++) Vt[(gq * 8 + j) * VS + cc] = vh8[j];
    }
}

template <int HD, int LQ>
__device__ __forceinline__ fa::float8 scores_ls(const fw::State<HD>& s, const _Float16* Ks, int sub, int lane) {
    const int r16 = lane & 15, kh = (lane >> 4) * 8;
    fa::float8 v = {};
#pragma unroll
    for (int p = 0; p < fa::SCORE_WAVES; p++) {
        fa::float8 sv = {};
#pragma unroll
        for (int k2 = 0; k2 < HD / 16 / fa::SCORE_WAVES; k2++) {
            const int i = p * (HD / 16 / fa::SCORE_WAVES) + k2;
            const fa::half8 kb = *reinterpret_cast<const fa::half8*>(&Ks[(sub * 16 + r16) * LQ + 16 * i + kh]);
            sv = tona::gpu::wmma_f16_w32(kb, s.qa[i], sv);
        }
#pragma unroll
        for (int e = 0; e < 8; e++) v[e] += sv[e];
    }
    return v;
}

template <int HD, int VS>
__device__ __forceinline__ void accumulate_ls(fw::State<HD>& s, const _Float16* Vt, int sub, fa::half8 pb, float al,
                                              int lane) {
    const int r16 = lane & 15, kh = (lane >> 4) * 8;
    if (__any(al != 1.0f)) {
#pragma unroll
        for (int d = 0; d < HD / 16; d++)
#pragma unroll
            for (int e = 0; e < 8; e++) s.acc[d][e] *= al;
    }
#pragma unroll
    for (int d = 0; d < HD / 16; d++) {
        const fa::half8 va = *reinterpret_cast<const fa::half8*>(&Vt[(d * 16 + r16) * VS + sub * 16 + kh]);
        s.acc[d] = tona::gpu::wmma_f16_w32(va, pb, s.acc[d]);
    }
}

template <int LQ, int VS, int HD, int G, int W, int CCB>
__global__ void __launch_bounds__(W * 32) k_stride(FattnPrefillArgs a) {
    constexpr int TT = 16 / G, THREADS = W * 32;
    __shared__ __attribute__((aligned(16))) _Float16 sm[Lay<HD, CCB, LQ, VS>::BYTES / 2];
    _Float16* const Ks = sm;
    _Float16* const Vt = sm + CCB * LQ;
    const int ntile = (a.n_tokens + TT * W - 1) / (TT * W);
    const int tile = ntile - 1 - blockIdx.x / a.nkv, kvh = blockIdx.x % a.nkv, tb = tile * TT * W;
    const int lane = threadIdx.x % 32, w = threadIdx.x / 32, r16 = lane & 15, kh = (lane >> 4) * 8;
    const int t0 = tb + w * TT, tok = t0 + r16 / G;
    const bool row_ok = tok < a.n_tokens;
    fw::State<HD> s;
    fw::load_q<HD>(s, row_ok ? a.q + ((int64_t)tok * a.nh + kvh * G + r16 % G) * HD : nullptr, a.scale, lane);
    const int64_t n_keys = a.pos0 + std::min(tb + TT * W, a.n_tokens);
    const int64_t wave_last = t0 < a.n_tokens ? a.pos0 + std::min(t0 + TT, a.n_tokens) - 1 : -1;
    const int64_t row_pos = a.pos0 + tok;
    const fa::KvHead kv{a.kv, a.row, a.nkv, kvh, a.kv_cold, a.kv_hot};
    for (int64_t c0 = 0; c0 < n_keys; c0 += CCB) {
        const int cn = (int)std::min<int64_t>(CCB, n_keys - c0);
        lds_sync();
        stage_ls<HD, CCB, THREADS, LQ, VS>(kv, Ks, Vt, c0, cn);
        lds_sync();
#pragma unroll
        for (int sub = 0; sub < CCB / 16; sub++) {
            const int64_t cb = c0 + sub * 16;
            if (cb >= c0 + cn || cb > wave_last) continue;
            const int valid = row_ok ? (int)std::min<int64_t>(std::max<int64_t>(row_pos - cb + 1, 0), 16) : 0;
            float m = s.m, l = s.l, al;
            const fa::half8 pb = fw::softmax(scores_ls<HD, LQ>(s, Ks, sub, lane), valid, m, l, al, lane);
            s.m = m, s.l = l;
            accumulate_ls<HD, VS>(s, Vt, sub, pb, al, lane);
        }
    }
    if (!row_ok) return;
    const int64_t base = ((int64_t)tok * a.nh + kvh * G + r16 % G) * HD;
#pragma unroll
    for (int d = 0; d < HD / 16; d++)
#pragma unroll
        for (int e = 0; e < 8; e++) {
            const int64_t i = base + 16 * d + tona::gpu::wmma_row(kh, e);
            const float ov = s.acc[d][e] / s.l;
            a.o[i] = (_Float16)(a.gate ? ov * sigm(a.gate[i]) : ov);
        }
}

template <int LQ, int VS>
void run(const FattnPrefillArgs& a) {
    constexpr int HD = 256, G = 8, W = 16, CCB = 32, TT = 16 / G;
    k_stride<LQ, VS, HD, G, W, CCB><<<(a.n_tokens + TT * W - 1) / (TT * W) * a.nkv, W * 32>>>(a);
}

using Fn = void (*)(const FattnPrefillArgs&);

double median_ms(Fn f, const FattnPrefillArgs& a, int reps) {
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0)), CK(hipEventCreate(&e1));
    std::vector<float> ms;
    for (int r = 0; r <= reps; r++) {
        CK(hipEventRecord(e0));
        f(a);
        CK(hipEventRecord(e1)), CK(hipEventSynchronize(e1));
        float t = 0;
        CK(hipEventElapsedTime(&t, e0, e1));
        if (r > 0) ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
}

struct Variant {
    int lq, vs;
    Fn f;
};

}  // namespace
}  // namespace tona::gpu

int main(int argc, char** argv) {
    using namespace tona::gpu;
    const int reps = argc > 1 ? std::atoi(argv[1]) : 5;
    constexpr int HD = 256, NH = 16, NKV = 2;
    struct Shape {
        const char* name;
        int64_t pos0;
        int tokens;
    };
    const Shape shapes[] = {{"32K, one call from 0", 0, 32768}, {"128K, last 4096 tokens", 131072 - 4096, 4096}};
    // the kernel's strides first (K 264 halves = 132 dwords, V^T 40 halves = 20 dwords)
    const Variant variants[] = {{264, 40, run<264, 40>}, {264, 88, run<264, 88>}, {280, 88, run<280, 88>}};
    for (const auto& sh : shapes) {
        const int64_t keys_total = sh.pos0 + sh.tokens;
        const size_t row = (size_t)NKV * 2 * HD + (size_t)NKV * 2 * (HD / 32) * 4;
        std::vector<uint8_t> kvh(row * keys_total);
        uint32_t x = 12345;
        for (auto& b : kvh) x = x * 1664525u + 1013904223u, b = (uint8_t)(x >> 24);
        for (int64_t p = 0; p < keys_total; p++) {
            float* sc = reinterpret_cast<float*>(&kvh[p * row + (size_t)NKV * 2 * HD]);
            for (int j = 0; j < NKV * 2 * (HD / 32); j++) sc[j] = 0.01f;
        }
        std::vector<float> qh((size_t)sh.tokens * NH * HD);
        for (auto& v : qh) x = x * 1664525u + 1013904223u, v = ((x >> 8) & 0xffff) / 65536.0f - 0.5f;
        uint8_t* dkv;
        float* dq;
        _Float16* dout;
        CK(hipMalloc(&dkv, kvh.size())), CK(hipMalloc(&dq, qh.size() * 4)), CK(hipMalloc(&dout, qh.size() * 2));
        CK(hipMemcpy(dkv, kvh.data(), kvh.size(), hipMemcpyHostToDevice));
        CK(hipMemcpy(dq, qh.data(), qh.size() * 4, hipMemcpyHostToDevice));
        FattnPrefillArgs a{dq, dkv, (int64_t)row, nullptr, dout, sh.pos0, sh.tokens, NH, NKV, HD, 1.0f / 16.0f};
        const double pairs = (double)sh.tokens * sh.pos0 + (double)sh.tokens * (sh.tokens + 1) / 2;
        const double flop = 4.0 * HD * NH * pairs;
        std::printf("== %s: %d tokens at pos0 %lld, %.1f TFLOP\n", sh.name, sh.tokens, (long long)sh.pos0, flop / 1e12);
        std::vector<_Float16> ref(qh.size()), got(qh.size());
        bool first = true;
        for (const auto& v : variants) {
            CK(hipMemset(dout, 0xff, qh.size() * 2));
            v.f(a);
            CK(hipDeviceSynchronize());
            std::vector<_Float16>& dst = first ? ref : got;
            CK(hipMemcpy(dst.data(), dout, qh.size() * 2, hipMemcpyDeviceToHost));
            const bool same = first || std::memcmp(ref.data(), got.data(), qh.size() * 2) == 0;
            const double ms = median_ms(v.f, a, reps);
            std::printf(
                "K stride %3d halves (%3d dwords), V^T stride %3d halves (%3d dwords): %9.2f ms %7.2f TFLOPS, bits "
                "%s\n",
                v.lq, v.lq / 2, v.vs, v.vs / 2, ms, flop / ms / 1e9,
                first  ? "reference"
                : same ? "identical"
                       : "DIFFER");
            std::fflush(stdout);
            first = false;
        }
        CK(hipFree(dkv)), CK(hipFree(dq)), CK(hipFree(dout));
    }
    return 0;
}
