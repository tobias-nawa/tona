// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Prefill attention (fattn_wave.h) alone, with parts left out, to find what limits it. Measurement tool: the variants
// give wrong results by design, only the time counts. ABL bits: 1 no softmax (scores go to P), 2 no K/V staging after
// the first chunk (barriers kept), 4 K and V^T operands from registers instead of the LDS, 8 no partial-sum adds of the
// score (one chain instead of 8), 32 every second K and V^T fragment from registers (half
// the LDS read bytes), 64 K operand from registers only, 128 V^T operand from registers only, 256 one V^T store per
// item. Usage: attn_ablate [reps]
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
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

template <int ABL, int HD, int CCB>
__device__ __forceinline__ fa::float8 abl_scores(const fw::State<HD>& s, const _Float16* Ks, int sub, int lane) {
    using G = fw::Geo<HD, CCB>;
    const int r16 = lane & 15, kh = (lane >> 4) * 8;
    fa::float8 v = {};
    constexpr int PARTS = (ABL & 8) ? 1 : fa::SCORE_WAVES;
    constexpr int STEPS = HD / 16 / PARTS;
#pragma unroll
    for (int p = 0; p < PARTS; p++) {
        fa::float8 sv = {};
#pragma unroll
        for (int k2 = 0; k2 < STEPS; k2++) {
            const int i = p * STEPS + k2;
            const fa::half8 kb = ((ABL & 4) || (ABL & 64) || ((ABL & 32) && (i & 1)))
                                     ? s.qa[(i + sub) % (HD / 16)]
                                     : *reinterpret_cast<const fa::half8*>(&Ks[(sub * 16 + r16) * G::LQ + 16 * i + kh]);
            sv = tona::gpu::wmma_f16_w32(kb, s.qa[i], sv);
        }
#pragma unroll
        for (int e = 0; e < 8; e++) v[e] += sv[e];
    }
    return v;
}

template <int ABL, int HD, int CCB>
__device__ __forceinline__ void abl_accumulate(fw::State<HD>& s, const _Float16* Vt, int sub, fa::half8 pb, float al,
                                               int lane) {
    using G = fw::Geo<HD, CCB>;
    const int r16 = lane & 15, kh = (lane >> 4) * 8;
    if (!(ABL & 1) && __any(al != 1.0f)) {
#pragma unroll
        for (int d = 0; d < HD / 16; d++)
#pragma unroll
            for (int e = 0; e < 8; e++) s.acc[d][e] *= al;
    }
#pragma unroll
    for (int d = 0; d < HD / 16; d++) {
        const fa::half8 va = ((ABL & 4) || (ABL & 128) || ((ABL & 32) && (d & 1)))
                                 ? s.qa[(d + sub) % (HD / 16)]
                                 : *reinterpret_cast<const fa::half8*>(&Vt[(d * 16 + r16) * G::VS + sub * 16 + kh]);
        s.acc[d] = tona::gpu::wmma_f16_w32(va, pb, s.acc[d]);
    }
}

// fw::stage with the V^T stores of an item reduced from eight 2-byte stores to one (ABL bit 256): the global loads and
// the conversion stay, only the transposed stores go
template <int HD, int CCB, int THREADS>
__device__ __forceinline__ void stage_one_vstore(const fa::KvHead k, _Float16* Ks, _Float16* Vt, int64_t c0, int cn) {
    using G = fw::Geo<HD, CCB>;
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
        *reinterpret_cast<fa::half8*>(&Ks[cc * G::LQ + gq * 8]) = kh8;
        _Float16 sum = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) sum += vh8[j];
        Vt[(gq * 8) * G::VS + cc] = sum;
    }
}

// The staging of one chunk for the variants: normal, one V^T store per item (bit 256), none after the first chunk (bit
// 2)
template <int ABL, int HD, int CCB, int THREADS>
__device__ __forceinline__ void stage_abl(const fa::KvHead k, _Float16* Ks, _Float16* Vt, int64_t c0, int cn) {
    if (ABL & 256)
        stage_one_vstore<HD, CCB, THREADS>(k, Ks, Vt, c0, cn);
    else if (!(ABL & 2) || c0 == 0)
        fw::stage<HD, CCB, THREADS>(k, Ks, Vt, c0, cn);
}

template <int ABL, int HD, int G, int W, int CCB>
__global__ void __launch_bounds__(W * 32) k_abl(FattnPrefillArgs a) {
    constexpr int TT = 16 / G, THREADS = W * 32;
    using Geo = fw::Geo<HD, CCB>;
    __shared__ __attribute__((aligned(16))) _Float16 sm[Geo::BYTES / 2];
    _Float16* const Ks = sm;
    _Float16* const Vt = sm + CCB * Geo::LQ;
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
        stage_abl<ABL, HD, CCB, THREADS>(kv, Ks, Vt, c0, cn);
        lds_sync();
#pragma unroll
        for (int sub = 0; sub < CCB / 16; sub++) {
            const int64_t cb = c0 + sub * 16;
            if (cb >= c0 + cn || cb > wave_last) continue;
            const int valid = row_ok ? (int)std::min<int64_t>(std::max<int64_t>(row_pos - cb + 1, 0), 16) : 0;
            float m = s.m, l = s.l, al = 1.0f;
            const fa::float8 v = abl_scores<ABL, HD, CCB>(s, Ks, sub, lane);
            fa::half8 pb;
            if (ABL & 1) {
#pragma unroll
                for (int e = 0; e < 8; e++) pb[e] = (_Float16)v[e];
            } else {
                pb = fw::softmax(v, valid, m, l, al, lane);
                s.m = m, s.l = l;
            }
            abl_accumulate<ABL, HD, CCB>(s, Vt, sub, pb, al, lane);
        }
    }
    if (!row_ok) return;
    const int64_t base = ((int64_t)tok * a.nh + kvh * G + r16 % G) * HD;
#pragma unroll
    for (int d = 0; d < HD / 16; d++)
#pragma unroll
        for (int e = 0; e < 8; e++)
            a.o[base + 16 * d + tona::gpu::wmma_row(kh, e)] = (_Float16)(s.acc[d][e] / (s.l + 1e-30f));
}

template <int ABL>
void run(const FattnPrefillArgs& a, hipStream_t st) {
    constexpr int HD = 256, G = 8, W = 16, CCB = 32, TT = 16 / G;
    k_abl<ABL, HD, G, W, CCB><<<(a.n_tokens + TT * W - 1) / (TT * W) * a.nkv, W * 32, 0, st>>>(a);
}

using Fn = void (*)(const FattnPrefillArgs&, hipStream_t);

double median_ms(Fn f, const FattnPrefillArgs& a, int reps) {
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0)), CK(hipEventCreate(&e1));
    std::vector<float> ms;
    for (int r = 0; r <= reps; r++) {
        CK(hipEventRecord(e0));
        f(a, nullptr);
        CK(hipEventRecord(e1)), CK(hipEventSynchronize(e1));
        float t = 0;
        CK(hipEventElapsedTime(&t, e0, e1));
        if (r > 0) ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
}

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
    const std::pair<const char*, Fn> variants[] = {
        {"full kernel (copy of k_fattn_prefill_wave)", run<0>},
        {"no softmax", run<1>},
        {"no staging after the first chunk", run<2>},
        {"operands from registers, no LDS reads", run<4>},
        {"no softmax, no staging (products + LDS reads)", run<3>},
        {"no softmax, no LDS reads (products, staging kept)", run<5>},
        {"no staging, no LDS reads", run<6>},
        {"products only: no softmax, no staging, no LDS reads", run<7>},
        {"products only, one score chain (no partial-sum adds)", run<15>},
        {"every second K and V^T fragment from registers (LDS read bytes halved)", run<32>},
        {"K operand from registers only (V^T from LDS)", run<64>},
        {"V^T operand from registers only (K from LDS)", run<128>},
        {"LDS bytes halved, no staging", run<34>},
        {"V^T stores: one per item instead of eight", run<256>},
        {"V^T stores: one per item, V^T operand from registers", run<384>},
    };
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
        // causal pairs: every token t attends to pos0 + t + 1 keys
        const double pairs = (double)sh.tokens * sh.pos0 + (double)sh.tokens * (sh.tokens + 1) / 2;
        const double flop = 4.0 * HD * NH * pairs;
        std::printf("== %s: %d tokens at pos0 %lld, %.1f TFLOP\n", sh.name, sh.tokens, (long long)sh.pos0, flop / 1e12);
        for (const auto& [name, f] : variants) {
            const double ms = median_ms(f, a, reps);
            std::printf("%-58s %9.2f ms %7.2f TFLOPS\n", name, ms, flop / ms / 1e9);
            std::fflush(stdout);
        }
        CK(hipFree(dkv)), CK(hipFree(dq)), CK(hipFree(dout));
    }
    return 0;
}
