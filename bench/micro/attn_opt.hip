// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Prefill attention (k_fattn_prefill_wave, hd 256, 16 heads over 2 KV heads) with the first NPRE V^T fragments of a
// step read from the LDS before the softmax, so that their latency hides behind the exp chain. NPRE 0 is the kernel as
// it is. Times each NPRE at two shapes and compares the output bits with NPRE 0. Usage: attn_opt [reps]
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

template <int HD, int CCB, int NPRE>
__device__ __forceinline__ void accumulate_pre(fw::State<HD>& s, const _Float16* Vt, int sub, fa::half8 pb, float al,
                                               const fa::half8 (&pre)[NPRE > 0 ? NPRE : 1]) {
    using G = fw::Geo<HD, CCB>;
    const int lane = threadIdx.x & 31, r16 = lane & 15, kh = (lane >> 4) * 8;
    if (__any(al != 1.0f)) {
#pragma unroll
        for (int d = 0; d < HD / 16; d++)
#pragma unroll
            for (int e = 0; e < 8; e++) s.acc[d][e] *= al;
    }
#pragma unroll
    for (int d = 0; d < HD / 16; d++) {
        const fa::half8 va = d < NPRE
                                 ? pre[d < NPRE ? d : 0]
                                 : *reinterpret_cast<const fa::half8*>(&Vt[(d * 16 + r16) * G::VS + sub * 16 + kh]);
        s.acc[d] = tona::gpu::wmma_f16_w32(va, pb, s.acc[d]);
    }
}

template <int NPRE, int HD, int G, int W, int CCB>
__global__ void __launch_bounds__(W * 32) k_opt(FattnPrefillArgs a) {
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
        fw::stage<HD, CCB, THREADS>(kv, Ks, Vt, c0, cn);
        lds_sync();
#pragma unroll
        for (int sub = 0; sub < CCB / 16; sub++) {
            const int64_t cb = c0 + sub * 16;
            if (cb >= c0 + cn || cb > wave_last) continue;
            const int valid = row_ok ? (int)std::min<int64_t>(std::max<int64_t>(row_pos - cb + 1, 0), 16) : 0;
            float m = s.m, l = s.l, al;
            const fa::float8 sc = fw::scores<HD, CCB>(s, Ks, sub, lane);
            fa::half8 pre[NPRE > 0 ? NPRE : 1];
#pragma unroll
            for (int d = 0; d < NPRE; d++)
                pre[d] = *reinterpret_cast<const fa::half8*>(&Vt[(d * 16 + (lane & 15)) * Geo::VS + sub * 16 + kh]);
            if (NPRE > 0) __builtin_amdgcn_sched_barrier(0);
            const fa::half8 pb = fw::softmax(sc, valid, m, l, al, lane);
            s.m = m, s.l = l;
            accumulate_pre<HD, CCB, NPRE>(s, Vt, sub, pb, al, pre);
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

template <int NPRE>
void run(const FattnPrefillArgs& a) {
    constexpr int HD = 256, G = 8, W = 16, CCB = 32, TT = 16 / G;
    k_opt<NPRE, HD, G, W, CCB><<<(a.n_tokens + TT * W - 1) / (TT * W) * a.nkv, W * 32>>>(a);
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
    const std::pair<int, Fn> variants[] = {{0, run<0>}, {2, run<2>}, {4, run<4>}, {8, run<8>}};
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
        for (const auto& [npre, f] : variants) {
            CK(hipMemset(dout, 0xff, qh.size() * 2));
            f(a);
            CK(hipDeviceSynchronize());
            std::vector<_Float16>& dst = npre == 0 ? ref : got;
            CK(hipMemcpy(dst.data(), dout, qh.size() * 2, hipMemcpyDeviceToHost));
            const bool same = npre == 0 || std::memcmp(ref.data(), got.data(), qh.size() * 2) == 0;
            const double ms = median_ms(f, a, reps);
            std::printf("V^T fragments read before the softmax %d: %9.2f ms %7.2f TFLOPS, bits %s\n", npre, ms,
                        flop / ms / 1e9,
                        npre == 0 ? "reference"
                        : same    ? "identical"
                                  : "DIFFER");
            std::fflush(stdout);
        }
        CK(hipFree(dkv)), CK(hipFree(dq)), CK(hipFree(dout));
    }
    return 0;
}
