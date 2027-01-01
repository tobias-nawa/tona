// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inkling attention for wide passes on tensor cores (FlashAttention-2 style, mma.sync m16n8k16, F16 in, F32 out):
// a block takes the query heads that share one KV head (up to 4) and 32 consecutive queries and walks the keys in tiles
// of 32; the K and V tiles are loaded once for all the heads. The rank-16 relative bias
// is a second small GEMM per tile: R (64 x 16) times the bias rows of the 96 distances the tile spans gives a
// Toeplitz band, from which every score reads its distance. The sink is the start of the online softmax (maximum 0,
// sum 1: a key of logit 0 without a value). The result of a token may differ from the narrow kernel in the last bits
// (F16 products, other summation order); the narrow passes (up to 8 tokens) keep their own kernel and stay
// bit-identical.
#pragma once
#include <stdexcept>

#include "backends/cuda/kernels/inkling/ik_attn.h"
#include "backends/cuda/kernels/inkling/ik_attn_tc_check.h"
#include "backends/cuda/kernels/nh_fattn_128.h"
#include "base/env.h"

namespace tona::cuda {

constexpr int kIkTcQ = 32;       // queries per block and head
constexpr int kIkTcKeys = 32;    // keys per tile
constexpr int kIkTcBand = 64;    // distances a tile spans: kIkTcQ + kIkTcKeys
constexpr int kIkTcStride = 49;  // floats per row of the bias band of a warp (odd: fewer bank conflicts)

// Two warps (16 queries each) per head of the group; the tile rows of Q and R are numbered warp * 16 + row.
// Q is staged over kv and band (unused until the loop) and then lives in registers: 100 KiB of shared memory per SM
// hold only two blocks of the full layout.
template <int HG>
struct IkTcSmem {
    __half k[kIkTcKeys * 128], v[kIkTcKeys * 128];
    float band[2 * HG][16 * kIkTcStride];
    __half rb[kIkTcBand * 16], r[HG * kIkTcQ * 16];
    __host__ __device__ __half* q() { return k; }
};
static_assert(2 * sizeof(IkTcSmem<4>::k) + sizeof(IkTcSmem<4>::band) >= 4 * kIkTcQ * 128 * sizeof(__half));

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// Q (scaled by 1/sqrt(hd) * log2 e) and R as F16 tiles; rows past the call stay zero
template <int HG>
__device__ inline void ik_tc_load_q(const IkAttnArgs& a, int q_base, int h0, IkTcSmem<HG>& s) {
    constexpr float kScaleLog2 = 0.08838834764831845f * 1.4426950408889634f;
    for (int idx = threadIdx.x; idx < HG * kIkTcQ * 16; idx += blockDim.x) {
        const int r = idx >> 4, c8 = (idx & 15) << 3, qi = q_base + (r % kIkTcQ), h = h0 + r / kIkTcQ;
        uint4 v{0, 0, 0, 0};
        if (qi < a.n_tok) {
            const float* qp = a.q + ((int64_t)qi * a.n_head + h) * 128 + c8;
            const float4 f0 = reinterpret_cast<const float4*>(qp)[0], f1 = reinterpret_cast<const float4*>(qp)[1];
            v.x = kern::tc_pack_h2(f0.x * kScaleLog2, f0.y * kScaleLog2);
            v.y = kern::tc_pack_h2(f0.z * kScaleLog2, f0.w * kScaleLog2);
            v.z = kern::tc_pack_h2(f1.x * kScaleLog2, f1.y * kScaleLog2);
            v.w = kern::tc_pack_h2(f1.z * kScaleLog2, f1.w * kScaleLog2);
        }
        *reinterpret_cast<uint4*>(&s.q()[kern::tc_swz128(r, c8)]) = v;
    }
    for (int idx = threadIdx.x; idx < HG * kIkTcQ * 16; idx += blockDim.x) {
        const int r = idx >> 4, qi = q_base + (r % kIkTcQ), h = h0 + r / kIkTcQ;
        s.r[idx] = qi < a.n_tok ? __float2half(a.r[((int64_t)qi * a.n_head + h) * 16 + (idx & 15)]) : __half(0);
    }
}

// The keys [kv_base, kv_base + cnt) of the head kvh from the (ring) cache into a swizzled tile, asynchronously; rows
// past cnt are zero (a copy of 0 bytes)
__device__ inline void ik_tc_load_kv(const IkAttnArgs& a, const uint16_t* cache, int64_t kv_base, int cnt, int kvh,
                                     __half* tile) {
    for (int idx = threadIdx.x; idx < kIkTcKeys * 16; idx += blockDim.x) {
        const int r = idx >> 4, c8 = (idx & 15) << 3;
        const uint16_t* src = cache + (r < cnt ? (ik_slot(a, kv_base + r) * a.n_head_kv + kvh) * 128 + c8 : 0);
        const uint32_t dst = kern::tc_smem_u32(&tile[kern::tc_swz128(r, c8)]);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(r < cnt ? 16 : 0));
    }
    asm volatile("cp.async.commit_group;\n");
}

// The same tile from the int8 cache (kv_int8.h). Layout reasoning: the tile is read by ldmatrix, which expects row r of
// the 128 dims at tc_swz128(r, c8) = r * 128 + (c8 ^ ((r & 7) * 8)): the 16 byte chunk c8 / 8 of a row moves to chunk
// (c8 / 8) ^ (r & 7), so that the eight rows of an ldmatrix phase fall into eight different bank groups. The F16 loader
// writes every chunk there with cp.async. This loader fills the same chunk, eight consecutive dims of one key, from
// int8 values that are dequantized to F16 first, and uses the same function for the address, so the two caches give
// byte-identical tiles; the order of the 8 values inside the chunk is the order of the dims (ik_kv8_load4 at c8 and
// c8 + 4). test_cuda_ik_tile checks this with a distinct value for every key and dim.
// A tile from the int8 cache in two steps, so a kernel can issue the loads of the next tile before the products of the
// current one and convert and store them after: fetch keeps the raw words (4 dims and their scale, two per 8 dims) of
// the chunks this thread owns in registers, store dequantizes them to F16 and writes them to the swizzled place. The
// values and the arithmetic are those of one step, so the tile is byte-identical. A plain store, not cp.async: the
// wait and the barrier after it make the tile visible the same way.
template <int Threads>
struct IkRawTile {
    static constexpr int kIters = (kIkTcKeys * 16 + Threads - 1) / Threads;
    IkKv8x4 lo[kIters], hi[kIters];
};

template <class Fm, int Threads>
__device__ inline void ik_tc_fetch_kv8(const IkAttnArgs& a, bool is_v, int64_t kv_base, int cnt, int kvh,
                                       IkRawTile<Threads>& raw) {
    const tona::kv8::RowShape shape{a.n_head_kv, a.head_dim};
#pragma unroll
    for (int it = 0; it < IkRawTile<Threads>::kIters; ++it) {
        const int idx = threadIdx.x + it * Threads, r = idx >> 4, c8 = (idx & 15) << 3;
        raw.lo[it] = {0u, 0.0f};
        raw.hi[it] = {0u, 0.0f};
        if (idx < kIkTcKeys * 16 && r < cnt) {
            const uint8_t* row = a.kv8 + (kv_base + r) * tona::kv8::row_bytes(a.n_head_kv, a.head_dim, ik_fmt<Fm>());
            raw.lo[it] = ik_kv8_load4<Fm>(row, shape, kvh, is_v, c8);
            raw.hi[it] = ik_kv8_load4<Fm>(row, shape, kvh, is_v, c8 + 4);
        }
    }
}

template <int Threads>
__device__ inline void ik_tc_store_kv8(const IkRawTile<Threads>& raw, int cnt, __half* tile) {
#pragma unroll
    for (int it = 0; it < IkRawTile<Threads>::kIters; ++it) {
        const int idx = threadIdx.x + it * Threads, r = idx >> 4, c8 = (idx & 15) << 3;
        if (idx >= kIkTcKeys * 16) continue;
        uint4 out = make_uint4(0u, 0u, 0u, 0u);
        if (r < cnt) {
            const float4 f0 = ik_kv8_float4(raw.lo[it]), f1 = ik_kv8_float4(raw.hi[it]);
            __half2 h[4] = {__floats2half2_rn(f0.x, f0.y), __floats2half2_rn(f0.z, f0.w), __floats2half2_rn(f1.x, f1.y),
                            __floats2half2_rn(f1.z, f1.w)};
            out = *reinterpret_cast<const uint4*>(h);
        }
        *reinterpret_cast<uint4*>(&tile[kern::tc_swz128(r, c8)]) = out;
    }
}

// Both steps in one, for any number of threads (the first K tile of a block, and the tile test)
template <class Fm>
__device__ inline void ik_tc_load_kv8(const IkAttnArgs& a, bool is_v, int64_t kv_base, int cnt, int kvh, __half* tile) {
    const tona::kv8::RowShape shape{a.n_head_kv, a.head_dim};
    for (int idx = threadIdx.x; idx < kIkTcKeys * 16; idx += blockDim.x) {
        const int r = idx >> 4, c8 = (idx & 15) << 3;
        uint4 out = make_uint4(0u, 0u, 0u, 0u);
        if (r < cnt) {
            const uint8_t* row = a.kv8 + (kv_base + r) * tona::kv8::row_bytes(a.n_head_kv, a.head_dim, ik_fmt<Fm>());
            const float4 f0 = ik_kv8_float4(ik_kv8_load4<Fm>(row, shape, kvh, is_v, c8));
            const float4 f1 = ik_kv8_float4(ik_kv8_load4<Fm>(row, shape, kvh, is_v, c8 + 4));
            __half2 h[4] = {__floats2half2_rn(f0.x, f0.y), __floats2half2_rn(f0.z, f0.w), __floats2half2_rn(f1.x, f1.y),
                            __floats2half2_rn(f1.z, f1.w)};
            out = *reinterpret_cast<const uint4*>(h);
        }
        *reinterpret_cast<uint4*>(&tile[kern::tc_swz128(r, c8)]) = out;
    }
}

// K (is_v false) or V of the keys of a tile from whichever cache the call has
template <class Fm>
__device__ inline void ik_tc_load_tile(const IkAttnArgs& a, bool is_v, int64_t kv_base, int cnt, int kvh,
                                       __half* tile) {
    if (a.kv8) {
        ik_tc_load_kv8<Fm>(a, is_v, kv_base, cnt, kvh, tile);
        asm volatile("cp.async.commit_group;\n");  // an empty group, so the waits below stay as they are
    } else {
        ik_tc_load_kv(a, is_v ? a.vc : a.kc, kv_base, cnt, kvh, tile);
    }
}

__device__ inline void ik_tc_wait_loads() { asm volatile("cp.async.wait_all;\n"); }

// Bias rows of the distances base_d - 31 + j, j < 64, as F16 (zero past the extent and below 0: masked anyway)
__device__ inline void ik_tc_load_rb(const IkAttnArgs& a, int64_t base_d, __half* rb) {
    for (int idx = threadIdx.x; idx < kIkTcBand * 4; idx += blockDim.x) {
        const int j = idx >> 2, i4 = (idx & 3) << 2;
        const int64_t dist = base_d - 31 + j;
        float4 f{0, 0, 0, 0};
        if (dist >= 0 && dist < a.extent) f = *reinterpret_cast<const float4*>(a.rel_bias + dist * 16 + i4);
        *reinterpret_cast<uint2*>(&rb[j * 16 + i4]) =
            make_uint2(kern::tc_pack_h2(f.x, f.y), kern::tc_pack_h2(f.z, f.w));
    }
}

// The bias band of a warp: rows = its 16 queries, columns = the 48 distances from base_d - 31 + 16 * (warp & 1)
__device__ inline void ik_tc_band(const uint32_t (&ra)[4], const __half* rb, float* band, int qhalf, int lane) {
    const int gid = lane >> 2, tid = lane & 3;
#pragma unroll
    for (int nt = 0; nt < 6; ++nt) {
        uint32_t bf[2];
        kern::tc_ldm_x2(bf, kern::tc_smem_u32(&rb[(qhalf * 16 + nt * 8 + (lane & 7)) * 16 + (((lane >> 3) & 1) << 3)]));
        float c[4] = {0, 0, 0, 0};
        kern::tc_mma_m16n8k16(c, ra, bf);
        const int col = nt * 8 + tid * 2;
        band[gid * kIkTcStride + col] = c[0];
        band[gid * kIkTcStride + col + 1] = c[1];
        band[(gid + 8) * kIkTcStride + col] = c[2];
        band[(gid + 8) * kIkTcStride + col + 1] = c[3];
    }
    __syncwarp();
}

// S = Q K^T of one warp (16 queries x 32 keys), Q from registers
__device__ inline void ik_tc_qk(const uint32_t (&qf)[8][4], const __half* s_k, int lane, float (&sc)[4][4]) {
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            uint32_t bf[2];
            kern::tc_ldm_x2(
                bf, kern::tc_smem_u32(&s_k[kern::tc_swz128(nt * 8 + (lane & 7), k * 16 + (((lane >> 3) & 1) << 3))]));
            kern::tc_mma_m16n8k16(sc[nt], qf[k], bf);
        }
}

struct IkTcRows {
    int64_t qp[2];  // position of the two query rows of this lane
    float sink[2];  // sink * log2 e
};

// Scores (log2 domain) plus bias, minus sink, with causal and window mask
__device__ inline void ik_tc_scores(const IkAttnArgs& a, const float* band, const IkTcRows& rw, int64_t kv_base,
                                    int lane, float (&sc)[4][4]) {
    const int gid = lane >> 2, tid = lane & 3;
    constexpr float kLog2e = 1.4426950408889634f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int r = gid + ((e >> 1) << 3), c = nt * 8 + tid * 2 + (e & 1);
            const int64_t kp = kv_base + c, qp = rw.qp[e >> 1];
            const bool dead = kp > qp || (a.window && kp < qp - a.window + 1);
            sc[nt][e] = dead ? -INFINITY : sc[nt][e] + band[r * kIkTcStride + (r - c + 31)] * kLog2e - rw.sink[e >> 1];
        }
}

template <int HG>
__device__ inline void ik_tc_store(const IkAttnArgs& a, int qi_base, int h, int gid, int tid, const float (&l_sum)[2],
                                   const float (&o)[16][4]) {
    for (int i = 0; i < 2; ++i) {
        const int qi = qi_base + gid + i * 8;
        if (qi >= a.n_tok) continue;
        const float inv = 1.0f / l_sum[i];
        const int64_t row = ((int64_t)qi * a.n_head + h) * 128;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int d = dt * 8 + tid * 2 + j;
                float res = o[dt][i * 2 + j] * inv;
                if (a.gate) res *= 1.0f / (1.0f + expf(-a.gate[row + d]));
                a.out[row + d] = res;
            }
    }
}

// Start the load of K (is_v false) or V of a tile: raw words into registers (int8 cache) or cp.async (F16 cache)
struct IkTileSpan {
    int64_t base;  // first key
    int cnt;       // keys in the tile
};

template <class Fm, int Threads>
__device__ inline void ik_tc_start_tile(const IkAttnArgs& a, bool is_v, IkTileSpan sp, int kvh, IkRawTile<Threads>& raw,
                                        __half* tile) {
    if (a.kv8 && a.kv8_ahead)
        ik_tc_fetch_kv8<Fm, Threads>(a, is_v, sp.base, sp.cnt, kvh, raw);
    else
        ik_tc_load_tile<Fm>(a, is_v, sp.base, sp.cnt, kvh, tile);
}

// Convert and store the tile fetched by ik_tc_start_tile (the F16 cache and the one-step loader have nothing to store)
template <int Threads>
__device__ inline void ik_tc_land_tile(const IkAttnArgs& a, const IkRawTile<Threads>& raw, int cnt, __half* tile) {
    if (a.kv8 && a.kv8_ahead) ik_tc_store_kv8<Threads>(raw, cnt, tile);
}

// Q of the warp's 16 queries and its bias rows from shared memory into registers
template <int HG>
__device__ inline void ik_tc_q_frags(IkTcSmem<HG>& s, int warp, int lane, uint32_t (&qf)[8][4], uint32_t (&ra)[4]) {
#pragma unroll
    for (int k = 0; k < 8; ++k)
        kern::tc_ldm_x4(
            qf[k], kern::tc_smem_u32(&s.q()[kern::tc_swz128(warp * 16 + (lane & 15), k * 16 + ((lane >> 4) << 3))]));
    kern::tc_ldm_x4(ra, kern::tc_smem_u32(&s.r[(warp * 16 + (lane & 15)) * 16 + ((lane >> 4) << 3)]));
}

template <int HG, class Fm>
static __global__ void __launch_bounds__(64 * HG, 2) k_ik_attn_tc(IkAttnArgs a) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    IkTcSmem<HG>& s = *reinterpret_cast<IkTcSmem<HG>*>(smem_raw);
    const int kvh = blockIdx.x, q_base = blockIdx.y * kIkTcQ, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int qhalf = warp & 1, h = kvh * HG + (warp >> 1);
    const int gid = lane >> 2, tid = lane & 3;
    const int64_t pos0 = a.pos_dev ? *a.pos_dev : a.pos0;
    ik_tc_load_q<HG>(a, q_base, kvh * HG, s);
    __syncthreads();
    uint32_t ra[4], qf[8][4];
    ik_tc_q_frags<HG>(s, warp, lane, qf, ra);
    __syncthreads();  // Q is in registers: kv and band are free
    IkTcRows rw;
    const int qi_base = q_base + qhalf * 16;
    for (int i = 0; i < 2; ++i) {
        const int qi = qi_base + gid + i * 8;
        rw.qp[i] = pos0 + qi;
        rw.sink[i] = qi < a.n_tok ? a.sink[(int64_t)qi * a.n_head + h] * 1.4426950408889634f : 0.0f;
    }
    float o[16][4] = {};
    float m_max[2] = {0.0f, 0.0f}, l_sum[2] = {1.0f, 1.0f};  // the sink: logit 0, weight 1, no value
    const int64_t lo_q = pos0 + q_base, hi_q = pos0 + min(a.n_tok, q_base + kIkTcQ) - 1;
    const int64_t kv_start = a.window ? (lo_q - a.window + 1 > 0 ? lo_q - a.window + 1 : 0) : 0, kv_end = hi_q + 1;
    const int64_t n_tiles = (kv_end - kv_start + kIkTcKeys - 1) / kIkTcKeys;
    // K and V of a tile are fetched while the other half of the previous tile computes: K (next) during PV, V during
    // QK. The F16 cache goes through cp.async. The int8 cache is dequantized on the way, so its raw words are loaded
    // into registers before the products and converted and stored after them: the load latency hides behind the
    // products (the same values and arithmetic as one step, byte-identical tiles).
    constexpr int kThreads = 64 * HG;
    IkRawTile<kThreads> raw;
    const auto first_cnt = (int)(kv_end - kv_start < kIkTcKeys ? kv_end - kv_start : kIkTcKeys);
    ik_tc_load_rb(a, lo_q - kv_start, s.rb);
    ik_tc_load_tile<Fm>(a, false, kv_start, first_cnt, kvh, s.k);
    for (int64_t t = 0; t < n_tiles; ++t) {
        const int64_t kv_base = kv_start + t * kIkTcKeys;
        const int cnt = (int)(kv_end - kv_base < kIkTcKeys ? kv_end - kv_base : kIkTcKeys);
        ik_tc_wait_loads();
        __syncthreads();  // K and the bias rows of this tile are in; every warp is done with the previous PV
        ik_tc_start_tile<Fm, kThreads>(a, true, {kv_base, cnt}, kvh, raw, s.v);
        float sc[4][4];
        ik_tc_qk(qf, s.k, lane, sc);
        ik_tc_band(ra, s.rb, s.band[warp], qhalf, lane);
        ik_tc_scores(a, s.band[warp], rw, kv_base, lane, sc);
        ik_tc_land_tile<kThreads>(a, raw, cnt, s.v);
        ik_tc_wait_loads();
        __syncthreads();  // V is in; every warp is done with K and the bias rows
        const bool more = t + 1 < n_tiles;
        const int64_t nb = kv_base + kIkTcKeys;
        const int ncnt = (int)(kv_end - nb < kIkTcKeys ? kv_end - nb : kIkTcKeys);
        if (more) {
            ik_tc_start_tile<Fm, kThreads>(a, false, {nb, ncnt}, kvh, raw, s.k);
            ik_tc_load_rb(a, lo_q - nb, s.rb);
        }
        uint32_t p_frag[2][4];
        kern::tc_softmax_pack_128(sc, m_max, l_sum, o, p_frag);
        kern::tc_pv_gemm_128(p_frag, s.v, lane, o);
        if (more) ik_tc_land_tile<kThreads>(a, raw, ncnt, s.k);
    }
    ik_tc_store<HG>(a, qi_base, h, gid, tid, l_sum, o);
}

#else

template <int HG, class Fm>
static __global__ void k_ik_attn_tc(IkAttnArgs) {}

#endif

template <int HG, class Fm>
inline void launch_ik_attention_tc_group(const IkAttnArgs& a, cudaStream_t s) {
    constexpr size_t kBytes = sizeof(IkTcSmem<HG>);
    static const cudaError_t opted =
        cudaFuncSetAttribute(k_ik_attn_tc<HG, Fm>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kBytes);
    if (opted != cudaSuccess) throw std::runtime_error("IkForward: attention shared memory opt-in");
    k_ik_attn_tc<HG, Fm><<<dim3(a.n_head_kv, (a.n_tok + kIkTcQ - 1) / kIkTcQ), 64 * HG, kBytes, s>>>(a);
}

// Wide passes: head dim 128 and rel 16 (the model's), query heads per KV head 1 to 4, no split buffers. Fused
// quantization is not offered.
inline bool ik_attention_tc_supported(const IkAttnArgs& a) {
    return ik_attention_tc_shape_ok(a.n_head, a.n_head_kv, a.head_dim, a.rel);
}

template <class Fm>
inline void launch_ik_attention_tc_fmt(const IkAttnArgs& a, cudaStream_t s) {
    switch (a.n_head / a.n_head_kv) {
        case 1:
            launch_ik_attention_tc_group<1, Fm>(a, s);
            break;
        case 2:
            launch_ik_attention_tc_group<2, Fm>(a, s);
            break;
        case 3:
            launch_ik_attention_tc_group<3, Fm>(a, s);
            break;
        default:
            launch_ik_attention_tc_group<4, Fm>(a, s);
            break;
    }
}

// TONA_IK_AHEAD=0 turns the registers-ahead loading of the int8 tiles off (test switch for the speed pair)
inline void launch_ik_attention_tc(IkAttnArgs a, cudaStream_t s) {
    static const bool ahead = tona::env::integer("TONA_IK_AHEAD", 1) != 0;
    a.kv8_ahead = ahead;
    if (ik_inkling_kv_kind(a.kv8 != nullptr, a.kv8_fmt) == IkKvKind::i4)
        launch_ik_attention_tc_fmt<IkFmtI4>(a, s);
    else
        launch_ik_attention_tc_fmt<IkFmtI8>(a, s);
}

}  // namespace tona::cuda
