// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#pragma once
// 2-token parallel block-union sparse FlashAttention on WMMA (HD = 256, G = nh / nkv <= 8, blk == 4, topk <= 2048):
// Packs two consecutive sparse tokens (t0, t1) into one 16-row WMMA tile (rows 0..g-1 = t0, rows 8..8+g-1 = t1).
// All 256 threads compute the exact ascending block union of t0 and t1 in LDS in ~0.3 us (binary search + prefix sum),
// then run a fully Gather::AHEAD-pipelined WMMA loop with zero serial merges and zero extra barriers.
// Device code only, included by prefill_attn.hip after attn_wmma2.h.
#include "backends/hip/kernels/attn_wmma2.h"

namespace tona::gpu {
namespace {
namespace fa2p {

using namespace fa;
using namespace fa2;

constexpr int MAX_UB = 1024;  // max union blocks of two topk <= 2048, blk == 4 tokens (512 + 512)

__device__ __forceinline__ int lower_bound_u16(const uint16_t* arr, int n, uint16_t key) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (arr[mid] < key)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

struct PairCells {
    const int32_t* c0;
    int nb0;
    const int32_t* c1;
    int nb1;
};

struct UnionMask {
    const uint8_t* umask;
    int c0, n_cells;
};

// Exclusive prefix sum of uniq1[0..nb1-1] across 16 waves of 32 (2 passes of 8 waves); writes total to ps[nb1]
__device__ __forceinline__ void prefix_sum_uniq1(const uint8_t* uniq1, int nb1, uint16_t* ps) {
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    __shared__ uint16_t wsum[16];
    for (int half = 0; half < 2; half++) {
        const int j = half * TPB + tid;
        int v = j < nb1 ? (int)uniq1[j] : 0;
#pragma unroll
        for (int off = 1; off < WAVE; off <<= 1) {
            const int up = __shfl_up(v, off, WAVE);
            if (lane >= off) v += up;
        }
        if (lane == WAVE - 1) wsum[half * 8 + w] = (uint16_t)v;
        if (j < nb1) ps[j] = (uint16_t)(v - (int)uniq1[j]);
    }
    lds_sync();
    if (tid == 0) {
        uint16_t acc = 0;
        for (int k = 0; k < 16; k++) {
            const uint16_t cur = wsum[k];
            wsum[k] = acc;
            acc += cur;
        }
        ps[nb1] = acc;
    }
    lds_sync();
    for (int half = 0; half < 2; half++) {
        const int j = half * TPB + tid;
        if (j < nb1) ps[j] += wsum[half * 8 + w];
    }
    lds_sync();
}

// 256-thread parallel exact ascending union of b0[0..n0-1] and b1[0..n1-1] (each <= 512 sorted uint16 block IDs).
// Scratch uses the KV LDS buffer (free before the attention loop); outputs ublk[0..U-1] and umask[0..U-1] (bit0=t0,
// bit1=t1). Returns U.
__device__ __forceinline__ int build_block_union(PairCells pc, void* scratch_kv, uint16_t* ublk, uint8_t* umask) {
    const int tid = threadIdx.x;
    uint16_t* b0 = reinterpret_cast<uint16_t*>(scratch_kv);  // 1024 B
    uint16_t* b1 = b0 + 512;                                 // 1024 B
    uint16_t* ps = b1 + 512;                                 // 1024 B (prefix sum of b1 \ b0, 513 entries)
    uint16_t* rank0 = ps + 516;                              // 1024 B
    uint16_t* lb1 = rank0 + 512;                             // 1024 B
    uint8_t* m0 = reinterpret_cast<uint8_t*>(lb1 + 512);     // 512 B
    uint8_t* uniq1 = m0 + 512;                               // 512 B

    for (int i = tid; i < pc.nb0; i += TPB) b0[i] = (uint16_t)(pc.c0[i * 4] >> 2);
    for (int i = tid; i < pc.nb1; i += TPB) b1[i] = (uint16_t)(pc.c1[i * 4] >> 2);
    lds_sync();

    for (int i = tid; i < pc.nb0; i += TPB) {
        const uint16_t key = b0[i];
        const int lb = lower_bound_u16(b1, pc.nb1, key);
        rank0[i] = (uint16_t)lb;
        m0[i] = (lb < pc.nb1 && b1[lb] == key) ? 3u : 1u;
    }
    for (int j = tid; j < pc.nb1; j += TPB) {
        const uint16_t key = b1[j];
        const int lb = lower_bound_u16(b0, pc.nb0, key);
        lb1[j] = (uint16_t)lb;
        uniq1[j] = (lb < pc.nb0 && b0[lb] == key) ? 0u : 1u;
    }
    lds_sync();
    prefix_sum_uniq1(uniq1, pc.nb1, ps);

    for (int i = tid; i < pc.nb0; i += TPB) {
        const int pos = i + (int)ps[rank0[i]];
        ublk[pos] = b0[i];
        umask[pos] = m0[i];
    }
    for (int j = tid; j < pc.nb1; j += TPB) {
        if (uniq1[j]) {
            const int pos = (int)lb1[j] + (int)ps[j];
            ublk[pos] = b1[j];
            umask[pos] = 2u;
        }
    }
    lds_sync();
    return pc.nb0 + (int)ps[pc.nb1];
}

__device__ __forceinline__ void load_q_pair(const FaCtx& c, const float* q, int nh, float scale, int t1,
                                            half8 (&qa)[4]) {
    const int d0 = (c.w >> 1) * 64;
    const bool hi = c.r16 >= 8;
    const int rh = hi ? c.r16 - 8 : c.r16;
    const int tok = hi ? t1 : c.t;
    const bool valid = rh < c.g && tok >= 0;
    const float* qr = valid ? q + ((int64_t)tok * nh + c.kvh * c.g + rh) * HD + d0 + c.kh : nullptr;
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) qa[i][j] = qr ? (_Float16)(qr[i * 16 + j] * scale) : (_Float16)0.0f;
}

__device__ __forceinline__ int union_cell(const uint16_t* ublk, int ci, int n_cells) {
    if (ci >= n_cells) return -1;
    return ((int)ublk[ci >> 2] << 2) | (ci & 3);
}

__device__ __forceinline__ fa2::Ids union_ids(const FaCtx& c, const uint16_t* ublk, int c0, int n_cells) {
    const int p2 = (c.tid & 15) * 2;
    return {union_cell(ublk, c0 + (c.tid & 31), n_cells), union_cell(ublk, c0 + p2, n_cells),
            union_cell(ublk, c0 + p2 + 1, n_cells)};
}

// Online softmax for 32 union cells starting at u.c0: row r < 8 checks bit 0 of umask, row r >= 8 checks bit 1
__device__ __forceinline__ void softmax_pair_blk(const FaCtx& c, const Lds& m, UnionMask u, float& mo, float& lo) {
    const int r = c.tid >> 4, cc = (c.tid & 15) * 2;
    const uint8_t bit = r < 8 ? 1u : 2u;
    const bool v0 = (u.c0 + cc < u.n_cells) && ((u.umask[(u.c0 + cc) >> 2] & bit) != 0);
    const bool v1 = (u.c0 + cc + 1 < u.n_cells) && ((u.umask[(u.c0 + cc + 1) >> 2] & bit) != 0);
    const float2 p0 = *reinterpret_cast<const float2*>(&m.part[0][r][cc]);
    const float2 p1 = *reinterpret_cast<const float2*>(&m.part[1][r][cc]);
    const float2 p2 = *reinterpret_cast<const float2*>(&m.part[2][r][cc]);
    const float2 p3 = *reinterpret_cast<const float2*>(&m.part[3][r][cc]);
    float s2[2] = {v0 ? p0.x + p1.x + p2.x + p3.x : -INFINITY, v1 ? p0.y + p1.y + p2.y + p3.y : -INFINITY};
    float mx = fmaxf(mo, fmaxf(s2[0], s2[1]));
    mx = fmaxf(mx, xor16<8>(mx));
    mx = fmaxf(mx, xor16<4>(mx));
    mx = fmaxf(mx, xor16<2>(mx));
    mx = fmaxf(mx, xor16<1>(mx));
    float l = 0;
#pragma unroll
    for (int q = 0; q < 2; q++) {
        const float e = s2[q] > -INFINITY ? __expf(s2[q] - mx) : 0.0f;
        l += e;
        m.ps[r * LV + cc + q] = (_Float16)e;
    }
    l += xor16<8>(l);
    l += xor16<4>(l);
    l += xor16<2>(l);
    l += xor16<1>(l);
    const float al = mo > -INFINITY ? __expf(mo - mx) : 0.0f;
    mo = mx, lo = lo * al + l;
    if ((c.tid & 15) == 0) m.arow[r] = al;
}

__device__ __forceinline__ void softmax_pair_tail(const FaCtx& c, const Lds& m, int tail0, int tail1, float& mo,
                                                  float& lo) {
    const int r = c.tid >> 4, cc = (c.tid & 15) * 2;
    const bool v0 = r < 8 ? (cc < tail0) : (cc >= tail0 && cc < tail0 + tail1);
    const bool v1 = r < 8 ? (cc + 1 < tail0) : (cc + 1 >= tail0 && cc + 1 < tail0 + tail1);
    const float2 p0 = *reinterpret_cast<const float2*>(&m.part[0][r][cc]);
    const float2 p1 = *reinterpret_cast<const float2*>(&m.part[1][r][cc]);
    const float2 p2 = *reinterpret_cast<const float2*>(&m.part[2][r][cc]);
    const float2 p3 = *reinterpret_cast<const float2*>(&m.part[3][r][cc]);
    float s2[2] = {v0 ? p0.x + p1.x + p2.x + p3.x : -INFINITY, v1 ? p0.y + p1.y + p2.y + p3.y : -INFINITY};
    float mx = fmaxf(mo, fmaxf(s2[0], s2[1]));
    mx = fmaxf(mx, xor16<8>(mx));
    mx = fmaxf(mx, xor16<4>(mx));
    mx = fmaxf(mx, xor16<2>(mx));
    mx = fmaxf(mx, xor16<1>(mx));
    float l = 0;
#pragma unroll
    for (int q = 0; q < 2; q++) {
        const float e = s2[q] > -INFINITY ? __expf(s2[q] - mx) : 0.0f;
        l += e;
        m.ps[r * LV + cc + q] = (_Float16)e;
    }
    l += xor16<8>(l);
    l += xor16<4>(l);
    l += xor16<2>(l);
    l += xor16<1>(l);
    const float al = mo > -INFINITY ? __expf(mo - mx) : 0.0f;
    mo = mx, lo = lo * al + l;
    if ((c.tid & 15) == 0) m.arow[r] = al;
}

__device__ __forceinline__ void step_pair_blk(const FaCtx& c, const Lds& m, Work& k, const fa2::Raw& w, UnionMask u) {
    stage_k(c, m.kvbuf, w);
    lds_sync();
    scores(c, m, k.qa);
    lds_sync();
    stage_v(c, m.kvbuf, w);
    softmax_pair_blk(c, m, u, k.mo, k.lo);
    lds_sync();
    accumulate(c, m, k.acc);
    lds_sync();
}

__device__ __forceinline__ void write_out_pair(const FaCtx& c, const Lds& m, const float8 (&acc)[2],
                                               const AttnWmmaArgs& a, int t1) {
#pragma unroll
    for (int j = 0; j < 2; j++)
#pragma unroll
        for (int e = 0; e < 8; e++) {
            const int r = c.kh + e;
            const bool hi = r >= 8;
            const int rh = hi ? r - 8 : r;
            const int tok = hi ? t1 : c.t;
            if (rh >= c.g || tok < 0) continue;
            const int h = c.kvh * c.g + rh, dim = c.w * 32 + j * 16 + c.r16;
            const int64_t i = ((int64_t)tok * a.nh + h) * HD + dim;
            a.o[i] = (_Float16)(acc[j][e] / m.lrow[r] * sigm(a.gate[i]));
        }
}

}  // namespace fa2p

__global__ void __launch_bounds__(TPB) k_attn_wmma2_pair(AttnWmmaArgs a, int n_tokens) {
    using namespace fa2;
    using namespace fa2p;
    __shared__ __attribute__((aligned(16))) _Float16 KV[CC * LQ > HD * LV ? CC * LQ : HD * LV], Ps[16 * LV];
    __shared__ __attribute__((aligned(16))) float part[4][16][PSTR], arow[16], lrow[16];
    __shared__ uint16_t ublk[MAX_UB];
    __shared__ uint8_t umask[MAX_UB];

    const int pair = blockIdx.x / a.nkv, kvh = blockIdx.x % a.nkv, g = a.nh / a.nkv;
    const int t0 = pair * 2, t1 = t0 + 1 < n_tokens ? t0 + 1 : -1;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int r16 = lane & 15, kh = (lane >> 4) * 8;

    const int32_t* cells0 = a.cells_all + (int64_t)t0 * MAX_CELLS;
    const int n0 = a.ncells[t0], nb0 = n0 >> 2, tail0 = n0 & 3;
    const int32_t* cells1 = t1 >= 0 ? a.cells_all + (int64_t)t1 * MAX_CELLS : nullptr;
    const int n1 = t1 >= 0 ? a.ncells[t1] : 0, nb1 = n1 >> 2, tail1 = n1 & 3;

    const int n_ublk = build_block_union({cells0, nb0, cells1, nb1}, KV, ublk, umask);
    const int n_cells = n_ublk * 4;

    Work k;
    k.acc[0] = k.acc[1] = float8{};
    k.mo = -INFINITY, k.lo = 0;
    const FaCtx c{a.kv, a.row, nullptr, a.nkv, g, kvh, t0, tid, w, r16, kh};
    const Lds m{KV, Ps, part, arow, lrow};
    load_q_pair(c, a.q, a.nh, a.scale, t1, k.qa);

    fa2::Ids i0 = union_ids(c, ublk, 0, n_cells), i1 = union_ids(c, ublk, CC, n_cells);
    fa2::Raw a_raw;
    fetch_k(c, i0.k, a_raw);
    fetch_v(c, i0.v0, i0.v1, a_raw);
#pragma unroll 1
    for (int c0 = 0; c0 < n_cells; c0 += 2 * CC) {
        fa2::Raw b_raw;
        fetch_k(c, i1.k, b_raw);
        fetch_v(c, i1.v0, i1.v1, b_raw);
        const fa2::Ids i2 = union_ids(c, ublk, c0 + 2 * CC, n_cells);
        step_pair_blk(c, m, k, a_raw, {umask, c0, n_cells});
        if (c0 + CC >= n_cells) break;
        fetch_k(c, i2.k, a_raw);
        fetch_v(c, i2.v0, i2.v1, a_raw);
        const fa2::Ids i3 = union_ids(c, ublk, c0 + 3 * CC, n_cells);
        step_pair_blk(c, m, k, b_raw, {umask, c0 + CC, n_cells});
        i0 = i2, i1 = i3;
    }

    // Handle up to 3 + 3 = 6 tail cells in one exact step (disjoint from full blocks per token)
    const int n_tail = tail0 + tail1;
    if (n_tail > 0) {
        auto tail_id = [&](int ci) -> int {
            if (ci < tail0) return cells0[nb0 * 4 + ci];
            if (ci < n_tail) return cells1[nb1 * 4 + (ci - tail0)];
            return -1;
        };
        const int p2 = (tid & 15) * 2;
        fa2::Raw t_raw;
        fetch_k(c, tail_id(tid & 31), t_raw);
        fetch_v(c, tail_id(p2), tail_id(p2 + 1), t_raw);
        stage_k(c, m.kvbuf, t_raw);
        lds_sync();
        scores(c, m, k.qa);
        lds_sync();
        stage_v(c, m.kvbuf, t_raw);
        softmax_pair_tail(c, m, tail0, tail1, k.mo, k.lo);
        lds_sync();
        accumulate(c, m, k.acc);
        lds_sync();
    }

    if ((tid & 15) == 0) lrow[tid >> 4] = k.lo;
    lds_sync();
    write_out_pair(c, m, k.acc, a, t1);
}

}  // namespace
}  // namespace tona::gpu
