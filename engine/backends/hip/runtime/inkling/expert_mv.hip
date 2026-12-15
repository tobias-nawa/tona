// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The experts of one decode visit through the int8 matvec with the expert chosen on the device: one launch for all
// picked experts of a tensor instead of one launch per expert after a read-back of the router's picks, so a visit
// needs no host synchronization and a graph can capture it.
#include <algorithm>
#include <format>
#include <stdexcept>

#include "backends/hip/kernels/matvec/matvec_dev.h"
#include "backends/hip/runtime/inkling/kernels.h"

namespace tona::gpu::inkling {

namespace {

template <typename D, typename S>
__device__ __forceinline__ void copy_tbl(D* dst, const S* src, int n) {
    const uint4* const s4 = reinterpret_cast<const uint4*>(src);
    uint4* const d4 = reinterpret_cast<uint4*>(dst);
    for (int i = threadIdx.x; i < n * (int)sizeof(S) / 16; i += blockDim.x) d4[i] = s4[i];
}

// Per-format minimal LDS lookup tables: avoids allocating and copying 14 KB of unused tables for formats like IQ3_S
// (needs only 2 KB) or Q8_0 / K-quants / IQ4 / NVFP4 (need 0 B).
template <uint32_t T>
__device__ __forceinline__ Tabs load_mv_tabs() {
    Tabs tb{};
    if constexpr (T == 16) {
        load_iq2xxs_lds();
        __shared__ __attribute__((aligned(16))) uint64_t s_m3[128];
        copy_tbl(s_m3, d_kmask3, 128);
        __syncthreads();
        tb.m3 = s_m3;
    } else if constexpr (T == 17) {
        load_iq2xs_lds();
        __shared__ __attribute__((aligned(16))) uint64_t s_m3[128];
        copy_tbl(s_m3, d_kmask3, 128);
        __syncthreads();
        tb.m3 = s_m3;
    } else if constexpr (T == 18) {
        __shared__ __attribute__((aligned(16))) uint32_t s_g[256];
        __shared__ __attribute__((aligned(16))) uint64_t s_m3[128];
        copy_tbl(s_g, d_iq3xxs_grid, 256);
        copy_tbl(s_m3, d_kmask3, 128);
        __syncthreads();
        tb.iq3xxs = s_g, tb.m3 = s_m3;
    } else if constexpr (T == 19 || T == 29) {
        load_iq1s_lds();
        __syncthreads();
    } else if constexpr (T == 21) {
        __shared__ __attribute__((aligned(16))) uint32_t s_g[512];
        copy_tbl(s_g, d_iq3s_grid, 512);
        __syncthreads();
        tb.iq3s = s_g;
    } else if constexpr (T == 22) {
        __shared__ __attribute__((aligned(16))) uint64_t s_g[1024];
        copy_tbl(s_g, d_iq2s_grid, 1024);
        __syncthreads();
        tb.iq2s = s_g;
    }
    return tb;
}

// Block (row group, slot): the rows of expert idx[slot], as k_matvec_q8 does for a plain matrix
template <uint32_t T>
__global__ void __launch_bounds__(WAVE* ROWS_PER_BLOCK) k_expert_mv(ExpertMv a, int64_t row_bytes, int L) {
    const Tabs tabs = load_mv_tabs<T>();
    const int slot = blockIdx.y;
    const int xi = a.x_div > 1 ? slot / a.x_div : slot;
    const int e = a.idx[slot];
    const uint8_t* w = a.ptrs ? a.ptrs[e] : a.base + (size_t)e * a.expert_bytes;
    const int8_t* xq = a.xq + xi * a.x_stride;
    const Q8Meta* meta = a.meta + xi * a.x_stride / 32;
    const int lane = threadIdx.x % WAVE, per_wave = WAVE / L;
    const int64_t r = ((int64_t)blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / WAVE) * per_wave + lane / L;
    if (r >= a.rows) return;  // whole row groups drop out together, the sum stays within the group
    float s[1];
    row_q8<T, 1>(Q8RowArgs{row_at<T>(w, r, row_bytes), xq, meta, (int)a.in, lane % L, L, 1, 0, 1u}, tabs, s);
    if (lane % L == 0) a.y[slot * a.y_stride + r] = s[0];
}

template <uint32_t T>
void launch(const ExpertMv& a, hipStream_t st) {
    const int L = lanes_per_row(a.in);
    const int64_t per_block = (int64_t)ROWS_PER_BLOCK * (WAVE / L);
    const dim3 grid((unsigned)((a.rows + per_block - 1) / per_block), (unsigned)a.n_slots);
    hipLaunchKernelGGL(k_expert_mv<T>, grid, dim3(WAVE * ROWS_PER_BLOCK), 0, st, a, row_bytes_of(T, a.in), L);
}

template <uint32_t T, int NB>
__global__ void __launch_bounds__(WAVE* ROWS_PER_BLOCK) k_batch_mv(BatchMv a, int64_t row_bytes, int L) {
    const Tabs tabs = load_mv_tabs<T>();
    const int lane = threadIdx.x % WAVE, per_wave = WAVE / L;
    const int64_t r = ((int64_t)blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / WAVE) * per_wave + lane / L;
    if (r >= a.rows) return;
    float s[NB];
    const uint32_t mask = (1u << a.nb) - 1u;
    row_q8<T, NB>(Q8RowArgs{row_at<T>(static_cast<const uint8_t*>(a.w), r, row_bytes), a.xq, a.meta, (int)a.in,
                            lane % L, L, a.nb, a.in, mask},
                  tabs, s);
    if (lane % L == 0)
        for (int b = 0; b < a.nb; b++) a.y[(int64_t)b * a.rows + r] = s[b];
}

template <uint32_t T>
void launch_batch(const BatchMv& a, hipStream_t st) {
    const int L = lanes_per_row(a.in);
    const int64_t per_block = (int64_t)ROWS_PER_BLOCK * (WAVE / L);
    const dim3 grid((unsigned)((a.rows + per_block - 1) / per_block));
    if (a.nb <= 4)
        hipLaunchKernelGGL((k_batch_mv<T, 4>), grid, dim3(WAVE * ROWS_PER_BLOCK), 0, st, a, row_bytes_of(T, a.in), L);
    else
        hipLaunchKernelGGL((k_batch_mv<T, 8>), grid, dim3(WAVE * ROWS_PER_BLOCK), 0, st, a, row_bytes_of(T, a.in), L);
}

__global__ void __launch_bounds__(128)
    k_group_experts(const int32_t* idx, int tokens, int n_used, int n_expert, ExpertGroup* grp) {
    __shared__ int s_uniq, s_off;
    const int e = threadIdx.x;
    if (e == 0) s_uniq = 0, s_off = 0;
    __syncthreads();
    if (e < n_expert) {
        uint32_t mask = 0;
        int slots[8];
        for (int t = 0; t < tokens; t++) {
            for (int i = 0; i < n_used; i++) {
                if (idx[t * n_used + i] == e) {
                    mask |= (1u << t);
                    slots[t] = t * n_used + i;
                }
            }
        }
        if (mask != 0) {
            const int cnt = __popc(mask);
            const int u = atomicAdd(&s_uniq, 1);
            const int off = atomicAdd(&s_off, cnt);
            grp->uniq_e[u] = e;
            grp->uniq_mask[u] = mask;
            grp->uniq_off[u] = off;
            grp->uniq_cnt[u] = cnt;
            int k = 0;
            for (int t = 0; t < tokens; t++)
                if (mask >> t & 1) grp->packed_slot[off + k++] = slots[t];
        }
    }
    __syncthreads();
    if (e == 0) grp->n_uniq = s_uniq;
}

struct UniqRowCtx {
    const uint8_t* row;
    int64_t r;
    int u, off, lane_mod, L;
};

template <uint32_t T, int NB>
__device__ __forceinline__ void expert_mv_uniq_gu(const ExpertMvUniq& a, const UniqRowCtx& c, const Tabs& tabs) {
    const uint32_t mask = a.grp->uniq_mask[c.u];
    if (a.grp->uniq_cnt[c.u] == 1) {
        const int b = __ffs(mask) - 1;
        float s1[1];
        row_q8<T, 1>(Q8RowArgs{c.row, a.xq + (int64_t)b * a.in, a.meta + (int64_t)b * (a.in / 32), (int)a.in,
                               c.lane_mod, c.L, 1, 0, 1u},
                     tabs, s1);
        if (c.lane_mod == 0) a.y[(int64_t)c.off * a.y_stride + c.r] = s1[0];
        return;
    }
    float s[NB];
    row_q8<T, NB>(Q8RowArgs{c.row, a.xq, a.meta, (int)a.in, c.lane_mod, c.L, a.nb, a.in, mask}, tabs, s);
    if (c.lane_mod != 0) return;
    int k = 0;
    for (int b = 0; b < a.nb; b++)
        if (mask >> b & 1) a.y[(int64_t)(c.off + k++) * a.y_stride + c.r] = s[b];
}

template <uint32_t T, int NB>
__device__ __forceinline__ void expert_mv_uniq_dn(const ExpertMvUniq& a, const UniqRowCtx& c, const Tabs& tabs) {
    const int cnt = a.grp->uniq_cnt[c.u];
    const int8_t* xq = a.xq + (int64_t)c.off * a.in;
    const Q8Meta* meta = a.meta + (int64_t)c.off * (a.in / 32);
    if (cnt == 1) {
        float s1[1];
        row_q8<T, 1>(Q8RowArgs{c.row, xq, meta, (int)a.in, c.lane_mod, c.L, 1, 0, 1u}, tabs, s1);
        if (c.lane_mod == 0) a.y[(int64_t)a.grp->packed_slot[c.off] * a.y_stride + c.r] = s1[0];
        return;
    }
    float s[NB];
    const uint32_t mask = (1u << cnt) - 1u;
    row_q8<T, NB>(Q8RowArgs{c.row, xq, meta, (int)a.in, c.lane_mod, c.L, cnt, a.in, mask}, tabs, s);
    if (c.lane_mod != 0) return;
    for (int k = 0; k < cnt; k++) a.y[(int64_t)a.grp->packed_slot[c.off + k] * a.y_stride + c.r] = s[k];
}

template <uint32_t T, int NB>
__global__ void __launch_bounds__(WAVE* ROWS_PER_BLOCK) k_expert_mv_uniq(ExpertMvUniq a, int64_t row_bytes, int L) {
    const int u = blockIdx.y;
    if (u >= a.grp->n_uniq) return;
    const Tabs tabs = load_mv_tabs<T>();
    const int lane = threadIdx.x % WAVE, per_wave = WAVE / L;
    const int64_t r = ((int64_t)blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / WAVE) * per_wave + lane / L;
    if (r >= a.rows) return;
    const int e = a.grp->uniq_e[u];
    const uint8_t* w = a.ptrs ? a.ptrs[e] : a.base + (size_t)e * a.expert_bytes;
    const UniqRowCtx ctx{row_at<T>(w, r, row_bytes), r, u, a.grp->uniq_off[u], lane % L, L};
    if (!a.is_down)
        expert_mv_uniq_gu<T, NB>(a, ctx, tabs);
    else
        expert_mv_uniq_dn<T, NB>(a, ctx, tabs);
}

template <uint32_t T>
void launch_uniq(const ExpertMvUniq& a, hipStream_t st) {
    const int L = lanes_per_row(a.in);
    const int64_t per_block = (int64_t)ROWS_PER_BLOCK * (WAVE / L);
    const dim3 grid((unsigned)((a.rows + per_block - 1) / per_block), (unsigned)a.max_slots);
    if (a.nb <= 4)
        hipLaunchKernelGGL((k_expert_mv_uniq<T, 4>), grid, dim3(WAVE * ROWS_PER_BLOCK), 0, st, a, row_bytes_of(T, a.in),
                           L);
    else
        hipLaunchKernelGGL((k_expert_mv_uniq<T, 8>), grid, dim3(WAVE * ROWS_PER_BLOCK), 0, st, a, row_bytes_of(T, a.in),
                           L);
}

template <typename Launch>
void dispatch_q8_type(uint32_t type, const char* name, Launch&& fn) {
    switch (type) {
        case 8:
            return fn.template operator()<8>();
        case 12:
            return fn.template operator()<12>();
        case 13:
            return fn.template operator()<13>();
        case 14:
            return fn.template operator()<14>();
        case 16:
            return fn.template operator()<16>();
        case 17:
            return fn.template operator()<17>();
        case 18:
            return fn.template operator()<18>();
        case 19:
            return fn.template operator()<19>();
        case 20:
            return fn.template operator()<20>();
        case 21:
            return fn.template operator()<21>();
        case 22:
            return fn.template operator()<22>();
        case 23:
            return fn.template operator()<23>();
        case 42:
            return fn.template operator()<42>();
        default:
            throw std::runtime_error(std::format("inkling::{}: ggml type {} not supported", name, type));
    }
}

}  // namespace

void expert_mv(const ExpertMv& a, hipStream_t st) {
    upload_tables();
    if (!quantize_q8_len_supported(a.in))
        throw std::runtime_error(std::format("inkling::expert_mv: row length {}", a.in));
    dispatch_q8_type(a.type, "expert_mv", [&]<uint32_t T>() { launch<T>(a, st); });
}

void matvec_q8_batch(const BatchMv& a, hipStream_t st) {
    upload_tables();
    if (!quantize_q8_len_supported(a.in) || a.nb < 1 || a.nb > 8)
        throw std::runtime_error(std::format("inkling::matvec_q8_batch: in={} nb={}", a.in, a.nb));
    dispatch_q8_type(a.type, "matvec_q8_batch", [&]<uint32_t T>() { launch_batch<T>(a, st); });
}

void group_experts(const int32_t* idx, int tokens, int n_used, int n_expert, ExpertGroup* grp, hipStream_t st) {
    hipLaunchKernelGGL(k_group_experts, dim3(1), dim3(128), 0, st, idx, tokens, n_used, n_expert, grp);
}

void expert_mv_uniq(const ExpertMvUniq& a, hipStream_t st) {
    upload_tables();
    if (!quantize_q8_len_supported(a.in) || a.nb < 1 || a.nb > 8)
        throw std::runtime_error(std::format("inkling::expert_mv_uniq: in={} nb={}", a.in, a.nb));
    dispatch_q8_type(a.type, "expert_mv_uniq", [&]<uint32_t T>() { launch_uniq<T>(a, st); });
}

}  // namespace tona::gpu::inkling
