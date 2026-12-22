// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Prefill kernels of the MoE layers: routing, grouping of the tokens by expert, SwiGLU and the weighted sum.
#include "backends/hip/kernels/prefill_check.h"
#include "backends/hip/kernels/prefill_dev.h"
#include "backends/hip/kernels/prefill_kernels.h"
#include "backends/hip/kernels/prefill_split.h"
#include "backends/hip/runtime/mega_mailbox_fwd.h"

namespace tona::gpu {

namespace {

// Best candidate of the lane, then over the wave (larger value, on a tie the smaller index)
template <int PER>
__device__ __forceinline__ void route_best(const float (&l)[PER], int lane, float& bv, int& be) {
    bv = -INFINITY;
    be = 1 << 30;
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int e = lane + WAVE * k;
        if (l[k] > bv || (l[k] == bv && e < be)) bv = l[k], be = e;
    }
    for (int off = WAVE / 2; off > 0; off /= 2) {
        const float ov = __shfl_xor(bv, off, WAVE);
        const int oe = __shfl_xor(be, off, WAVE);
        if (ov > bv || (ov == bv && oe < be)) bv = ov, be = oe;
    }
}

// Counts the row if a logit is NaN (cnt[route_nan_word]), then takes NaN as -inf
template <int PER>
__device__ __forceinline__ void route_clean(float (&l)[PER], int lane, int32_t* cnt) {
    float nan_lanes = 0;
#pragma unroll
    for (int k = 0; k < PER; k++) nan_lanes += l[k] != l[k] ? 1.0f : 0.0f;
    nan_lanes = wave_sum(nan_lanes);
    if (lane == 0 && nan_lanes > 0) atomicAdd(&cnt[route_nan_word(PER * WAVE)], 1);
#pragma unroll
    for (int k = 0; k < PER; k++) l[k] = pf_clean_logit(l[k]);
}

// MaxE: size class of the experts per layer; the Coder's instantiation is the kernel it always had
template <int MaxE>
__global__ void k_route(RouteArgs a) {
    const auto& [logits, sel, sw, cnt, n, E, ne, max_e] = a;
    (void)max_e;  // the size class is the template parameter
    const int64_t t = ((int64_t)blockIdx.x * TPB + threadIdx.x) / WAVE;
    const int lane = threadIdx.x % WAVE;
    if (t >= n) return;
    constexpr int PER = MaxE / WAVE;  // logits per lane
    float l[PER];
    float mx = -INFINITY;
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int e = lane + WAVE * k;
        l[k] = e < E ? logits[t * E + e] : -INFINITY;
        mx = fmaxf(mx, l[k]);
    }
    route_clean<PER>(l, lane, cnt);  // fmaxf skips NaN, so mx is the same before and after
    mx = wave_max(mx);
    float sum = 0;
#pragma unroll
    for (int k = 0; k < PER; k++) sum += l[k] > -INFINITY ? __expf(l[k] - mx) : 0.0f;
    sum = wave_sum(sum);
    float wsum = 0, pch[16];
    int ech[16];
    for (int r = 0; r < ne; r++) {
        float bv;
        int be;
        route_best<PER>(l, lane, bv, be);
#pragma unroll
        for (int k = 0; k < PER; k++)
            if (lane + WAVE * k == be) l[k] = -INFINITY;
        const float p = __expf(bv - mx) / sum;
        pch[r] = p, ech[r] = be;
        wsum += p;
    }
    if (lane == 0)
        for (int r = 0; r < ne; r++) {
            sel[t * ne + r] = ech[r];
            sw[t * ne + r] = pch[r] / wsum;
            atomicAdd(&cnt[ech[r]], 1);
        }
}

__global__ void __launch_bounds__(512) k_route_prefix_sum(int32_t* cnt_d, int E, int off_word, int fill_word) {
    __shared__ int32_t wsum[16];
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int32_t v = tid < E ? cnt_d[tid] : 0;
    int32_t inc = v;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int32_t u = __shfl_up(inc, d, 32);
        if (lane >= d) inc += u;
    }
    if (lane == 31) wsum[wave] = inc;
    __syncthreads();
    if (wave == 0) {
        const int32_t wv = lane < 16 ? wsum[lane] : 0;
        int32_t winc = wv;
#pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            const int32_t u = __shfl_up(winc, d, 32);
            if (lane >= d) winc += u;
        }
        if (lane < 16) wsum[lane] = winc - wv;
    }
    __syncthreads();
    if (tid < E) {
        cnt_d[off_word + tid] = (inc - v) + wsum[wave];
        cnt_d[fill_word + tid] = 0;
    }
}

__global__ void k_scatter(ScatterArgs args) {
    const auto& [sel, off, fill, rowmap, x, xg, n, ne, d] = args;
    const int64_t a = ((int64_t)blockIdx.x * TPB + threadIdx.x) / WAVE;
    const int lane = threadIdx.x % WAVE;
    if (a >= (int64_t)n * ne) return;
    const int e = sel[a];
    int r = 0;
    if (lane == 0) r = off[e] + atomicAdd(&fill[e], 1);
    r = __shfl(r, 0, WAVE);
    if (lane == 0) rowmap[a] = r;
    const uint4* src = reinterpret_cast<const uint4*>(x + a / ne * d);
    uint4* dst = reinterpret_cast<uint4*>(xg + (int64_t)r * d);
    for (int k = lane; k < d / 8; k += WAVE) dst[k] = src[k];
}

using half4v = _Float16 __attribute__((ext_vector_type(4)));

__global__ void k_swiglu16(Swiglu16Args a) {
    const auto& [g, u, act, row0, rows, ff] = a;
    const int64_t i = (int64_t)blockIdx.x * TPB + threadIdx.x;
    if (i >= rows * ff) return;
    const int64_t j = row0 * ff + i;
    act[j] = (_Float16)(silu_f(g[j]) * u[j]);
}

__global__ void k_swiglu16_v4(Swiglu16Args a) {
    const auto& [g, u, act, row0, rows, ff] = a;
    const int64_t i4 = (int64_t)blockIdx.x * TPB + threadIdx.x;
    if (i4 * 4 >= rows * ff) return;
    const int64_t j = row0 * ff + i4 * 4;
    const float4 gv = *reinterpret_cast<const float4*>(g + j);
    const float4 uv = *reinterpret_cast<const float4*>(u + j);
    const half4v h = {(_Float16)(silu_f(gv.x) * uv.x), (_Float16)(silu_f(gv.y) * uv.y), (_Float16)(silu_f(gv.z) * uv.z),
                      (_Float16)(silu_f(gv.w) * uv.w)};
    *reinterpret_cast<half4v*>(act + j) = h;
}

struct Half4Moe {
    _Float16 x, y, z, w;
};

__global__ void __launch_bounds__(TPB) k_moe_sum(MoeSumArgs a) {
    const auto& [out, rowmap, sw, sho, shi, y, n, d, ne] = a;
    const int t = (int)blockIdx.x;
    if (t >= n) return;
    const float shg = sigm(shi[t]);
    int32_t rm[16];
    float wt[16];
    for (int r = 0; r < ne; r++) rm[r] = rowmap[(int64_t)t * ne + r], wt[r] = sw[(int64_t)t * ne + r];
    if ((d & 3) == 0) {
        const int d4 = d >> 2;
        const float4* const out4 = reinterpret_cast<const float4*>(out);
        const float4* const sh4 = reinterpret_cast<const float4*>(sho) + (int64_t)t * d4;
        float4* const y4 = reinterpret_cast<float4*>(y) + (int64_t)t * d4;
        for (int i = (int)threadIdx.x; i < d4; i += TPB) {
            float4 s{0.0f, 0.0f, 0.0f, 0.0f};
            for (int r = 0; r < ne; r++) {
                const float4 v = out4[(int64_t)rm[r] * d4 + i];
                const float w = wt[r];
                s = {s.x + w * v.x, s.y + w * v.y, s.z + w * v.z, s.w + w * v.w};
            }
            const float4 sh = sh4[i];
            y4[i] = {s.x + shg * sh.x, s.y + shg * sh.y, s.z + shg * sh.z, s.w + shg * sh.w};
        }
        return;
    }
    const float* sht = sho + (int64_t)t * d;
    float* yt = y + (int64_t)t * d;
    for (int k = (int)threadIdx.x; k < d; k += TPB) {
        float s = 0.0f;
        for (int r = 0; r < ne; r++) s += wt[r] * out[(int64_t)rm[r] * d + k];
        yt[k] = s + shg * sht[k];
    }
}

// spill-limit: tona::gpu::k_moe_sum_res_norm16 vgpr=0 sgpr=0 scratch=80: local array indexed at run time lives in
// scratch, no register spilled
__global__ void __launch_bounds__(TPB) k_moe_sum_res_norm16(MoeSumResNormArgs a) {
    constexpr int MAX_Q = 4;  // 4 * 256 * 4 = 4096 floats
    __shared__ float red[TPB / WAVE];
    const int t = (int)blockIdx.x;
    if (t >= a.n) return;
    const float shg = sigm(a.shi[t]);
    int32_t rm[16];
    float wt[16];
    for (int r = 0; r < a.ne; r++) rm[r] = a.rowmap[(int64_t)t * a.ne + r], wt[r] = a.sw[(int64_t)t * a.ne + r];
    const int d4 = a.d >> 2, tid = (int)threadIdx.x;
    const int64_t base4 = (int64_t)t * d4;
    const float4* const out4 = reinterpret_cast<const float4*>(a.out);
    const float4* const sh4 = reinterpret_cast<const float4*>(a.sho) + base4;
    float4* const r4 = reinterpret_cast<float4*>(a.R) + base4;
    float4 cached[MAX_Q];
    float ss = 0.0f;
    for (int q = 0, i = tid; i < d4; i += TPB, q++) {
        float4 s{0.0f, 0.0f, 0.0f, 0.0f};
        for (int r = 0; r < a.ne; r++) {
            const float4 v = out4[(int64_t)rm[r] * d4 + i];
            const float w = wt[r];
            s = {s.x + w * v.x, s.y + w * v.y, s.z + w * v.z, s.w + w * v.w};
        }
        const float4 sh = sh4[i];
        const float4 cur = r4[i];
        const float4 rv = {cur.x + (s.x + shg * sh.x), cur.y + (s.y + shg * sh.y), cur.z + (s.z + shg * sh.z),
                           cur.w + (s.w + shg * sh.w)};
        r4[i] = rv;
        if (q < MAX_Q) cached[q] = rv;
        ss += rv.x * rv.x + rv.y * rv.y + rv.z * rv.z + rv.w * rv.w;
    }
    if (!a.norm_w || !a.xn) return;
    const float scale = rsqrtf(block_sum256(ss, red) / (float)a.d + a.eps);
    const float4* const w4 = reinterpret_cast<const float4*>(a.norm_w);
    Half4Moe* const xn4 = reinterpret_cast<Half4Moe*>(a.xn) + base4;
    for (int q = 0, i = tid; i < d4; i += TPB, q++) {
        const float4 v = (q < MAX_Q) ? cached[q] : r4[i];
        const float4 w = w4[i];
        xn4[i] = {(_Float16)(v.x * scale * w.x), (_Float16)(v.y * scale * w.y), (_Float16)(v.z * scale * w.z),
                  (_Float16)(v.w * scale * w.w)};
    }
}

__global__ void __launch_bounds__(TPB) k_moe_sum_combine(MoeSumCombineArgs a) {
    const auto& [out, rowmap, sw, sho, shi, R, inj, n, d, ne, hc] = a;
    const int t = blockIdx.x;
    if (t >= n) return;
    float f[4];
    for (int g = 0; g < hc; g++) f[g] = 2.0f * sigm(inj[t * 4 + g] / hc);
    const float shg = sigm(shi[t]);
    const float* sht = sho + (int64_t)t * d;
    float* rt = R + (int64_t)t * hc * d;
    int32_t rm[16];
    float wt[16];
    for (int r = 0; r < ne; r++) rm[r] = rowmap[(int64_t)t * ne + r], wt[r] = sw[(int64_t)t * ne + r];
    for (int k = threadIdx.x; k < d; k += TPB) {
        float s = 0;
        for (int r = 0; r < ne; r++) s += wt[r] * out[(int64_t)rm[r] * d + k];
        const float yv = s + shg * sht[k];
        for (int g = 0; g < hc; g++) rt[g * d + k] += yv * f[g];
    }
}

__global__ void k_moe_check(MoeCheckArgs a) {
    const auto& [sel, rowmap, cnt, off, flag, n, ne, E, stage] = a;
    const int64_t i = (int64_t)blockIdx.x * TPB + threadIdx.x;
    if (i >= (int64_t)n * ne) return;
    const int e = sel[i];
    const int r = stage == 0 ? 0 : rowmap[i];
    const bool ok = stage == 0 ? e >= 0 && e < E : pf_row_ok(r, e, E, (int64_t)n * ne, off, cnt);
    if (ok) return;
    if (atomicAdd(&flag[0], 1) == 0) flag[1] = (int)i, flag[2] = e, flag[3] = r;
}

}  // namespace

void launch_moe_check(const MoeCheckArgs& a, hipStream_t st) {
    k_moe_check<<<blocks_for((int64_t)a.n * a.ne), TPB, 0, st>>>(a);
}
void launch_route(const RouteArgs& a, hipStream_t st) {
    if (a.max_e > MEGA_MAX_EXPERTS)
        k_route<MEGA_MAX_EXPERTS_WIDE><<<blocks_for((int64_t)a.n * WAVE), TPB, 0, st>>>(a);
    else
        k_route<MEGA_MAX_EXPERTS><<<blocks_for((int64_t)a.n * WAVE), TPB, 0, st>>>(a);
}
void launch_route_prefix_sum(int32_t* cnt_d, int E, int max_e, hipStream_t st) {
    k_route_prefix_sum<<<1, 512, 0, st>>>(cnt_d, E, route_off_word(max_e), route_fill_word(max_e));
}
void launch_scatter(const ScatterArgs& a, hipStream_t st) {
    k_scatter<<<blocks_for((int64_t)a.n * a.ne * WAVE), TPB, 0, st>>>(a);
}
void launch_swiglu16(const Swiglu16Args& a, hipStream_t st) {
    if (a.ff % 4 == 0)
        k_swiglu16_v4<<<blocks_for(a.rows * a.ff / 4), TPB, 0, st>>>(a);
    else
        k_swiglu16<<<blocks_for(a.rows * a.ff), TPB, 0, st>>>(a);
}
void launch_moe_sum(const MoeSumArgs& a, hipStream_t st) {
    for_row_pieces(a.n, [&](int t0, int m) {
        MoeSumArgs b = a;  // out stays: rowmap holds absolute rows of it
        b.rowmap += (int64_t)t0 * a.ne, b.sw += (int64_t)t0 * a.ne, b.shi += t0, b.sho += (int64_t)t0 * a.d;
        b.y += (int64_t)t0 * a.d, b.n = m;
        k_moe_sum<<<m, TPB, 0, st>>>(b);
    });
}
void launch_moe_sum_res_norm16(const MoeSumResNormArgs& a, hipStream_t st) {
    for_row_pieces(a.n, [&](int t0, int m) {
        MoeSumResNormArgs b = a;
        b.rowmap += (int64_t)t0 * a.ne, b.sw += (int64_t)t0 * a.ne, b.shi += t0, b.sho += (int64_t)t0 * a.d;
        b.R += (int64_t)t0 * a.d;
        if (b.xn) b.xn += (int64_t)t0 * a.d;
        b.n = m;
        k_moe_sum_res_norm16<<<m, TPB, 0, st>>>(b);
    });
}
void launch_moe_sum_combine(const MoeSumCombineArgs& a, hipStream_t st) {
    const int64_t nd = (int64_t)a.hc * a.d;
    for_row_pieces(a.n, [&](int t0, int m) {
        MoeSumCombineArgs b = a;
        b.rowmap += (int64_t)t0 * a.ne, b.sw += (int64_t)t0 * a.ne, b.shi += t0, b.sho += (int64_t)t0 * a.d;
        b.R += t0 * nd, b.inj += t0 * 4, b.n = m;
        k_moe_sum_combine<<<m, TPB, 0, st>>>(b);
    });
}

}  // namespace tona::gpu
