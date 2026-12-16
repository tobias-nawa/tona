// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Chunked Mamba-2 SSD prefill (arXiv:2405.21060, Q = 16, N = 128, D % 64 == 0, nb % 16 == 0):
//   - State S[8 x 128] per simdgroup stays in pure simdgroup_float8x8 registers across all chunks (zero spills).
//   - Intra-chunk M = L * (C @ B^T), y_intra = M @ X_dt, y_inter = exp(L_cs) * (S @ C^T)^T, and state update
//     S = exp(L_cs[15]) * S + X_dt^T @ B_dec all execute as FP32 simdgroup_float8x8 MMAs.
//   - TG memory: 15.94 KB <= 16 KB -> 2 TGs/core on Apple M1 Max. Needs ops.metal (softplusf).

struct M2SsdCtx {
    uint c0, h, g, d0, sg, lane;
};

static inline void m2_ssd_compute_m(device const float* xbc, threadgroup const float* tg_b, threadgroup float* tg_m,
                                    constant M2Params& P, M2SsdCtx ctx) {
    const uint qb = ctx.sg >> 1u, sb = ctx.sg & 1u;
    if (qb < sb) {
        for (uint e = 0; e < 2u; ++e) {
            const uint idx = ctx.lane + 32u * e;
            tg_m[(idx >> 3u) * 16u + 8u + (idx & 7u)] = 0.f;
        }
        return;
    }
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    device const float* cp = xbc + ulong(ctx.c0 + qb * 8u) * P.ch + P.inner + (P.groups + ctx.g) * 128u;
    threadgroup const float* bp = tg_b + sb * 8u * 136u;
    for (uint k = 0; k < 128u; k += 8u) {
        simdgroup_float8x8 ct, bt;
        simdgroup_load(ct, cp + k, P.ch);
        simdgroup_load(bt, bp + k, 136u, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc, ct, bt, acc);
    }
    simdgroup_store(acc, tg_m + qb * 8u * 16u + sb * 8u, 16u);
}

struct M2SsdYBufs {
    device const float* xbc;
    device float* y;
    threadgroup const float* tg_m;
    threadgroup const float* tg_x;
    threadgroup const float* tg_exp_cs;
    threadgroup float* stage;
};

static inline void m2_ssd_chunk_y(M2SsdYBufs b, thread const simdgroup_float8x8 (&S)[16], constant M2Params& P,
                                  M2SsdCtx ctx, float dskip_h) {
    const uint i_base = ctx.h * P.head_dim + ctx.d0 + ctx.sg * 8u;
    for (uint qb = 0; qb < 2u; ++qb) {
        simdgroup_float8x8 yi = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        for (uint sb = 0; sb <= qb; ++sb) {
            simdgroup_float8x8 mt, xt;
            simdgroup_load(mt, b.tg_m + qb * 8u * 16u + sb * 8u, 16u);
            simdgroup_load(xt, b.tg_x + sb * 8u * 64u + ctx.sg * 8u, 64u);
            simdgroup_multiply_accumulate(yi, mt, xt, yi);
        }
        simdgroup_float8x8 yst = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        device const float* cp = b.xbc + ulong(ctx.c0 + qb * 8u) * P.ch + P.inner + (P.groups + ctx.g) * 128u;
        for (uint j = 0; j < 16u; ++j) {
            simdgroup_float8x8 ct;
            simdgroup_load(ct, cp + j * 8u, P.ch, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(yst, S[j], ct, yst);
        }
        simdgroup_store(yst, b.stage, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float inter[2];
        for (uint e = 0; e < 2u; ++e) {
            const uint idx = ctx.lane + 32u * e, q = idx >> 3u, i = idx & 7u;
            inter[e] = b.stage[i * 8u + q] * b.tg_exp_cs[qb * 8u + q];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(yi, b.stage, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = 0; e < 2u; ++e) {
            const uint idx = ctx.lane + 32u * e, q = idx >> 3u, i = idx & 7u;
            const uint t = ctx.c0 + qb * 8u + q;
            const float xr = b.xbc[ulong(t) * P.ch + i_base + i];
            b.y[ulong(t) * P.inner + i_base + i] = b.stage[idx] + inter[e] + xr * dskip_h;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static inline void m2_ssd_update_s(threadgroup const float* tg_diag, threadgroup const float* tg_x,
                                   threadgroup const float* tg_b, uint sg, thread simdgroup_float8x8 (&S)[16]) {
    simdgroup_float8x8 dm;
    simdgroup_load(dm, tg_diag, 8u);
    for (uint j = 0; j < 16u; ++j) simdgroup_multiply(S[j], dm, S[j]);
    for (uint sb = 0; sb < 2u; ++sb) {
        simdgroup_float8x8 xt;
        simdgroup_load(xt, tg_x + sb * 8u * 64u + sg * 8u, 64u, ulong2(0, 0), true);
        for (uint j = 0; j < 16u; ++j) {
            simdgroup_float8x8 bt;
            simdgroup_load(bt, tg_b + sb * 8u * 136u + j * 8u, 136u);
            simdgroup_multiply_accumulate(S[j], xt, bt, S[j]);
        }
    }
}

kernel void m2_ssd_prefill(device const float* state_in [[buffer(0)]], device float* state_out [[buffer(1)]],
                           device const float* xbc [[buffer(2)]], device const float* zx [[buffer(3)]],
                           device const float* dt_bias [[buffer(4)]], device const float* a [[buffer(5)]],
                           device const float* dskip [[buffer(6)]], device float* y [[buffer(7)]],
                           constant M2Params& P [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_b[16u * 136u];
    threadgroup float tg_x[16u * 64u];
    threadgroup float tg_m[16u * 16u];
    threadgroup float tg_stage[8u * 64u];
    threadgroup float tg_dt[16u], tg_cs[16u], tg_exp_cs[16u], tg_diag[64u];

    const uint h = tg.y, d0 = tg.x * 64u, g = h / (P.heads / P.groups);
    const ulong st_off = ulong(h * P.head_dim + d0 + sg * 8u) * 128u;
    if (tid < 64u) tg_diag[tid] = 0.f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 S[16];
    for (uint j = 0; j < 16u; ++j) simdgroup_load(S[j], state_in + st_off + j * 8u, 128u);

    const float ah = a[h], dbh = dt_bias[h], dsh = dskip[h];
    for (uint c0 = 0; c0 < P.nb; c0 += 16u) {
        if (sg == 0u) {
            const ulong dt_off = ulong(c0 + lane) * P.in_dim + P.in_dim - P.heads + h;
            const float dt = lane < 16u ? softplusf(zx[dt_off] + dbh) : 0.f;
            const float cs = simd_prefix_inclusive_sum(dt * ah);
            const float chunk_decay = exp(simd_broadcast(cs, 15u));
            if (lane < 16u) tg_dt[lane] = dt, tg_cs[lane] = cs, tg_exp_cs[lane] = exp(cs);
            if (lane < 8u) tg_diag[lane * 9u] = chunk_decay;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 16u * 32u; idx += 256u) {
            const uint s = idx >> 5u, col4 = idx & 31u;
            const ulong off = ulong(c0 + s) * P.ch + P.inner + g * 128u + col4 * 4u;
            *(threadgroup float4*)(tg_b + s * 136u + col4 * 4u) = *(device const float4*)(xbc + off);
        }
        for (uint idx = tid; idx < 16u * 16u; idx += 256u) {
            const uint s = idx >> 4u, col4 = idx & 15u;
            const ulong off = ulong(c0 + s) * P.ch + h * P.head_dim + d0 + col4 * 4u;
            *(threadgroup float4*)(tg_x + s * 64u + col4 * 4u) = *(device const float4*)(xbc + off) * tg_dt[s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const M2SsdCtx ctx{c0, h, g, d0, sg, lane};
        if (sg < 4u) m2_ssd_compute_m(xbc, tg_b, tg_m, P, ctx);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint mq = tid >> 4u, ms = tid & 15u;
        tg_m[tid] = (ms <= mq) ? (tg_m[tid] * exp(tg_cs[mq] - tg_cs[ms])) : 0.f;
        const float cs_end = tg_cs[15u];
        for (uint idx = tid; idx < 16u * 32u; idx += 256u) {
            const uint s = idx >> 5u, col4 = idx & 31u;
            *(threadgroup float4*)(tg_b + s * 136u + col4 * 4u) *= exp(cs_end - tg_cs[s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m2_ssd_chunk_y(M2SsdYBufs{xbc, y, tg_m, tg_x, tg_exp_cs, tg_stage + sg * 64u}, S, P, ctx, dsh);
        m2_ssd_update_s(tg_diag, tg_x, tg_b, sg, S);
        if (c0 + 16u < P.nb) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint j = 0; j < 16u; ++j) simdgroup_store(S[j], state_out + st_off + j * 8u, 128u);
}
