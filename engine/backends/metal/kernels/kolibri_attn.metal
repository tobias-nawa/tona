// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Optimized Kolibri 1.1 attention kernels:
//   - Split-K sliding-window decode (kolibri_sliding_part) + FlashAttention-2 MMA prefill (kolibri_sliding_prefill)
//   - Cooperative NVFP4-decode + simdgroup_float8x8 MMA sparse attention (kolibri_sparse_attn, single-pass or split-K)
//   - Shared split-K reduction (kolibri_attn_join)
// Needs kolibri.metal (kKolibriE2M1, k_e4m3_decode).

constant uint KOLIBRI_SLIDE_PART_SZ = 64u;
constant uint KOLIBRI_SPARSE_PART_SZ = 256u;
constant uint KOLIBRI_ATTN_KV_STRIDE = 136u;  // 128 + 8 float padding to avoid TG bank conflicts
constant float KOLIBRI_LOG2E = 1.4426950408889634f;
constant float KOLIBRI_LN2 = 0.6931471805599453f;

struct KSlideSrc {
    device const half* ring;
    device const float* k;
    device const float* v;
    uint kvh, lane;
};

struct KSlideTileIn {
    uint c0, last_pos, kvh, tid, nt;
    bool is_v;
};

struct KSlideSmIn {
    uint c0, t0, valid_t, lane;
};

struct KSparseDecIn {
    uint ci0, ci_end, kvh, nkv, tid;
    bool is_v;
};

struct KSparseSmBuf {
    threadgroup float* sS;
    threadgroup float* sM;
    threadgroup float* sL;
    threadgroup float* sDg;
};

struct KSparseStoreIn {
    uint b, kvh, part, gqa, sg, lane;
};

// Decode 16-element NVFP4 block `blk` (0..7) of head `src` into 16 floats at `dst`.
static inline void k_nvfp4_decode16_f32(device const uchar* src, uint blk, threadgroup float* dst) {
    const float sc = k_e4m3_decode(src[64u + blk]);
    device const uchar* nibs = src + blk * 8u;
    for (uint i = 0; i < 8u; ++i) {
        const uchar b = nibs[i];
        dst[2u * i] = kKolibriE2M1[b & 15u] * sc;
        dst[2u * i + 1u] = kKolibriE2M1[b >> 4] * sc;
    }
}

// Read one float4 slice (4 elements at `src.lane`) of sliding-window K and V at absolute position `p`.
static inline void k_slide_load_kv(KSlideSrc src, constant KolibriSlideParams& P, uint p, thread float4& kv,
                                   thread float4& vv) {
    if (p < P.pos0) {
        const ulong base = ulong(p % P.rcap) * 2u * P.nkv;
        kv = float4(((device const half4*)(src.ring + (base + src.kvh) * 128u))[src.lane]);
        vv = float4(((device const half4*)(src.ring + (base + P.nkv + src.kvh) * 128u))[src.lane]);
    } else {
        const ulong row = (ulong(p - P.pos0) * P.nkv + src.kvh) * 128u;
        kv = float4(half4(((device const float4*)(src.k + row))[src.lane]));
        vv = float4(half4(((device const float4*)(src.v + row))[src.lane]));
    }
}

// Commit the last min(nb, rcap) tokens of k_buf and v_buf into the f16 sliding ring cache
kernel void kolibri_ring_commit(device const float* k_buf [[buffer(0)]], device const float* v_buf [[buffer(1)]],
                                device half* ring [[buffer(2)]], constant KolibriSlideParams& P [[buffer(3)]],
                                uint idx [[thread_position_in_grid]]) {
    const uint n_write = min(P.nb, P.rcap), b_off = P.nb - n_write;
    const uint total = n_write * P.nkv * 32u;
    if (idx >= total) return;
    const uint vec = idx % 32u, rem = idx / 32u, kvh = rem % P.nkv, b = b_off + rem / P.nkv;
    const ulong src_row = (ulong(b) * P.nkv + kvh) * 128u;
    const ulong slot = (P.pos0 + b) % P.rcap;
    const ulong dst_base = slot * 2u * P.nkv;
    ((device half4*)(ring + (dst_base + kvh) * 128u))[vec] = half4(((device const float4*)(k_buf + src_row))[vec]);
    ((device half4*)(ring + (dst_base + P.nkv + kvh) * 128u))[vec] =
        half4(((device const float4*)(v_buf + src_row))[vec]);
}

// Split-K sliding-window decode attention (grid: nb x nkv x parts, TG: 32 * (nh / nkv)).
// Partition boundaries depend only on `pos` (width 1..8 bit-identical). When parts == 1, writes directly to `out`.
kernel void kolibri_sliding_part(device const float* q [[buffer(0)]], device const half* ring [[buffer(1)]],
                                 device const float* k_buf [[buffer(2)]], device const float* v_buf [[buffer(3)]],
                                 device float* out [[buffer(4)]], constant KolibriSlideParams& P [[buffer(5)]],
                                 uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const uint b = tg.x, kvh = tg.y, part = tg.z, h = kvh * (P.nh / P.nkv) + sg;
    const uint pos = P.pos0 + b, c0 = pos + 1u > P.win ? pos + 1u - P.win : 0u;
    const uint p_start = P.parts > 1u ? c0 + part * KOLIBRI_SLIDE_PART_SZ : c0;
    const uint p_end = P.parts > 1u ? min(p_start + KOLIBRI_SLIDE_PART_SZ, pos + 1u) : pos + 1u;
    if (P.parts > 1u && p_start >= p_end) {
        if (lane == 0u) {
            device float* dst = out + ((ulong(b) * P.nh + h) * P.parts + part) * 130u;
            dst[0] = -INFINITY, dst[1] = 0.0f;
        }
        return;
    }
    const float4 qv = ((device const float4*)(q + (ulong(b) * P.nh + h) * 128u))[lane] * (P.scale * KOLIBRI_LOG2E);
    const KSlideSrc src{ring, k_buf, v_buf, kvh, lane};
    float m = -INFINITY, l = 0.0f;
    float4 acc = float4(0.0f);
    for (uint p = p_start; p < p_end; ++p) {
        float4 kv, vv;
        k_slide_load_kv(src, P, p, kv, vv);
        const float s = simd_sum(dot(qv, kv));
        const float mn = max(m, s), corr = fast::exp2(m - mn), w = fast::exp2(s - mn);
        l = l * corr + w;
        acc = fma(float4(w), vv, acc * corr);
        m = mn;
    }
    if (P.parts == 1u) {
        ((device float4*)(out + (ulong(b) * P.nh + h) * 128u))[lane] = l > 0.0f ? acc / l : float4(0.0f);
        return;
    }
    device float* dst = out + ((ulong(b) * P.nh + h) * P.parts + part) * 130u;
    if (lane == 0u) dst[0] = m * KOLIBRI_LN2, dst[1] = l;
    // Split-K part stride is 130 floats (520 bytes, 8 mod 16), so dst + 2u is 8-byte aligned.
    ((device packed_float4*)(dst + 2u))[lane] = packed_float4(acc);
}

// Cooperative load of a BK=16 sliding-window KV tile into `dst[16][KOLIBRI_ATTN_KV_STRIDE]`.
static inline void k_slide_load_tile_f32(device const half* ring, device const float* kv_buf,
                                         constant KolibriSlideParams& P, KSlideTileIn in, threadgroup float* dst) {
    for (uint idx = in.tid; idx < 16u * 32u; idx += in.nt) {
        const uint r = idx >> 5u, col4 = idx & 31u, p = in.c0 + r;
        float4 v = float4(0.0f);
        if (p <= in.last_pos) {
            if (p < P.pos0) {
                const ulong base = ulong(p % P.rcap) * 2u * P.nkv + (in.is_v ? P.nkv : 0u);
                v = float4(((device const half4*)(ring + (base + in.kvh) * 128u))[col4]);
            } else {
                const ulong row = (ulong(p - P.pos0) * P.nkv + in.kvh) * 128u;
                v = float4(half4(((device const float4*)(kv_buf + row))[col4]));
            }
        }
        *(threadgroup float4*)(dst + r * KOLIBRI_ATTN_KV_STRIDE + col4 * 4u) = v;
    }
}

// Softmax in-place + diagonal rescale factor for one 8x16 sliding-window score tile (lanes 0..7 own rows 0..7).
static inline bool k_slide_softmax16(threadgroup float* sc_row, threadgroup float* dg, constant KolibriSlideParams& P,
                                     KSlideSmIn in, thread float& m, thread float& l) {
    bool my_rescale = false;
    if (in.lane < 8u) {
        const bool ok = in.lane < in.valid_t;
        const uint pos = P.pos0 + in.t0 + in.lane;
        const uint c_lo = pos + 1u > P.win ? pos + 1u - P.win : 0u;
        float mn = m;
        for (uint c = 0; c < 16u; ++c) {
            const uint p = in.c0 + c;
            if (ok && p >= c_lo && p <= pos) mn = max(mn, sc_row[c] * P.scale);
        }
        const float f = (m == -INFINITY) ? 0.0f : exp(m - mn);
        my_rescale = (m != -INFINITY) && (mn > m);
        float sum = 0.0f;
        for (uint c = 0; c < 16u; ++c) {
            const uint p = in.c0 + c;
            float w = 0.0f;
            if (ok && p >= c_lo && p <= pos) w = exp(sc_row[c] * P.scale - mn);
            sc_row[c] = w;
            sum += w;
        }
        m = mn;
        l = l * f + sum;
        dg[in.lane * 9u] = f;
    }
    return simd_any(my_rescale);
}

static inline void k_slide_store_out(device float* o, threadgroup float* stage, threadgroup const float* l_row,
                                     thread simdgroup_float8x8 (&acc)[16], KSlideSmIn at, uint nh, uint h) {
    for (uint j = 0; j < 16u; ++j) {
        simdgroup_store(acc[j], stage, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = 0; e < 2u; ++e) {
            const uint idx = at.lane + 32u * e, tt = idx >> 3u, col = j * 8u + (idx & 7u);
            if (tt >= at.valid_t) continue;
            const float lv = l_row[tt];
            o[(ulong(at.t0 + tt) * nh + h) * 128u + col] = lv > 0.0f ? stage[idx] / lv : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// FlashAttention-2 MMA prefill for sliding-window attention (BQ = 8, BK = 16, HD = 128, gqa <= 12).
// Grid: (ceil(nb, 8), nkv, 1), TG: (32 * gqa, 1, 1). KV tiles aligned to multiples of 16 for byte-identical cuts.
kernel void kolibri_sliding_prefill(device const float* q [[buffer(0)]], device const half* ring [[buffer(1)]],
                                    device const float* k_buf [[buffer(2)]], device const float* v_buf [[buffer(3)]],
                                    device float* o [[buffer(4)]], constant KolibriSlideParams& P [[buffer(5)]],
                                    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const uint gqa = P.nh / P.nkv, nt = gqa * 32u;
    const uint t0 = tg.x * 8u, valid_t = min(8u, P.nb - t0), kvh = tg.y, h = kvh * gqa + sg;
    threadgroup float sKV[16u * KOLIBRI_ATTN_KV_STRIDE], sS[12u * 8u * 16u], sDg[12u * 64u], sL[12u * 8u];
    threadgroup float *my_s = sS + sg * 128u, *my_dg = sDg + sg * 64u;
    my_dg[lane] = 0.0f, my_dg[lane + 32u] = 0.0f;
    simdgroup_float8x8 acc[16];
    for (uint j = 0; j < 16u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m = -INFINITY, l = 0.0f;

    const uint first_pos = P.pos0 + t0, last_pos = P.pos0 + t0 + valid_t - 1u;
    const uint c_start = (first_pos + 1u > P.win ? first_pos + 1u - P.win : 0u) & ~15u;
    const ulong q_stride = ulong(P.nh) * 128u;
    device const float* qh_base = q + (ulong(t0) * P.nh + h) * 128u;

    for (uint c0 = c_start; c0 <= last_pos; c0 += 16u) {
        k_slide_load_tile_f32(ring, k_buf, P, {c0, last_pos, kvh, tid, nt, false}, sKV);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k = 0; k < 128u; k += 8u) {
            simdgroup_float8x8 qa, kb0, kb1;
            simdgroup_load(qa, qh_base + k, q_stride);
            simdgroup_load(kb0, sKV + k, KOLIBRI_ATTN_KV_STRIDE, ulong2(0, 0), true);
            simdgroup_load(kb1, sKV + 8u * KOLIBRI_ATTN_KV_STRIDE + k, KOLIBRI_ATTN_KV_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, qa, kb0, s0);
            simdgroup_multiply_accumulate(s1, qa, kb1, s1);
        }
        simdgroup_store(s0, my_s, 16u);
        simdgroup_store(s1, my_s + 8u, 16u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const bool rescale = k_slide_softmax16(my_s + lane * 16u, my_dg, P, {c0, t0, valid_t, lane}, m, l);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        k_slide_load_tile_f32(ring, v_buf, P, {c0, last_pos, kvh, tid, nt, true}, sKV);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rescale) {
            simdgroup_float8x8 d;
            simdgroup_load(d, my_dg, 8u);
            for (uint j = 0; j < 16u; ++j) simdgroup_multiply(acc[j], d, acc[j]);
        }
        for (uint b = 0; b < 2u; ++b) {
            simdgroup_float8x8 p;
            simdgroup_load(p, my_s + b * 8u, 16u);
            for (uint j = 0; j < 16u; ++j) {
                simdgroup_float8x8 v;
                simdgroup_load(v, sKV + b * 8u * KOLIBRI_ATTN_KV_STRIDE + j * 8u, KOLIBRI_ATTN_KV_STRIDE);
                simdgroup_multiply_accumulate(acc[j], p, v, acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane < 8u) sL[sg * 8u + lane] = l;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    k_slide_store_out(o, my_dg, sL + sg * 8u, acc, {0u, t0, valid_t, lane}, P.nh, h);
}

// Cooperative NVFP4 decode of BK=16 cells into sKV[16][KOLIBRI_ATTN_KV_STRIDE] (128 threads = 1 block/thread).
static inline void k_sparse_decode_kv16(device const uchar* kv_nvfp4, device const int* cb, KSparseDecIn in,
                                        threadgroup float* sKV) {
    const uint c = in.tid >> 3u, blk = in.tid & 7u;
    threadgroup float* dst = sKV + c * KOLIBRI_ATTN_KV_STRIDE + blk * 16u;
    if (in.ci0 + c < in.ci_end) {
        const ulong kv_stride = ulong(2u * in.nkv) * KOLIBRI_NVFP4_HEAD_BYTES;
        device const uchar* row = kv_nvfp4 + ulong(cb[in.ci0 + c]) * kv_stride;
        k_nvfp4_decode16_f32(row + ulong((in.is_v ? in.nkv : 0u) + in.kvh) * KOLIBRI_NVFP4_HEAD_BYTES, blk, dst);
    } else {
        for (uint i = 0; i < 16u; ++i) dst[i] = 0.0f;
    }
}

// Softmax in-place over 16x16 sparse score tile (threads 0..15 own Q rows 0..15).
static inline void k_sparse_softmax16(KSparseSmBuf buf, uint gqa, uint valid_c, float scale, uint tid) {
    if (tid >= 16u) return;
    threadgroup float* sr = buf.sS + tid * 16u;
    if (tid >= gqa) {
        for (uint c = 0; c < 16u; ++c) sr[c] = 0.0f;
        buf.sDg[(tid >> 3u) * 64u + (tid & 7u) * 9u] = 1.0f;
        return;
    }
    float mn = buf.sM[tid];
    for (uint c = 0; c < valid_c; ++c) mn = max(mn, sr[c] * scale);
    const float f = (buf.sM[tid] == -INFINITY) ? 0.0f : exp(buf.sM[tid] - mn);
    float sum = 0.0f;
    for (uint c = 0; c < valid_c; ++c) {
        const float w = exp(sr[c] * scale - mn);
        sr[c] = w;
        sum += w;
    }
    for (uint c = valid_c; c < 16u; ++c) sr[c] = 0.0f;
    buf.sM[tid] = mn;
    buf.sL[tid] = buf.sL[tid] * f + sum;
    buf.sDg[(tid >> 3u) * 64u + (tid & 7u) * 9u] = f;
}

static inline void k_sparse_load_q(device const float* q, constant KolibriSparseParams& P, KSparseStoreIn at,
                                   threadgroup float* sQ, uint tid) {
    for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
        const uint r = idx >> 5u, col4 = idx & 31u;
        float4 v = float4(0.0f);
        if (r < at.gqa) v = ((device const float4*)(q + (ulong(at.b) * P.nh + at.kvh * at.gqa + r) * 128u))[col4];
        *(threadgroup float4*)(sQ + r * KOLIBRI_ATTN_KV_STRIDE + col4 * 4u) = v;
    }
}

static inline void k_sparse_pv_step(threadgroup const float* sS, threadgroup const float* sKV,
                                    threadgroup const float* sDg, bool rescale, uint sg,
                                    thread simdgroup_float8x8 (&acc)[8]) {
    const uint sg_m = sg >> 1u, sg_d = sg & 1u;
    if (rescale) {
        simdgroup_float8x8 d;
        simdgroup_load(d, sDg + sg_m * 64u, 8u);
        for (uint j = 0; j < 8u; ++j) simdgroup_multiply(acc[j], d, acc[j]);
    }
    for (uint bk = 0; bk < 2u; ++bk) {
        simdgroup_float8x8 pm;
        simdgroup_load(pm, sS + sg_m * 8u * 16u + bk * 8u, 16u);
        for (uint j = 0; j < 8u; ++j) {
            simdgroup_float8x8 vm;
            simdgroup_load(vm, sKV + bk * 8u * KOLIBRI_ATTN_KV_STRIDE + sg_d * 64u + j * 8u, KOLIBRI_ATTN_KV_STRIDE);
            simdgroup_multiply_accumulate(acc[j], pm, vm, acc[j]);
        }
    }
}

static inline void k_sparse_store_out(device float* out, constant KolibriSparseParams& P, threadgroup float* stage,
                                      threadgroup const float* sL, thread simdgroup_float8x8 (&acc)[8],
                                      KSparseStoreIn at) {
    const uint sg_m = at.sg >> 1u, sg_d = at.sg & 1u;
    for (uint j = 0; j < 8u; ++j) {
        simdgroup_store(acc[j], stage, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = 0; e < 2u; ++e) {
            const uint idx = at.lane + 32u * e, r = idx >> 3u, col = sg_d * 64u + j * 8u + (idx & 7u);
            const uint ql = sg_m * 8u + r;
            if (ql >= at.gqa) continue;
            const uint h = at.kvh * at.gqa + ql;
            if (P.parts == 1u) {
                const float lv = sL[ql];
                out[(ulong(at.b) * P.nh + h) * 128u + col] = lv > 0.0f ? stage[idx] / lv : 0.0f;
            } else {
                out[((ulong(at.b) * P.nh + h) * P.parts + at.part) * 130u + 2u + col] = stage[idx];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Gather sparse attention over NVFP4 K/V cells using cooperative decode + simdgroup_float8x8 MMA.
// Grid: (nb, nkv, parts), TG: (128, 1, 1) = 4 simdgroups (sg_m in 0..1, sg_d in 0..1). Supports gqa <= 16.
kernel void kolibri_sparse_attn(device const float* q [[buffer(0)]], device const uchar* kv_nvfp4 [[buffer(1)]],
                                device const int* cells [[buffer(2)]], device const int* n_cells [[buffer(3)]],
                                device float* out [[buffer(4)]], constant KolibriSparseParams& P [[buffer(5)]],
                                uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint b = tg.x, kvh = tg.y, part = tg.z, gqa = P.nh / P.nkv, nc = uint(n_cells[b]);
    const uint ci_start = P.parts > 1u ? part * KOLIBRI_SPARSE_PART_SZ : 0u;
    const uint ci_end = P.parts > 1u ? min(ci_start + KOLIBRI_SPARSE_PART_SZ, nc) : nc;
    if (P.parts > 1u && ci_start >= ci_end) {
        if (tid < gqa) {
            device float* dst = out + ((ulong(b) * P.nh + kvh * gqa + tid) * P.parts + part) * 130u;
            dst[0] = -INFINITY, dst[1] = 0.0f;
        }
        return;
    }

    threadgroup float sQ[16u * KOLIBRI_ATTN_KV_STRIDE], sKV[16u * KOLIBRI_ATTN_KV_STRIDE];
    threadgroup float sS[16u * 16u], sDg[2u * 64u], sM[16u], sL[16u], sOut[4u * 64u];
    const KSparseStoreIn at{b, kvh, part, gqa, sg, lane};
    k_sparse_load_q(q, P, at, sQ, tid);
    sDg[tid] = 0.0f;
    if (tid < 16u) sM[tid] = -INFINITY, sL[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_m = sg >> 1u, sg_d = sg & 1u;
    simdgroup_float8x8 acc[8];
    for (uint j = 0; j < 8u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    device const int* cb = cells + ulong(b) * P.max_cells;
    for (uint ci0 = ci_start; ci0 < ci_end; ci0 += 16u) {
        k_sparse_decode_kv16(kv_nvfp4, cb, {ci0, ci_end, kvh, P.nkv, tid, false}, sKV);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 st = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k = 0; k < 128u; k += 8u) {
            simdgroup_float8x8 qa, kb;
            simdgroup_load(qa, sQ + sg_m * 8u * KOLIBRI_ATTN_KV_STRIDE + k, KOLIBRI_ATTN_KV_STRIDE);
            simdgroup_load(kb, sKV + sg_d * 8u * KOLIBRI_ATTN_KV_STRIDE + k, KOLIBRI_ATTN_KV_STRIDE, ulong2(0, 0),
                           true);
            simdgroup_multiply_accumulate(st, qa, kb, st);
        }
        simdgroup_store(st, sS + sg_m * 8u * 16u + sg_d * 8u, 16u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        k_sparse_softmax16({sS, sM, sL, sDg}, gqa, min(16u, ci_end - ci0), P.scale, tid);
        k_sparse_decode_kv16(kv_nvfp4, cb, {ci0, ci_end, kvh, P.nkv, tid, true}, sKV);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        k_sparse_pv_step(sS, sKV, sDg, ci0 > ci_start, sg, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (P.parts > 1u && tid < gqa) {
        device float* dst = out + ((ulong(b) * P.nh + kvh * gqa + tid) * P.parts + part) * 130u;
        dst[0] = sM[tid], dst[1] = sL[tid];
    }
    k_sparse_store_out(out, P, sOut + sg * 64u, sL, acc, at);
}

// Join split-K attention parts (grid: nb x nh, TG: 32).
kernel void kolibri_attn_join(device const float* part_out [[buffer(0)]], device float* o [[buffer(1)]],
                              constant KolibriJoinParams& P [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const uint b = tg.x, h = tg.y;
    device const float* base = part_out + (ulong(b) * P.nh + h) * P.parts * 130u;
    float m = -INFINITY, l = 0.0f;
    float4 acc = float4(0.0f);
    for (uint p = 0; p < P.parts; ++p) {
        device const float* src = base + ulong(p) * 130u;
        const float mp = src[0], lp = src[1];
        if (!(lp > 0.0f)) continue;
        const float mn = max(m, mp);
        const float a = (m == -INFINITY) ? 0.0f : exp(m - mn);
        const float c = exp(mp - mn);
        l = l * a + lp * c;
        // Split-K part stride is 130 floats (520 bytes, 8 mod 16), so src + 2u is 8-byte aligned.
        acc = fma(float4(c), float4(((device const packed_float4*)(src + 2u))[lane]), acc * a);
        m = mn;
    }
    ((device float4*)(o + (ulong(b) * P.nh + h) * 128u))[lane] = l > 0.0f ? acc / l : float4(0.0f);
}
