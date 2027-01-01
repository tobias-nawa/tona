// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Kolibri 1.1 (kolibri1, arch/kolibri1) Metal kernels:
//   - NVFP4 (E2M1 + per-16 E4M3 scale) pack/unpack/dot matching tona::ref::nvfp4_round bit-for-bit
//   - Fused sandwich RMSNorm (y' = rmsnorm(y) * w_post; R += y'; xn = rmsnorm(R) * w_next)
//   - Sliding-window 513 attention over f16 ring cache (works for any chunk size nb, bit-identical cuts)
//   - Token-level indexed sparse attention (NVFP4 K/V sharing, raw-mean block-16 summaries, parallel pool/key scoring)
//   - Raw-logit sigmoid+bias MoE router (unrenormalized sigmoid weights) and ungated shared-expert sum
// Needs ops.metal and moe.metal.

constant float kKolibriE2M1Mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
constant float kKolibriE2M1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

static inline uchar k_e4m3_encode(float v) {
    if (!(v > 0.0f)) return 0;
    const float clamped = min(448.0f, max(v, 0x1p-9f));
    const int e = int((as_type<uint>(clamped) >> 23) & 0xffu) - 127;
    if (e < -6) {
        const int m = int(rint(clamped * 512.0f));
        return uchar(m >= 8 ? 8 : m);
    }
    const float step = as_type<float>(uint(e - 3 + 127) << 23);
    const float r = min(448.0f, rint(clamped / step) * step);
    const uint ru = as_type<uint>(r);
    const int re = int((ru >> 23) & 0xffu) - 127;
    const int man = int((ru >> 20) & 7u);
    const int code = ((re + 7) << 3) | man;
    return uchar(code > 0x7e ? 0x7e : code);
}

static inline float k_e4m3_decode(uchar code) {
    const int e = (code >> 3) & 15;
    const int m = code & 7;
    if (e == 0) return float(m) * 0x1p-9f;
    return as_type<float>((uint(e - 7 + 127) << 23) | (uint(m) << 20));
}

static inline uchar k_e2m1_encode(float x, float scale) {
    if (scale == 0.0f) return 0;
    const float a = min(fabs(x / scale), 6.0f);
    uchar mag = 0;
    if (a < 1.75f)
        mag = uchar(rint(a * 2.0f));
    else if (a <= 2.5f)
        mag = 4;
    else if (a < 3.5f)
        mag = 5;
    else if (a <= 5.0f)
        mag = 6;
    else
        mag = 7;
    return uchar((signbit(x) ? 8u : 0u) | mag);
}

static inline float k_e2m1_decode(uchar nib) { return kKolibriE2M1[nib & 15u]; }

static inline void k_nvfp4_pack16_dev(device const float* src, device uchar* dst_nib, device uchar* dst_scale) {
    float amax = 0.0f;
    for (int i = 0; i < 16; ++i) amax = max(amax, fabs(src[i]));
    const uchar sc = k_e4m3_encode(amax / 6.0f);
    const float scale = k_e4m3_decode(sc);
    *dst_scale = sc;
    for (int i = 0; i < 8; ++i) {
        const uchar lo = k_e2m1_encode(src[2 * i], scale);
        const uchar hi = k_e2m1_encode(src[2 * i + 1], scale);
        dst_nib[i] = uchar(lo | (hi << 4));
    }
}

static inline void k_nvfp4_pack_head_dev(device const float* src, device uchar* dst) {
    device uchar* scales = dst + 64;
    for (int b = 0; b < 8; ++b) k_nvfp4_pack16_dev(src + b * 16, dst + b * 8, scales + b);
}

static inline void k_nvfp4_pack16_thr(thread const float* src, device uchar* dst_nib, device uchar* dst_scale) {
    float amax = 0.0f;
    for (int i = 0; i < 16; ++i) amax = max(amax, fabs(src[i]));
    const uchar sc = k_e4m3_encode(amax / 6.0f);
    const float scale = k_e4m3_decode(sc);
    *dst_scale = sc;
    for (int i = 0; i < 8; ++i) {
        const uchar lo = k_e2m1_encode(src[2 * i], scale);
        const uchar hi = k_e2m1_encode(src[2 * i + 1], scale);
        dst_nib[i] = uchar(lo | (hi << 4));
    }
}

static inline float k_nvfp4_read_val(device const uchar* head, uint idx) {
    const uchar byte = head[idx >> 1];
    const uchar nib = (idx & 1u) ? uchar(byte >> 4) : uchar(byte & 0x0fu);
    return k_e2m1_decode(nib) * k_e4m3_decode(head[64u + (idx >> 4)]);
}

struct KolibriNormBufs {
    device float* Rr;
    device const float* y;
    device const float* wp;
    device const float* wn;
    device float* xn;
    uint row, tid, sg, lane;
};

static inline void k_sandwich_norm_v4(KolibriNormBufs b, constant KolibriNormParams& P, threadgroup float* tmp) {
    const uint d4 = P.d >> 2u;
    device float4* R4 = (device float4*)b.Rr;
    float4 rv[4];
    float ss_r = 0.0f;
    if (P.has_y) {
        device const float4* y4 = (device const float4*)(b.y + ulong(b.row) * P.d);
        device const float4* wp4 = (device const float4*)b.wp;
        float4 yv[4];
        float ss_y = 0.0f;
        for (uint k = 0u, i = b.tid; i < d4; i += 256u, ++k) yv[k] = y4[i], ss_y += dot(yv[k], yv[k]);
        const float ys = 1.0f / sqrt(tg_sum(ss_y, tmp, b.tid, b.sg, b.lane) / float(P.d) + P.eps);
        for (uint k = 0u, i = b.tid; i < d4; i += 256u, ++k) {
            rv[k] = R4[i] + yv[k] * ys * wp4[i];
            R4[i] = rv[k], ss_r += dot(rv[k], rv[k]);
        }
    } else if (P.has_next) {
        for (uint k = 0u, i = b.tid; i < d4; i += 256u, ++k) rv[k] = R4[i], ss_r += dot(rv[k], rv[k]);
    }
    if (P.has_next) {
        const float rs = 1.0f / sqrt(tg_sum(ss_r, tmp, b.tid, b.sg, b.lane) / float(P.d) + P.eps);
        device const float4* wn4 = (device const float4*)b.wn;
        device float4* x4 = (device float4*)(b.xn + ulong(b.row) * P.d);
        for (uint k = 0u, i = b.tid; i < d4; i += 256u, ++k) x4[i] = rv[k] * rs * wn4[i];
    }
}

// Fused sandwich RMSNorm: optionally R += rmsnorm(y) * w_post, then optionally xn = rmsnorm(R) * w_next.
kernel void kolibri_sandwich_norm(device float* R [[buffer(0)]], device const float* y [[buffer(1)]],
                                  device const float* w_post [[buffer(2)]], device const float* w_next [[buffer(3)]],
                                  device float* xn [[buffer(4)]], constant KolibriNormParams& P [[buffer(5)]],
                                  uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[8];
    device float* Rr = R + ulong(row) * P.d;
    if ((P.d & 3u) == 0u && P.d <= 4096u) {
        k_sandwich_norm_v4({Rr, y, w_post, w_next, xn, row, tid, sg, lane}, P, tmp);
        return;
    }
    if (P.has_y) {
        device const float* yr = y + ulong(row) * P.d;
        float ss = 0.0f;
        for (uint i = tid; i < P.d; i += 256) ss += yr[i] * yr[i];
        const float y_scale = 1.0f / sqrt(tg_sum(ss, tmp, tid, sg, lane) / float(P.d) + P.eps);
        for (uint i = tid; i < P.d; i += 256) Rr[i] += yr[i] * y_scale * w_post[i];
    }
    if (P.has_next) {
        float ss = 0.0f;
        for (uint i = tid; i < P.d; i += 256) ss += Rr[i] * Rr[i];
        const float r_scale = 1.0f / sqrt(tg_sum(ss, tmp, tid, sg, lane) / float(P.d) + P.eps);
        device float* xr = xn + ulong(row) * P.d;
        for (uint i = tid; i < P.d; i += 256) xr[i] = Rr[i] * r_scale * w_next[i];
    }
}

// Exact raw-mean block-16 summaries for blocks completing inside [pos0, pos0 + nb); reads raw_k0 for p < pos0
kernel void kolibri_blk_summary(device const float* k_buf [[buffer(0)]], device const float* raw_k0 [[buffer(1)]],
                                device uchar* blk_sum [[buffer(2)]], constant KolibriKvPackParams& P [[buffer(3)]],
                                uint bi [[thread_position_in_grid]]) {
    if (bi >= P.n_blks) return;
    const uint blk = P.blk0 + bi, start = blk * P.pblk;
    const float inv = 1.0f / float(P.pblk);
    float mean[128];
    for (uint i = 0; i < 128u; ++i) {
        float acc = 0.0f;
        for (uint j = 0; j < P.pblk; ++j) {
            const uint p = start + j;
            acc += p < P.pos0 ? raw_k0[(p % P.raw_cap) * 128u + i] : k_buf[ulong(p - P.pos0) * P.nkv * 128u + i];
        }
        mean[i] = acc * inv;
    }
    device uchar* dst = blk_sum + ulong(blk) * KOLIBRI_NVFP4_HEAD_BYTES;
    for (int b = 0; b < 8; ++b) k_nvfp4_pack16_thr(mean + b * 16, dst + b * 8, dst + 64 + b);
}

// Pack K and V of [pos0, pos0 + nb) to NVFP4 and update raw_k0 ring with the last min(nb, raw_cap) head-0 keys
kernel void kolibri_kv_pack_nvfp4(device const float* k_buf [[buffer(0)]], device const float* v_buf [[buffer(1)]],
                                  device uchar* kv_nvfp4 [[buffer(2)]], device float* raw_k0 [[buffer(3)]],
                                  constant KolibriKvPackParams& P [[buffer(4)]], uint idx [[thread_position_in_grid]]) {
    if (idx >= P.nb * P.nkv) return;
    const uint b = idx / P.nkv, h = idx % P.nkv, pos = P.pos0 + b;
    const ulong kv_stride = ulong(2u * P.nkv) * KOLIBRI_NVFP4_HEAD_BYTES;
    device uchar* row = kv_nvfp4 + ulong(pos) * kv_stride;
    device const float* kh = k_buf + (ulong(b) * P.nkv + h) * 128u;
    device const float* vh = v_buf + (ulong(b) * P.nkv + h) * 128u;
    k_nvfp4_pack_head_dev(kh, row + ulong(h) * KOLIBRI_NVFP4_HEAD_BYTES);
    k_nvfp4_pack_head_dev(vh, row + ulong(P.nkv + h) * KOLIBRI_NVFP4_HEAD_BYTES);
    const uint n_raw = min(P.nb, P.raw_cap);
    if (h == 0u && b >= P.nb - n_raw) {
        device float* dst = raw_k0 + ulong(pos % P.raw_cap) * 128u;
        for (uint i = 0; i < 128u; ++i) dst[i] = kh[i];
    }
}

// Pack the first n_route Q heads per token to NVFP4 for indexer routing
kernel void kolibri_q_route_pack(device const float* q [[buffer(0)]], device uchar* q_route [[buffer(1)]],
                                 constant KolibriSparseParams& P [[buffer(2)]], uint idx [[thread_position_in_grid]]) {
    if (idx >= P.nb * P.n_route) return;
    const uint b = idx / P.n_route, h = idx % P.n_route;
    device const float* qh = q + (ulong(b) * P.nh + h) * 128u;
    device uchar* dst = q_route + (ulong(b) * P.n_route + h) * KOLIBRI_NVFP4_HEAD_BYTES;
    k_nvfp4_pack_head_dev(qh, dst);
}

// Unpack n_route Q-route NVFP4 heads into threadgroup float[KOLIBRI_ROUTE_MAX][128] once per TG
static inline void k_unpack_qroute_tg(device const uchar* qr, uint n_route, threadgroup float sQ[][128], uint tid) {
    const uint total = n_route * 128u;
    for (uint idx = tid; idx < total; idx += 256u) {
        const uint h = idx >> 7u, d = idx & 127u;
        sQ[h][d] = k_nvfp4_read_val(qr + ulong(h) * KOLIBRI_NVFP4_HEAD_BYTES, d);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Score one NVFP4 key against all n_route unpacked Q-route heads in TG memory (decodes k0 once instead of n_route
// times)
static inline float k_route_score_tg(threadgroup const float sQ[][128], uint n_route, device const uchar* k0,
                                     float inv) {
    float acc[KOLIBRI_ROUTE_MAX];
    for (uint h = 0; h < n_route; ++h) acc[h] = 0.0f;
    for (uint blk = 0; blk < 8u; ++blk) {
        const float sc = k_e4m3_decode(k0[64u + blk]);
        const uchar b0 = k0[blk * 8u + 0u], b1 = k0[blk * 8u + 1u];
        const uchar b2 = k0[blk * 8u + 2u], b3 = k0[blk * 8u + 3u];
        const uchar b4 = k0[blk * 8u + 4u], b5 = k0[blk * 8u + 5u];
        const uchar b6 = k0[blk * 8u + 6u], b7 = k0[blk * 8u + 7u];
        const float4 k4_0 =
            float4(kKolibriE2M1[b0 & 15u], kKolibriE2M1[b0 >> 4], kKolibriE2M1[b1 & 15u], kKolibriE2M1[b1 >> 4]) * sc;
        const float4 k4_1 =
            float4(kKolibriE2M1[b2 & 15u], kKolibriE2M1[b2 >> 4], kKolibriE2M1[b3 & 15u], kKolibriE2M1[b3 >> 4]) * sc;
        const float4 k4_2 =
            float4(kKolibriE2M1[b4 & 15u], kKolibriE2M1[b4 >> 4], kKolibriE2M1[b5 & 15u], kKolibriE2M1[b5 >> 4]) * sc;
        const float4 k4_3 =
            float4(kKolibriE2M1[b6 & 15u], kKolibriE2M1[b6 >> 4], kKolibriE2M1[b7 & 15u], kKolibriE2M1[b7 >> 4]) * sc;
        const uint base = blk * 4u;
        for (uint h = 0; h < n_route; ++h) {
            threadgroup const float4* qh = (threadgroup const float4*)sQ[h] + base;
            acc[h] += dot(k4_0, qh[0]) + dot(k4_1, qh[1]) + dot(k4_2, qh[2]) + dot(k4_3, qh[3]);
        }
    }
    float total = 0.0f;
    for (uint h = 0; h < n_route; ++h) total += max(acc[h], 0.0f);
    return total * inv;
}

// Score candidate block summaries for pool-source layers (grid: ceil(max_blk, 256) x nb)
kernel void kolibri_pool_score(device const uchar* q_route [[buffer(0)]], device const uchar* blk_sum [[buffer(1)]],
                               device float* scores [[buffer(2)]], constant KolibriSparseParams& P [[buffer(3)]],
                               uint2 gid [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sQ[KOLIBRI_ROUTE_MAX][128];
    const uint bi = gid.x, b = gid.y;
    if (b >= P.nb) return;
    const uint n = P.pos0 + b + 1u;
    if (n <= P.pblks * P.pblk) return;
    device const uchar* qr = q_route + ulong(b) * P.n_route * KOLIBRI_NVFP4_HEAD_BYTES;
    k_unpack_qroute_tg(qr, P.n_route, sQ, tid);
    const uint n_full = n / P.pblk;
    if (bi > n_full) return;
    device float* sc = scores + ulong(b) * P.max_ctx;
    if (bi == n_full) {
        sc[bi] = (n % P.pblk == 0u) ? -INFINITY : 0.0f;
        return;
    }
    sc[bi] = k_route_score_tg(sQ, P.n_route, blk_sum + ulong(bi) * KOLIBRI_NVFP4_HEAD_BYTES, P.inv);
}

// Order-preserving float -> uint32 bijection (-0.0f canonicalized to +0.0f); larger float -> larger uint32
static inline uint k_float_key(float v) {
    const uint u = as_type<uint>(v == 0.0f ? 0.0f : v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// 256-thread inclusive prefix sum across 8 simdgroups; writes total to *out_total when tid == 255
static inline uint tg256_scan_incl(uint val, threadgroup uint* sg_tot, uint sg, uint lane) {
    const uint s = simd_prefix_inclusive_sum(val);
    if (lane == 31u) sg_tot[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint ex = simd_prefix_exclusive_sum(lane < 8u ? sg_tot[lane] : 0u);
        sg_tot[lane] = lane < 8u ? ex : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s + sg_tot[sg];
}

struct KolibriRadixScratch {
    threadgroup atomic_uint* hist;
    threadgroup uint* sg_tot;
    threadgroup uint* meta;
};

struct KolibriTgId {
    uint tid, sg, lane;
};

struct KolibriRadixRange {
    uint start, end, want;
};

// Exact 4-pass 8-bit radix top-k threshold finder over sc[start..end) ignoring <= -INFINITY.
// Writes (thresh_key, rem_eq, n_valid) to s.meta[0..2].
static inline void tg256_radix_topk(device const float* sc, KolibriRadixRange r, KolibriRadixScratch s,
                                    KolibriTgId id) {
    uint prefix = 0u, rem = r.want;
    for (int pass = 0; pass < 4; ++pass) {
        const uint shift = uint(24 - pass * 8);
        const uint mask = pass == 0 ? 0u : (~0u << (shift + 8u));
        atomic_store_explicit(&s.hist[id.tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = r.start + id.tid; j < r.end; j += 256u) {
            const float v = sc[j];
            if (v > -INFINITY) {
                const uint k = k_float_key(v);
                if ((k & mask) == prefix)
                    atomic_fetch_add_explicit(&s.hist[(k >> shift) & 0xffu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint rev = 255u - id.tid;
        const uint c = atomic_load_explicit(&s.hist[rev], memory_order_relaxed);
        const uint incl = tg256_scan_incl(c, s.sg_tot, id.sg, id.lane);
        const uint excl = incl - c;
        if (pass == 0 && id.tid == 255u) s.meta[2] = incl;
        if (excl < rem && incl >= rem) s.meta[0] = rev, s.meta[1] = rem - excl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (pass == 0 && s.meta[2] <= r.want) {
            if (id.tid == 0u) s.meta[0] = 0u, s.meta[1] = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return;
        }
        prefix |= (s.meta[0] << shift);
        rem = s.meta[1];
    }
    if (id.tid == 0u) s.meta[0] = prefix, s.meta[1] = rem;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Decide whether element `idx < end` belongs to the top-k (strictly > thresh, or == thresh within rem_eq).
static inline bool k_radix_take(device const float* sc, uint idx, uint end, KolibriRadixScratch s, KolibriTgId id,
                                thread uint& eq_base) {
    const bool valid = idx < end && sc[idx] > -INFINITY;
    const uint k = valid ? k_float_key(sc[idx]) : 0u;
    const bool take_all = s.meta[2] <= s.meta[4];
    const bool eq = !take_all && valid && k == s.meta[0];
    const uint eq_incl = tg256_scan_incl(eq ? 1u : 0u, s.sg_tot, id.sg, id.lane);
    if (id.tid == 255u) s.meta[3] = eq_incl;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool take = take_all ? valid : (valid && (k > s.meta[0] || (eq && eq_base + eq_incl - 1u < s.meta[1])));
    eq_base += s.meta[3];
    return take;
}

// Select top pool_blocks into pool_mask[b] (1 threadgroup of 256 per token)
kernel void kolibri_pool_select(device float* scores [[buffer(0)]], device uchar* pool_mask [[buffer(1)]],
                                constant KolibriSparseParams& P [[buffer(2)]], uint b [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint sg_tot[32], meta[5];
    const uint n = P.pos0 + b + 1u, n_blk = n / P.pblk + 1u;
    device uchar* pm = pool_mask + ulong(b) * P.max_blk;
    if (n <= P.pblks * P.pblk) {
        for (uint i = tid; i < n_blk; i += 256u) pm[i] = 1;
        return;
    }
    device const float* sc = scores + ulong(b) * P.max_ctx;
    const uint want = min(P.pblks, n_blk);
    if (tid == 0u) meta[4] = want;
    const KolibriRadixScratch rs{hist, sg_tot, meta};
    const KolibriTgId id{tid, sg, lane};
    tg256_radix_topk(sc, {0u, n_blk, want}, rs, id);
    uint eq_base = 0u;
    for (uint base = 0u; base < n_blk; base += 256u) {
        const uint i = base + tid;
        const bool take = k_radix_take(sc, i, n_blk, rs, id, eq_base);
        if (i < n_blk) pm[i] = take ? 1 : 0;
    }
}

// Score candidate keys j in [N_SINK, n - N_RECENT) belonging to selected pool blocks (grid: ceil(max_n, 256) x nb)
kernel void kolibri_key_score(device const uchar* q_route [[buffer(0)]], device const uchar* kv_nvfp4 [[buffer(1)]],
                              device const uchar* pool_mask [[buffer(2)]], device float* scores [[buffer(3)]],
                              constant KolibriSparseParams& P [[buffer(4)]], uint2 gid [[thread_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sQ[KOLIBRI_ROUTE_MAX][128];
    const uint j = gid.x, b = gid.y;
    if (b >= P.nb) return;
    const uint n = P.pos0 + b + 1u;
    if (n <= P.topk + KOLIBRI_SINK + KOLIBRI_RECENT) return;
    device const uchar* qr = q_route + ulong(b) * P.n_route * KOLIBRI_NVFP4_HEAD_BYTES;
    k_unpack_qroute_tg(qr, P.n_route, sQ, tid);
    if (j >= n) return;
    device float* sc = scores + ulong(b) * P.max_ctx;
    if (j < KOLIBRI_SINK || j >= n - KOLIBRI_RECENT) {
        sc[j] = -INFINITY;
        return;
    }
    device const uchar* pm = pool_mask + ulong(b) * P.max_blk;
    if (!pm[j / P.pblk]) {
        sc[j] = -INFINITY;
        return;
    }
    const ulong kv_stride = ulong(2u * P.nkv) * KOLIBRI_NVFP4_HEAD_BYTES;
    sc[j] = k_route_score_tg(sQ, P.n_route, kv_nvfp4 + ulong(j) * kv_stride, P.inv);
}

// Select sinks + top-k scored keys + recent keys into cells[b] and write n_cells[b] (1 TG of 256 per token)
kernel void kolibri_key_select(device float* scores [[buffer(0)]], device int* cells [[buffer(1)]],
                               device int* n_cells [[buffer(2)]], constant KolibriSparseParams& P [[buffer(3)]],
                               uint b [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint sg_tot[32], meta[6];
    const uint n = P.pos0 + b + 1u;
    device int* cb = cells + ulong(b) * P.max_cells;
    if (n <= P.topk + KOLIBRI_SINK + KOLIBRI_RECENT) {
        for (uint j = tid; j < n; j += 256u) cb[j] = int(j);
        if (tid == 0u) n_cells[b] = int(n);
        return;
    }
    if (tid < KOLIBRI_SINK) cb[tid] = int(tid);
    device const float* sc = scores + ulong(b) * P.max_ctx;
    const uint end_j = n - KOLIBRI_RECENT;
    if (tid == 0u) meta[4] = P.topk;
    const KolibriRadixScratch rs{hist, sg_tot, meta};
    const KolibriTgId id{tid, sg, lane};
    tg256_radix_topk(sc, {KOLIBRI_SINK, end_j, P.topk}, rs, id);
    uint eq_base = 0u, out_n = KOLIBRI_SINK;
    for (uint base = KOLIBRI_SINK; base < end_j; base += 256u) {
        const uint j = base + tid;
        const bool take = k_radix_take(sc, j, end_j, rs, id, eq_base);
        const uint tk_incl = tg256_scan_incl(take ? 1u : 0u, sg_tot, sg, lane);
        if (tid == 255u) meta[5] = tk_incl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (take) cb[out_n + tk_incl - 1u] = int(j);
        out_n += meta[5];
    }
    if (tid < KOLIBRI_RECENT) cb[out_n + tid] = int(end_j + tid);
    if (tid == 0u) n_cells[b] = int(out_n + KOLIBRI_RECENT);
}

// Raw-logit sigmoid+bias router: top n_used by (logit + bias), weights = sigmoid(logit), NOT renormalized.
// Uses n_used simd_max + simdgroup-reduce passes (tie-break: lowest index) with TG = ceil(n_expert, 32) * 32.
kernel void kolibri_route_sig_raw(device const float* logits [[buffer(0)]], device const float* bias [[buffer(1)]],
                                  device int* ids [[buffer(2)]], device float* weights [[buffer(3)]],
                                  device atomic_uint* nan_count [[buffer(4)]], constant RouteParams& P [[buffer(5)]],
                                  uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    logits += t * P.n_expert, ids += t * P.n_used, weights += t * P.n_used;
    threadgroup float sg_val[32];
    threadgroup uint sg_idx[32];
    const uint n_sg = (P.n_expert + 31u) >> 5u;
    const float l = clean_logit(logits, tid, P.n_expert, nan_count);
    float ke = tid < P.n_expert ? l + bias[tid] : -INFINITY;
    for (uint s = 0u; s < P.n_used; ++s) {
        const float sm = simd_max(ke);
        const uint cand = (ke == sm && sm > -INFINITY) ? tid : 0xffffffffu;
        const uint win_tid = simd_min(cand);
        if (lane == 0u) sg_val[sg] = sm, sg_idx[sg] = win_tid;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float v = lane < n_sg ? sg_val[lane] : -INFINITY;
            const uint i = lane < n_sg ? sg_idx[lane] : 0xffffffffu;
            const float gm = simd_max(v);
            const uint gi = simd_min((v == gm && gm > -INFINITY) ? i : 0xffffffffu);
            if (lane == 0u) sg_idx[0] = gi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint best = sg_idx[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == best) {
            ids[s] = int(tid);
            weights[s] = sigmoidf(l);
            ke = -INFINITY;
        }
    }
}

// Ungated MoE sum: y[t][j] = sum_s weights[t][s] * out[t][s][j] + shared_out[t][j] (float4 vectorized)
kernel void kolibri_moe_sum(device const float* out [[buffer(0)]], device const float* weights [[buffer(1)]],
                            device const float* shared_out [[buffer(2)]], device float* y [[buffer(3)]],
                            constant SumParams& P [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    const uint d4 = P.d >> 2u;
    if (i >= d4 * P.nb) return;
    const uint t = i / d4, j4 = i % d4;
    float4 acc = float4(0.0f);
    for (uint s = 0; s < P.n_used; ++s) {
        const ulong off = ulong(t * P.n_used + s) * d4 + j4;
        acc = fma(float4(weights[t * P.n_used + s]), ((device const float4*)out)[off], acc);
    }
    ((device float4*)y)[i] = acc + ((device const float4*)shared_out)[i];
}
