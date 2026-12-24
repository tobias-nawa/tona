// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Variants of the Ministral 3 prefill attention (attend_prefill_128_g4_f16: GQA 4, HD 128, FP16 cache), timed alone
// in tests/test_attend_prefill_g4.mm. Today's kernel reaches 2.7 TFLOPS of 10.6 at depth 45K
// (research/measurements/2026-12-24-mac-ministral-prefill-depth.md); the variants follow what other Apple GPU
// attention kernels do differently: Q read once per threadgroup instead of once per key tile, larger key tiles with
// the cache staged as half (metal-flash-attention: 128 keys, llama.cpp flash_attn_ext: 64), S and P in registers.
// Needs attend_prefill.metal and attend_prefill_f16.metal.

// v1: today's kernel with Q in float registers, loaded once. The products and their order are those of qk_tile_f,
// so the output is bit for bit today's.
template <uint BK, uint KV_STRIDE>
static inline void qk_reg_f(thread const simdgroup_float8x8 (&qr)[16], threadgroup const float* kv_col,
                            threadgroup float* sc_out) {
    constexpr uint BK8 = BK / 8;
    simdgroup_float8x8 s[BK8];
    for (uint b = 0; b < BK8; ++b) s[b] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    for (uint k = 0; k < 16u; ++k) {
        for (uint b = 0; b < BK8; ++b) {
            simdgroup_float8x8 kb;
            simdgroup_load(kb, kv_col + b * 8 * KV_STRIDE + k * 8, KV_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s[b], qr[k], kb, s[b]);
        }
    }
    for (uint b = 0; b < BK8; ++b) simdgroup_store(s[b], sc_out + b * 8, BK);
}

kernel void attend_prefill_g4_v1(device const float* q [[buffer(0)]], device const void* kc [[buffer(1)]],
                                 device const void* vc [[buffer(2)]], device float* o [[buffer(3)]],
                                 constant AttnPParams& P [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint H = 4, HD = 128, BK = 16, KV_STRIDE = HD + 8, HD8 = 16;
    threadgroup float kv[BK * KV_STRIDE];
    threadgroup float sc[8 * 8 * BK];
    threadgroup float dg[8 * 64];

    const uint t_tg = P.t_base + tg.x * 16, valid_tg = min(16u, P.nb - t_tg);
    const uint sg_t = sg >> 2, t0 = t_tg + sg_t * 8;
    const uint valid_t = t0 < P.nb ? min(8u, P.nb - t0) : 0u;
    const uint kvh = tg.y, group = P.nh / P.nkv, h_in_kv = tg.z * H + (sg & 3u);
    const bool active = (h_in_kv < group) && (valid_t > 0u);
    const uint h = kvh * group + h_in_kv, last_pos = P.pos0 + t_tg + valid_tg - 1;
    const ulong kv_row = ulong(P.nkv) * HD;
    const float scale_log2e = P.scale * 1.4426950408889634f;

    threadgroup float* sc_sg = sc + sg * 8 * BK;
    threadgroup float* dg_sg = dg + sg * 64;
    dg_sg[lane] = 0.f;
    dg_sg[lane + 32] = 0.f;

    float m = -INFINITY, l = 0.f;
    simdgroup_float8x8 acc[HD8], qr[HD8];
    for (uint j = 0; j < HD8; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    device const float* qh = q + ulong(t0) * P.q_row + h * HD;
    if (active)
        for (uint k = 0; k < HD8; ++k) simdgroup_load(qr[k], qh + k * 8, P.q_row);

    for (uint c0 = 0; c0 <= last_pos; c0 += BK) {
        load_kv_tile_f<HD, BK, KV_STRIDE, 256, true>(kc, kv, KvLoad{c0, last_pos, kvh, tid, kv_row});
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) qk_reg_f<BK, KV_STRIDE>(qr, kv, sc_sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        load_kv_tile_f<HD, BK, KV_STRIDE, 256, true>(vc, kv, KvLoad{c0, last_pos, kvh, tid, kv_row});
        bool any_rescale = false;
        if (active) {
            const uint r = lane >> 2;
            const SoftmaxIn si{c0, P.pos0 + t0 + r, lane, r < valid_t, scale_log2e};
            any_rescale = softmax_tile_f<BK>(sc_sg + r * BK, dg_sg, si, m, l);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) pv_tile_f<HD8, BK, KV_STRIDE>(any_rescale, dg_sg, sc_sg, kv, acc);
        if (c0 + BK <= last_pos) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active) return;
    if ((lane & 3u) == 0u) sc_sg[lane >> 2] = l;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    store_out<false, HD, HD8>(P, OutIo{q, o, dg_sg, sc_sg}, acc, OutAt{t0, valid_t, h, 0, lane});
}

// v2, v3: key tiles of BK = 32 or 64 staged as half, Q in half registers loaded once, S and P in registers with the
// 4-lane softmax of attend_prefill_f16.metal (softmax_reg_dg). The rescale points of the online softmax move with BK
// and Q and P are rounded to half, so the output differs from today's within rounding.
template <uint BK>
static inline void load_kv_tile_hh(device const half* src, threadgroup half* dst, KvLoad a) {
    constexpr uint HD4 = 32u, KV_STRIDE = 136u;
    for (uint idx = a.tid; idx < BK * HD4; idx += 256u) {
        const uint r = idx >> 5u, col4 = idx & 31u, c = a.c0 + r;
        half4 v = half4(0.h);
        if (c <= a.last_pos) v = *(device const half4*)(src + ulong(c) * a.kv_row + a.kvh * 128u + col4 * 4u);
        *(threadgroup half4*)(dst + r * KV_STRIDE + col4 * 4u) = v;
    }
}

template <uint BK8, uint KV_STRIDE>
static inline void qk_reg_h(thread const simdgroup_half8x8 (&qa)[16], threadgroup const half* kv_col,
                            thread simdgroup_float8x8 (&s)[BK8]) {
    for (uint b = 0; b < BK8; ++b) s[b] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    for (uint k = 0; k < 16u; ++k) {
        for (uint b = 0; b < BK8; ++b) {
            simdgroup_half8x8 kb;
            simdgroup_load(kb, kv_col + b * 8 * KV_STRIDE + k * 8, KV_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s[b], qa[k], kb, s[b]);
        }
    }
}

struct G4Io {
    device const float* q;
    device const half* kc;
    device const half* vc;
    device float* o;
};

struct G4Ids {
    uint3 tg;
    uint tid, sg, lane;
};

struct G4Tg {
    threadgroup half* kv;
    threadgroup float* dg;
    threadgroup float* l;
};

template <uint BK>
static inline void attend_g4_h(G4Io io, constant AttnPParams& P, G4Ids id, G4Tg tgm) {
    constexpr uint H = 4u, HD = 128u, BK8 = BK / 8u, KV_STRIDE = 136u, HD8 = 16u;
    device const float* q = io.q;
    device const half* kc = io.kc;
    device const half* vc = io.vc;
    device float* o = io.o;
    const uint3 tg = id.tg;
    const uint tid = id.tid, sg = id.sg, lane = id.lane;
    threadgroup half* kv_tg = tgm.kv;
    threadgroup float* dg = tgm.dg;
    threadgroup float* l_tg = tgm.l;
    const uint t_tg = P.t_base + tg.x * 16u, valid_tg = min(16u, P.nb - t_tg);
    const uint t0 = t_tg + (sg >> 2u) * 8u, valid_t = t0 < P.nb ? min(8u, P.nb - t0) : 0u;
    const uint kvh = tg.y, group = P.nh / P.nkv, h_in_kv = tg.z * H + (sg & 3u);
    const bool active = (h_in_kv < group) && (valid_t > 0u);
    const uint h = kvh * group + h_in_kv, last_pos = P.pos0 + t_tg + valid_tg - 1u;
    const ulong kv_row = ulong(P.nkv) * HD;
    const uint fm = uint(mma_fm(ushort(lane))), fn = uint(mma_fn(ushort(lane)));
    const bool row_ok = active && (fm < valid_t);
    const RegSmIn base{0u, 0u, P.pos0 + t0 + fm, fm, fn, row_ok, P.scale * 1.4426950408889634f};

    threadgroup float* dg_sg = dg + sg * 64u;
    dg_sg[lane] = 0.f;
    dg_sg[lane + 32u] = 0.f;

    simdgroup_float8x8 acc[HD8];
    for (uint j = 0; j < HD8; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    simdgroup_half8x8 qa[HD8];
    device const float* qr = q + ulong(row_ok ? t0 + fm : t0) * P.q_row + h * HD;
    for (uint k = 0; k < HD8; ++k) {
        const float2 qv = row_ok ? *(device const float2*)(qr + k * 8u + fn) : float2(0.f);
        qa[k].thread_elements()[0] = half(qv.x);
        qa[k].thread_elements()[1] = half(qv.y);
    }
    float m = -INFINITY, l = 0.f;

    for (uint c0 = 0; c0 <= last_pos; c0 += BK) {
        load_kv_tile_hh<BK>(kc, kv_tg, KvLoad{c0, last_pos, kvh, tid, kv_row});
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 s[BK8];
        if (active) qk_reg_h<BK8, KV_STRIDE>(qa, kv_tg, s);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        load_kv_tile_hh<BK>(vc, kv_tg, KvLoad{c0, last_pos, kvh, tid, kv_row});
        simdgroup_half8x8 pm[BK8];
        bool any_rescale = false;
        if (active) {
            RegSmIn in = base;
            in.c0 = c0;
            any_rescale = softmax_reg_dg<BK8>(s, in, dg_sg, m, l, pm);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) pv_reg_h<HD8, BK8, KV_STRIDE>(any_rescale, dg_sg, pm, kv_tg, acc);
        if (c0 + BK <= last_pos) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active) return;
    if (fn == 0u) l_tg[sg * 8u + fm] = l;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    store_out_plain_128(o, OutPlainAt{P.o_row, t0, valid_t, h, lane}, dg_sg, l_tg + sg * 8u, acc);
}

#define ATTEND_G4_H(NAME, BK)                                                                              \
    kernel void NAME(device const float* q [[buffer(0)]], device const half* kc [[buffer(1)]],             \
                     device const half* vc [[buffer(2)]], device float* o [[buffer(3)]],                   \
                     constant AttnPParams& P [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],     \
                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
                     uint lane [[thread_index_in_simdgroup]]) {                                            \
        threadgroup half kv_tg[BK * 136u];                                                                 \
        threadgroup float dg[8 * 64];                                                                      \
        threadgroup float l_tg[8 * 8];                                                                     \
        attend_g4_h<BK>(G4Io{q, kc, vc, o}, P, G4Ids{tg, tid, sg, lane}, G4Tg{kv_tg, dg, l_tg});           \
    }

ATTEND_G4_H(attend_prefill_g4_v2, 32u)
ATTEND_G4_H(attend_prefill_g4_v3, 64u)

// v4: the structure of v2 in float (key tiles of 32 staged as float, Q, S and P in float registers): today's
// precision, the rescale points of the online softmax move from every 16 to every 32 keys
template <uint BK8>
static inline bool softmax_reg_f(thread const simdgroup_float8x8 (&s)[BK8], RegSmIn in, threadgroup float* dg,
                                 thread float& m, thread float& l, thread simdgroup_float8x8 (&pm)[BK8]) {
    float mn = m, sc0[BK8], sc1[BK8];
    for (uint b = 0; b < BK8; ++b) {
        const uint ca = in.c0 + b * 8u + in.fn;
        sc0[b] = reg_sm_score(s[b].thread_elements()[0], ca, in);
        sc1[b] = reg_sm_score(s[b].thread_elements()[1], ca + 1u, in);
        mn = max(mn, max(sc0[b], sc1[b]));
    }
    mn = max(mn, simd_shuffle_xor(mn, 1));
    mn = max(mn, simd_shuffle_xor(mn, 8));
    const float f = (m == -INFINITY) ? 0.0f : fast::exp2(m - mn);
    const bool my_rescale = (m != -INFINITY) && (mn > m);
    float sum = 0.f;
    for (uint b = 0; b < BK8; ++b) {
        const float p0 = sc0[b] > -INFINITY ? fast::exp2(sc0[b] - mn) : 0.f;
        const float p1 = sc1[b] > -INFINITY ? fast::exp2(sc1[b] - mn) : 0.f;
        pm[b].thread_elements()[0] = p0;
        pm[b].thread_elements()[1] = p1;
        sum += p0 + p1;
    }
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 8);
    m = mn;
    l = l * f + sum;
    if (in.fn == 0u) dg[in.fm * 9u] = f;
    return simd_any(my_rescale);
}

template <uint BK8, uint KV_STRIDE>
static inline void qk_reg_ff(thread const simdgroup_float8x8 (&qr)[16], threadgroup const float* kv_col,
                             thread simdgroup_float8x8 (&s)[BK8]) {
    for (uint b = 0; b < BK8; ++b) s[b] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    for (uint k = 0; k < 16u; ++k) {
        for (uint b = 0; b < BK8; ++b) {
            simdgroup_float8x8 kb;
            simdgroup_load(kb, kv_col + b * 8u * KV_STRIDE + k * 8u, KV_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s[b], qr[k], kb, s[b]);
        }
    }
}

template <uint COLS8, uint BK8, uint KV_STRIDE>
static inline void pv_reg_ff(bool rescale, threadgroup const float* dg, thread const simdgroup_float8x8 (&pm)[BK8],
                             threadgroup const float* kv_col, thread simdgroup_float8x8 (&acc)[COLS8]) {
    if (rescale) {
        simdgroup_float8x8 d;
        simdgroup_load(d, dg, 8);
        for (uint j = 0; j < COLS8; ++j) simdgroup_multiply(acc[j], d, acc[j]);
    }
    for (uint b = 0; b < BK8; ++b) {
        for (uint j = 0; j < COLS8; ++j) {
            simdgroup_float8x8 v;
            simdgroup_load(v, kv_col + b * 8u * KV_STRIDE + j * 8u, KV_STRIDE);
            simdgroup_multiply_accumulate(acc[j], pm[b], v, acc[j]);
        }
    }
}

kernel void attend_prefill_g4_v4(device const float* q [[buffer(0)]], device const void* kc [[buffer(1)]],
                                 device const void* vc [[buffer(2)]], device float* o [[buffer(3)]],
                                 constant AttnPParams& P [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint H = 4u, HD = 128u, BK = 32u, BK8 = 4u, KV_STRIDE = 136u, HD8 = 16u;
    threadgroup float kv[BK * KV_STRIDE];
    threadgroup float dg[8 * 64];
    threadgroup float l_tg[8 * 8];
    const uint t_tg = P.t_base + tg.x * 16u, valid_tg = min(16u, P.nb - t_tg);
    const uint t0 = t_tg + (sg >> 2u) * 8u, valid_t = t0 < P.nb ? min(8u, P.nb - t0) : 0u;
    const uint kvh = tg.y, group = P.nh / P.nkv, h_in_kv = tg.z * H + (sg & 3u);
    const bool active = (h_in_kv < group) && (valid_t > 0u);
    const uint h = kvh * group + h_in_kv, last_pos = P.pos0 + t_tg + valid_tg - 1u;
    const ulong kv_row = ulong(P.nkv) * HD;
    const uint fm = uint(mma_fm(ushort(lane))), fn = uint(mma_fn(ushort(lane)));
    const bool row_ok = active && (fm < valid_t);
    const RegSmIn base{0u, 0u, P.pos0 + t0 + fm, fm, fn, row_ok, P.scale * 1.4426950408889634f};

    threadgroup float* dg_sg = dg + sg * 64u;
    dg_sg[lane] = 0.f;
    dg_sg[lane + 32u] = 0.f;
    simdgroup_float8x8 acc[HD8], qr[HD8];
    for (uint j = 0; j < HD8; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    device const float* qh = q + ulong(t0) * P.q_row + h * HD;
    if (active)
        for (uint k = 0; k < HD8; ++k) simdgroup_load(qr[k], qh + k * 8u, P.q_row);
    float m = -INFINITY, l = 0.f;

    for (uint c0 = 0; c0 <= last_pos; c0 += BK) {
        load_kv_tile_f<HD, BK, KV_STRIDE, 256, true>(kc, kv, KvLoad{c0, last_pos, kvh, tid, kv_row});
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 s[BK8], pm[BK8];
        if (active) qk_reg_ff<BK8, KV_STRIDE>(qr, kv, s);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        load_kv_tile_f<HD, BK, KV_STRIDE, 256, true>(vc, kv, KvLoad{c0, last_pos, kvh, tid, kv_row});
        bool any_rescale = false;
        if (active) {
            RegSmIn in = base;
            in.c0 = c0;
            any_rescale = softmax_reg_f<BK8>(s, in, dg_sg, m, l, pm);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) pv_reg_ff<HD8, BK8, KV_STRIDE>(any_rescale, dg_sg, pm, kv, acc);
        if (c0 + BK <= last_pos) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active) return;
    if (fn == 0u) l_tg[sg * 8u + fm] = l;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    store_out_plain_128(o, OutPlainAt{P.o_row, t0, valid_t, h, lane}, dg_sg, l_tg + sg * 8u, acc);
}

// v5: v4 with the key tiles staged as half (lossless: the cache tiles are FP16) and each 8x8 block widened to float
// in registers after the load; Q, S, P and all products stay float, as in v4, so v5 with BK = 32 gives v4's bits.
// The widening goes through thread_elements(), which the Metal Shading Language Specification 4.1 (section 6.8,
// SIMD-group matrix functions) does not describe; attend_prefill_f16.metal takes the same route already.
static inline simdgroup_float8x8 widen(simdgroup_half8x8 h) {
    simdgroup_float8x8 f;
    f.thread_elements()[0] = float(h.thread_elements()[0]);
    f.thread_elements()[1] = float(h.thread_elements()[1]);
    return f;
}

template <uint BK8, uint KV_STRIDE>
static inline void qk_reg_fh(thread const simdgroup_float8x8 (&qr)[16], threadgroup const half* kv_col,
                             thread simdgroup_float8x8 (&s)[BK8]) {
    for (uint b = 0; b < BK8; ++b) s[b] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    for (uint k = 0; k < 16u; ++k) {
        for (uint b = 0; b < BK8; ++b) {
            simdgroup_half8x8 kh;
            simdgroup_load(kh, kv_col + b * 8u * KV_STRIDE + k * 8u, KV_STRIDE, ulong2(0, 0), true);
            const simdgroup_float8x8 kb = widen(kh);
            simdgroup_multiply_accumulate(s[b], qr[k], kb, s[b]);
        }
    }
}

template <uint COLS8, uint BK8, uint KV_STRIDE>
static inline void pv_reg_fh(bool rescale, threadgroup const float* dg, thread const simdgroup_float8x8 (&pm)[BK8],
                             threadgroup const half* kv_col, thread simdgroup_float8x8 (&acc)[COLS8]) {
    if (rescale) {
        simdgroup_float8x8 d;
        simdgroup_load(d, dg, 8);
        for (uint j = 0; j < COLS8; ++j) simdgroup_multiply(acc[j], d, acc[j]);
    }
    for (uint b = 0; b < BK8; ++b) {
        for (uint j = 0; j < COLS8; ++j) {
            simdgroup_half8x8 vh;
            simdgroup_load(vh, kv_col + b * 8u * KV_STRIDE + j * 8u, KV_STRIDE);
            const simdgroup_float8x8 v = widen(vh);
            simdgroup_multiply_accumulate(acc[j], pm[b], v, acc[j]);
        }
    }
}

template <uint BK>
static inline void attend_g4_fh(G4Io io, constant AttnPParams& P, G4Ids id, G4Tg tgm) {
    constexpr uint H = 4u, HD = 128u, BK8 = BK / 8u, KV_STRIDE = 136u, HD8 = 16u;
    const uint3 tg = id.tg;
    const uint tid = id.tid, sg = id.sg, lane = id.lane;
    const uint t_tg = P.t_base + tg.x * 16u, valid_tg = min(16u, P.nb - t_tg);
    const uint t0 = t_tg + (sg >> 2u) * 8u, valid_t = t0 < P.nb ? min(8u, P.nb - t0) : 0u;
    const uint kvh = tg.y, group = P.nh / P.nkv, h_in_kv = tg.z * H + (sg & 3u);
    const bool active = (h_in_kv < group) && (valid_t > 0u);
    const uint h = kvh * group + h_in_kv, last_pos = P.pos0 + t_tg + valid_tg - 1u;
    const ulong kv_row = ulong(P.nkv) * HD;
    const uint fm = uint(mma_fm(ushort(lane))), fn = uint(mma_fn(ushort(lane)));
    const bool row_ok = active && (fm < valid_t);
    const RegSmIn base{0u, 0u, P.pos0 + t0 + fm, fm, fn, row_ok, P.scale * 1.4426950408889634f};

    threadgroup float* dg_sg = tgm.dg + sg * 64u;
    dg_sg[lane] = 0.f;
    dg_sg[lane + 32u] = 0.f;
    simdgroup_float8x8 acc[HD8], qr[HD8];
    for (uint j = 0; j < HD8; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    device const float* qh = io.q + ulong(t0) * P.q_row + h * HD;
    if (active)
        for (uint k = 0; k < HD8; ++k) simdgroup_load(qr[k], qh + k * 8u, P.q_row);
    float m = -INFINITY, l = 0.f;

    for (uint c0 = 0; c0 <= last_pos; c0 += BK) {
        load_kv_tile_hh<BK>(io.kc, tgm.kv, KvLoad{c0, last_pos, kvh, tid, kv_row});
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 s[BK8], pm[BK8];
        if (active) qk_reg_fh<BK8, KV_STRIDE>(qr, tgm.kv, s);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        load_kv_tile_hh<BK>(io.vc, tgm.kv, KvLoad{c0, last_pos, kvh, tid, kv_row});
        bool any_rescale = false;
        if (active) {
            RegSmIn in = base;
            in.c0 = c0;
            any_rescale = softmax_reg_f<BK8>(s, in, dg_sg, m, l, pm);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) pv_reg_fh<HD8, BK8, KV_STRIDE>(any_rescale, dg_sg, pm, tgm.kv, acc);
        if (c0 + BK <= last_pos) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active) return;
    if (fn == 0u) tgm.l[sg * 8u + fm] = l;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    store_out_plain_128(io.o, OutPlainAt{P.o_row, t0, valid_t, h, lane}, dg_sg, tgm.l + sg * 8u, acc);
}

#define ATTEND_G4_FH(NAME, BK)                                                                             \
    kernel void NAME(device const float* q [[buffer(0)]], device const half* kc [[buffer(1)]],             \
                     device const half* vc [[buffer(2)]], device float* o [[buffer(3)]],                   \
                     constant AttnPParams& P [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],     \
                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
                     uint lane [[thread_index_in_simdgroup]]) {                                            \
        threadgroup half kv_tg[BK * 136u];                                                                 \
        threadgroup float dg[8 * 64];                                                                      \
        threadgroup float l_tg[8 * 8];                                                                     \
        attend_g4_fh<BK>(G4Io{q, kc, vc, o}, P, G4Ids{tg, tid, sg, lane}, G4Tg{kv_tg, dg, l_tg});          \
    }

ATTEND_G4_FH(attend_prefill_g4_v5_32, 32u)
ATTEND_G4_FH(attend_prefill_g4_v5_64, 64u)
