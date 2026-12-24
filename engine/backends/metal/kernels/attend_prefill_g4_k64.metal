// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Ministral 3 prefill attention on the FP16 cache tiles (GQA 4, HD 128): 2 token blocks x 4 Q heads = 8 simdgroups,
// 64-key tiles staged as half (lossless: the tiles are FP16), each 8x8 block widened to float in registers, Q, S, P
// and all products in float. Against attend_prefill_128_g4_f16 (16-key float tiles, which the float cache and Granite
// Docling keep): 3.29 against 2.72 TFLOPS at depth 45K, the same error against a double reference (1.8e-06), prefill
// 0 to 47K 17.7 to 19.1% faster (research/measurements/2026-12-24-mac-ministral-prefill-depth.md). Moving K/V through
// threadgroup memory limits these kernels on M1, not the multiply: half Q and P were faster still but 220 times less
// exact. Key tiles stay aligned to absolute positions, so prefill cuts stay byte-identical. Prior art (ideas only):
// metal-flash-attention, llama.cpp flash_attn_ext (larger key tiles). Needs attend_prefill.metal and
// attend_prefill_f16.metal.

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

// The 4-lane register softmax of attend_prefill_f16.metal (softmax_reg_dg) with P kept in float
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

// The widening goes through thread_elements(), which the Metal Shading Language Specification 4.1 (section 6.8,
// SIMD-group matrix functions) does not describe; attend_prefill_f16.metal takes the same route. The test
// (tests/test_attend_prefill_g4.mm) holds the result to today's kernel and to a double reference, which a changed
// layout behind thread_elements() would break.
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

ATTEND_G4_FH(attend_prefill_128_g4_k64, 64u)
