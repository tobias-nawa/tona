// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Tiled dense causal prefill attention (FlashAttention-2 style) for Ornith (attend_prefill_256_g: G = true, HD = 256,
// BK = 16, 8 Q heads × 2 D-halves = 16 simdgroups / 512 threads), Bolt (attend_prefill_128: G = false, HD = 128,
// BK = 16, 8 Q heads = 8 simdgroups / 256 threads, 14.5 KB TG memory), and Ministral 3 (attend_prefill_128_g4:
// G = false, HD = 128, BK = 16, BQ = 16, H = 4 -> 8 simdgroups / 256 threads, 100 % active lanes, 14.5 KB TG memory
// <= 16 KB for 2 TGs/core, 64 Q-rows per KV tile). Uses 4-lane-per-row parallel softmax with fast::exp2 and overlapped
// V load + softmax. KV tiles are aligned to absolute positions (0, BK, 2*BK, ...) and stop at the last valid token's
// position, keeping prefill cuts byte-identical (docs/use/prompt-cache.md; prior art: ml-explore/mlx#4983).

struct KvLoad {
    uint c0, last_pos, kvh, tid;
    ulong kv_row;
};

// KVM, the cache format: 0 f32, 1 f16, 2 int8 planes (kernels/kv_q8.metal: per cell and KV head HD int8 values, then
// HD / 32 f32 scales, so element offset e is byte e + e / 8), read as q * scale in f32 like the decode
template <uint HD, uint BK, uint KV_STRIDE, uint NT, int KVM>
static inline void load_kv_tile_f(device const void* src, threadgroup float* dst, KvLoad a) {
    constexpr uint HD4 = HD / 4;
    for (uint idx = a.tid; idx < BK * HD4; idx += NT) {
        const uint r = idx / HD4, col4 = idx % HD4, c = a.c0 + r;
        float4 v = float4(0.f);
        if (c <= a.last_pos) {
            const ulong vec = ulong(c) * a.kv_row + a.kvh * HD, off = vec + col4 * 4;
            if (KVM == 2) {
                device const uchar* b = (device const uchar*)src + vec + vec / 8u;
                v = float4(*(device const char4*)(b + col4 * 4)) * ((device const float*)(b + HD))[col4 / 8u];
            } else if (KVM == 1) {
                v = float4(*(device const half4*)((device const half*)src + off));
            } else {
                v = *(device const float4*)((device const float*)src + off);
            }
        }
        *(threadgroup float4*)(dst + r * KV_STRIDE + col4 * 4) = v;
    }
}

struct SoftmaxIn {
    uint c0, pos, lane;
    bool row_ok;
    float scale_log2e;
};

// 4 lanes per row of 8 tokens (all 32 lanes active): each lane handles BK / 4 keys with fast::exp2 and 4-lane xor
// reductions.
template <uint BK>
static inline bool softmax_tile_f(threadgroup float* row, threadgroup float* dg, SoftmaxIn in, thread float& m,
                                  thread float& l) {
    constexpr uint PER = BK / 4;
    const uint r = in.lane >> 2, sub = in.lane & 3u, c_base = sub * PER;
    const uint lim = (in.row_ok && in.c0 <= in.pos) ? min(BK, in.pos - in.c0 + 1) : 0u;
    float mn = m;
    for (uint k = 0; k < PER; ++k)
        if (c_base + k < lim) mn = max(mn, row[c_base + k] * in.scale_log2e);
    mn = max(mn, simd_shuffle_xor(mn, 1));
    mn = max(mn, simd_shuffle_xor(mn, 2));
    const float f = (m == -INFINITY) ? 0.0f : fast::exp2(m - mn);
    const bool my_rescale = (m != -INFINITY) && (mn > m);
    float sum = 0.f;
    for (uint k = 0; k < PER; ++k) {
        const float p = (c_base + k < lim) ? fast::exp2(row[c_base + k] * in.scale_log2e - mn) : 0.0f;
        row[c_base + k] = p;
        sum += p;
    }
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 2);
    m = mn;
    l = l * f + sum;
    if (sub == 0u) dg[r * 9] = f;
    return simd_any(my_rescale);
}

template <uint COLS, uint BK, uint KV_STRIDE>
static inline void qk_tile_f(device const float* qh, uint q_row, threadgroup const float* kv_col,
                             threadgroup float* sc_out) {
    constexpr uint BK8 = BK / 8;
    simdgroup_float8x8 s[BK8];
    for (uint b = 0; b < BK8; ++b) s[b] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    for (uint k = 0; k < COLS; k += 8) {
        simdgroup_float8x8 qa;
        simdgroup_load(qa, qh + k, q_row);
        for (uint b = 0; b < BK8; ++b) {
            simdgroup_float8x8 kb;
            simdgroup_load(kb, kv_col + b * 8 * KV_STRIDE + k, KV_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s[b], qa, kb, s[b]);
        }
    }
    for (uint b = 0; b < BK8; ++b) simdgroup_store(s[b], sc_out + b * 8, BK);
}

template <uint COLS8, uint BK, uint KV_STRIDE>
static inline void pv_tile_f(bool rescale, threadgroup const float* dg, threadgroup const float* sc,
                             threadgroup const float* kv_col, thread simdgroup_float8x8 (&acc)[COLS8]) {
    constexpr uint BK8 = BK / 8;
    if (rescale) {
        simdgroup_float8x8 d;
        simdgroup_load(d, dg, 8);
        for (uint j = 0; j < COLS8; ++j) simdgroup_multiply(acc[j], d, acc[j]);
    }
    for (uint b = 0; b < BK8; ++b) {
        simdgroup_float8x8 p;
        simdgroup_load(p, sc + b * 8, BK);
        for (uint j = 0; j < COLS8; ++j) {
            simdgroup_float8x8 v;
            simdgroup_load(v, kv_col + b * 8 * KV_STRIDE + j * 8, KV_STRIDE);
            simdgroup_multiply_accumulate(acc[j], p, v, acc[j]);
        }
    }
}

struct OutIo {
    device const float* q;
    device float* o;
    threadgroup float* stage;
    threadgroup const float* l_row;
};

struct OutAt {
    uint t0, valid_t, h, col0, lane;
};

template <bool G, uint HD, uint COLS8>
static inline void store_out(constant AttnPParams& P, OutIo io, thread simdgroup_float8x8 (&acc)[COLS8], OutAt at) {
    for (uint j = 0; j < COLS8; ++j) {
        simdgroup_store(acc[j], io.stage, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = 0; e < 2; ++e) {
            const uint idx = at.lane + 32 * e, tt = idx / 8, col = at.col0 + j * 8 + idx % 8;
            if (tt >= at.valid_t) continue;
            float val = io.stage[idx] / io.l_row[tt];
            if (G) val *= sigmoidf(io.q[ulong(at.t0 + tt) * P.q_row + at.h * 2 * HD + HD + col]);
            io.o[ulong(at.t0 + tt) * P.o_row + at.h * HD + col] = val;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Ministral 3 GQA-4 (G = false, HD = 128, BK = 16, BQ = 16, H = 4): 2 token blocks × 4 Q heads = 8 simdgroups
// (256 threads, 100 % active lanes), 64 Q-rows per KV tile (2× KV reuse), 14.5 KB TG memory (<= 16 KB -> 2 TGs/core).
template <int KVM>
kernel void attend_prefill_128_g4_impl(device const float* q [[buffer(0)]], device const void* kc [[buffer(1)]],
                                       device const void* vc [[buffer(2)]], device float* o [[buffer(3)]],
                                       constant AttnPParams& P [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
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
    simdgroup_float8x8 acc[HD8];
    for (uint j = 0; j < HD8; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    device const float* qh = q + ulong(t0) * P.q_row + h * HD;

    for (uint c0 = 0; c0 <= last_pos; c0 += BK) {
        load_kv_tile_f<HD, BK, KV_STRIDE, 256, KVM>(kc, kv, KvLoad{c0, last_pos, kvh, tid, kv_row});
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) qk_tile_f<HD, BK, KV_STRIDE>(qh, P.q_row, kv, sc_sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        load_kv_tile_f<HD, BK, KV_STRIDE, 256, KVM>(vc, kv, KvLoad{c0, last_pos, kvh, tid, kv_row});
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

// Bolt (G = false, HD = 128, BK = 16): 8 Q heads × 8 tokens = 64 Q-rows per threadgroup (256 threads, 16 acc tiles,
// 14.5 KB TG memory <= 16 KB -> 2 TGs/core on Apple Silicon)
template <int KVM>
kernel void attend_prefill_128_impl(device const float* q [[buffer(0)]], device const void* kc [[buffer(1)]],
                                    device const void* vc [[buffer(2)]], device float* o [[buffer(3)]],
                                    constant AttnPParams& P [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint H = 8, HD = 128, BK = 16, KV_STRIDE = HD + 8, HD8 = 16;
    threadgroup float kv[BK * KV_STRIDE];
    threadgroup float sc[H * 8 * BK];
    threadgroup float dg[H * 64];

    const uint t0 = P.t_base + tg.x * 8, kvh = tg.y, group = P.nh / P.nkv, h_in_kv = tg.z * H + sg;
    const bool active = h_in_kv < group;
    const uint h = kvh * group + h_in_kv, valid_t = min(8u, P.nb - t0), last_pos = P.pos0 + t0 + valid_t - 1;
    const ulong kv_row = ulong(P.nkv) * HD;
    const float scale_log2e = P.scale * 1.4426950408889634f;

    threadgroup float* sc_sg = sc + sg * 8 * BK;
    threadgroup float* dg_sg = dg + sg * 64;
    dg_sg[lane] = 0.f;
    dg_sg[lane + 32] = 0.f;

    float m = -INFINITY, l = 0.f;
    simdgroup_float8x8 acc[HD8];
    for (uint j = 0; j < HD8; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    device const float* qh = q + ulong(t0) * P.q_row + h * HD;

    for (uint c0 = 0; c0 <= last_pos; c0 += BK) {
        load_kv_tile_f<HD, BK, KV_STRIDE, 256, KVM>(kc, kv, KvLoad{c0, last_pos, kvh, tid, kv_row});
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) qk_tile_f<HD, BK, KV_STRIDE>(qh, P.q_row, kv, sc_sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        load_kv_tile_f<HD, BK, KV_STRIDE, 256, KVM>(vc, kv, KvLoad{c0, last_pos, kvh, tid, kv_row});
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

struct MergeBuf {
    threadgroup float* sc0;
    threadgroup const float* sc1;
    threadgroup float* dg;
    threadgroup uchar* flag;
};

template <uint BK>
static inline void merge_softmax_tile(MergeBuf b, SoftmaxIn si, thread float& m, thread float& l) {
    constexpr uint PER = BK / 4;
    const uint r = si.lane >> 2, c_base = (si.lane & 3u) * PER;
    for (uint k = 0; k < PER; ++k) b.sc0[r * BK + c_base + k] += b.sc1[r * BK + c_base + k];
    const bool rs = softmax_tile_f<BK>(b.sc0 + r * BK, b.dg, si, m, l);
    if (si.lane == 0) *b.flag = rs ? 1u : 0u;
}

// Ornith (G = true, HD = 256, BK = 16): all 8 Q heads × 2 D-halves of 128 cols = 16 simdgroups (512 threads),
// keeping only 16 acc tiles in registers per simdgroup (no spilling) and sharing every KV tile across all 8 Q heads
template <int KVM>
kernel void attend_prefill_256_g_impl(device const float* q [[buffer(0)]], device const void* kc [[buffer(1)]],
                                      device const void* vc [[buffer(2)]], device float* o [[buffer(3)]],
                                      constant AttnPParams& P [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint H = 8, HD = 256, HALF = 128, BK = 16, KV_STRIDE = HD + 8, HALF8 = 16;
    threadgroup float kv[BK * KV_STRIDE];
    threadgroup float sc[2][H * 8 * BK];
    threadgroup float dg[H * 64];
    threadgroup float l_tg[H * 8];
    threadgroup uchar flag[H];

    const uint t0 = P.t_base + tg.x * 8, kvh = tg.y, group = P.nh / P.nkv, hh = sg >> 1, dh = sg & 1u;
    const uint h_in_kv = tg.z * H + hh;
    const bool active = h_in_kv < group;
    const uint h = kvh * group + h_in_kv, valid_t = min(8u, P.nb - t0), last_pos = P.pos0 + t0 + valid_t - 1;
    const ulong kv_row = ulong(P.nkv) * HD;
    const float scale_log2e = P.scale * 1.4426950408889634f;

    threadgroup float* sc_mine = sc[dh] + hh * 8 * BK;
    threadgroup float* sc0 = sc[0] + hh * 8 * BK;
    threadgroup float* sc1 = sc[1] + hh * 8 * BK;
    threadgroup float* dg_h = dg + hh * 64;
    if (dh == 0) dg_h[lane] = 0.f, dg_h[lane + 32] = 0.f;

    float m = -INFINITY, l = 0.f;
    simdgroup_float8x8 acc[HALF8];
    for (uint j = 0; j < HALF8; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    device const float* qh = q + ulong(t0) * P.q_row + h * 2 * HD + dh * HALF;

    for (uint c0 = 0; c0 <= last_pos; c0 += BK) {
        load_kv_tile_f<HD, BK, KV_STRIDE, 512, KVM>(kc, kv, KvLoad{c0, last_pos, kvh, tid, kv_row});
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) qk_tile_f<HALF, BK, KV_STRIDE>(qh, P.q_row, kv + dh * HALF, sc_mine);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        load_kv_tile_f<HD, BK, KV_STRIDE, 512, KVM>(vc, kv, KvLoad{c0, last_pos, kvh, tid, kv_row});
        if (active && dh == 0) {
            const uint r = lane >> 2;
            const SoftmaxIn si{c0, P.pos0 + t0 + r, lane, r < valid_t, scale_log2e};
            merge_softmax_tile<BK>(MergeBuf{sc0, sc1, dg_h, flag + hh}, si, m, l);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) pv_tile_f<HALF8, BK, KV_STRIDE>(flag[hh] != 0, dg_h, sc0, kv + dh * HALF, acc);
        if (c0 + BK <= last_pos) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active && dh == 0 && (lane & 3u) == 0u) l_tg[hh * 8 + (lane >> 2)] = l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!active) return;
    store_out<true, HD, HALF8>(P, OutIo{q, o, sc_mine, l_tg + hh * 8}, acc, OutAt{t0, valid_t, h, dh * HALF, lane});
}

// clang-format off
template [[host_name("attend_prefill_128_g4")]] kernel void attend_prefill_128_g4_impl<0>(
    device const float*, device const void*, device const void*, device float*, constant AttnPParams&, uint3, uint,
    uint, uint);
template [[host_name("attend_prefill_128_g4_f16")]] kernel void attend_prefill_128_g4_impl<1>(
    device const float*, device const void*, device const void*, device float*, constant AttnPParams&, uint3, uint,
    uint, uint);
template [[host_name("attend_prefill_128")]] kernel void attend_prefill_128_impl<0>(
    device const float*, device const void*, device const void*, device float*, constant AttnPParams&, uint3, uint,
    uint, uint);
template [[host_name("attend_prefill_128_f16")]] kernel void attend_prefill_128_impl<1>(
    device const float*, device const void*, device const void*, device float*, constant AttnPParams&, uint3, uint,
    uint, uint);
template [[host_name("attend_prefill_256_g")]] kernel void attend_prefill_256_g_impl<0>(
    device const float*, device const void*, device const void*, device float*, constant AttnPParams&, uint3, uint,
    uint, uint);
template [[host_name("attend_prefill_256_g_f16")]] kernel void attend_prefill_256_g_impl<1>(
    device const float*, device const void*, device const void*, device float*, constant AttnPParams&, uint3, uint,
    uint, uint);
template [[host_name("attend_prefill_128_q8")]] kernel void attend_prefill_128_impl<2>(
    device const float*, device const void*, device const void*, device float*, constant AttnPParams&, uint3, uint,
    uint, uint);
template [[host_name("attend_prefill_256_g_q8")]] kernel void attend_prefill_256_g_impl<2>(
    device const float*, device const void*, device const void*, device float*, constant AttnPParams&, uint3, uint,
    uint, uint);
// clang-format on
