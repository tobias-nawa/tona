// Tiled dense causal prefill attention for Ornith (attend_prefill_256_g: G = true, HD = 256, BK = 16, 8 Q heads ×
// 2 D-halves of 128 cols = 16 simdgroups / 512 threads) and Bolt (attend_prefill_128: G = false, HD = 128, BK = 32,
// 8 Q heads = 8 simdgroups / 256 threads). Each simdgroup keeps only 16 accumulator tiles (32 fp32 regs) in registers
// so M1 Max avoids spilling (holding Q in registers too spilled and slowed both models). KV tiles are aligned to
// absolute positions (0, BK, 2*BK, ...) and stop at the last valid token's position, skipping fully masked
// upper-triangle tiles (prior art: ml-explore/mlx#4983). Each token sees identical KV tile boundaries and exact
// identity updates on diagonal tail tiles past its position, keeping prefill cuts byte-identical
// (docs/use/prompt-cache.md).

struct KvLoad {
    uint c0, last_pos, kvh, tid;
    ulong kv_row;
};

template <uint HD, uint BK, uint KV_STRIDE, uint NT, bool FP16>
static inline void load_kv_tile(device const void* src, threadgroup float* dst, KvLoad a) {
    constexpr uint HD4 = HD / 4;
    for (uint idx = a.tid; idx < BK * HD4; idx += NT) {
        const uint r = idx / HD4, col4 = idx % HD4, c = a.c0 + r;
        float4 v = float4(0.f);
        if (c <= a.last_pos) {
            const ulong off = ulong(c) * a.kv_row + a.kvh * HD + col4 * 4;
            v = FP16 ? float4(*(device const half4*)((device const half*)src + off))
                     : *(device const float4*)((device const float*)src + off);
        }
        *(threadgroup float4*)(dst + r * KV_STRIDE + col4 * 4) = v;
    }
}

struct SoftmaxIn {
    uint c0, pos, lane;
    bool row_ok;
    float scale;
};

struct SoftmaxBuf {
    threadgroup float* row;
    threadgroup float* dg;
};

template <uint BK>
static inline bool softmax_tile(SoftmaxBuf b, SoftmaxIn in, thread float& m, thread float& l) {
    bool my_rescale = false;
    if (in.lane < 8) {
        const uint lim = (in.row_ok && in.c0 <= in.pos) ? min(BK, in.pos - in.c0 + 1) : 0u;
        float mn = m;
        for (uint c = 0; c < lim; ++c) mn = max(mn, b.row[c] * in.scale);
        const float f = (m == -INFINITY) ? 0.0f : exp(m - mn);
        my_rescale = (m != -INFINITY) && (mn > m);
        float sum = 0.f;
        for (uint c = 0; c < lim; ++c) {
            const float p = exp(b.row[c] * in.scale - mn);
            b.row[c] = p;
            sum += p;
        }
        for (uint c = lim; c < BK; ++c) b.row[c] = 0.0f;
        m = mn;
        l = l * f + sum;
        b.dg[in.lane * 9] = f;
    }
    return simd_any(my_rescale);
}

template <uint COLS, uint BK, uint KV_STRIDE>
static inline void qk_tile(device const float* qh, uint q_row, threadgroup const float* kv_col,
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
static inline void pv_tile(bool rescale, threadgroup const float* dg, threadgroup const float* sc,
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

// Bolt (G = false, HD = 128, BK = 32): 8 Q heads × 8 tokens = 64 Q-rows per threadgroup (256 threads, 16 acc tiles)
template <bool FP16>
kernel void attend_prefill_128_impl(device const float* q [[buffer(0)]], device const void* kc [[buffer(1)]],
                                    device const void* vc [[buffer(2)]], device float* o [[buffer(3)]],
                                    constant AttnPParams& P [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint H = 8, HD = 128, BK = 32, KV_STRIDE = HD + 8, HD8 = 16;
    threadgroup float kv[BK * KV_STRIDE];
    threadgroup float sc[H * 8 * BK];
    threadgroup float dg[H * 64];

    const uint t0 = P.t_base + tg.x * 8, kvh = tg.y, group = P.nh / P.nkv, h_in_kv = tg.z * H + sg;
    const bool active = h_in_kv < group;
    const uint h = kvh * group + h_in_kv, valid_t = min(8u, P.nb - t0), last_pos = P.pos0 + t0 + valid_t - 1;
    const ulong kv_row = ulong(P.nkv) * HD;

    threadgroup float* sc_sg = sc + sg * 8 * BK;
    threadgroup float* dg_sg = dg + sg * 64;
    dg_sg[lane] = 0.f;
    dg_sg[lane + 32] = 0.f;

    float m = -INFINITY, l = 0.f;
    simdgroup_float8x8 acc[HD8];
    for (uint j = 0; j < HD8; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    device const float* qh = q + ulong(t0) * P.q_row + h * HD;

    for (uint c0 = 0; c0 <= last_pos; c0 += BK) {
        load_kv_tile<HD, BK, KV_STRIDE, 256, FP16>(kc, kv, KvLoad{c0, last_pos, kvh, tid, kv_row});
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool any_rescale = false;
        if (active) {
            qk_tile<HD, BK, KV_STRIDE>(qh, P.q_row, kv, sc_sg);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const SoftmaxIn si{c0, P.pos0 + t0 + lane, lane, lane < valid_t, P.scale};
            any_rescale = softmax_tile<BK>(SoftmaxBuf{sc_sg + lane * BK, dg_sg}, si, m, l);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        load_kv_tile<HD, BK, KV_STRIDE, 256, FP16>(vc, kv, KvLoad{c0, last_pos, kvh, tid, kv_row});
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) pv_tile<HD8, BK, KV_STRIDE>(any_rescale, dg_sg, sc_sg, kv, acc);
        if (c0 + BK <= last_pos) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active) return;
    if (lane < 8) sc_sg[lane] = l;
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
    if (si.lane < 8) {
        for (uint c = 0; c < BK; ++c) b.sc0[si.lane * BK + c] += b.sc1[si.lane * BK + c];
    }
    const bool rs = softmax_tile<BK>(SoftmaxBuf{b.sc0 + si.lane * BK, b.dg}, si, m, l);
    if (si.lane == 0) *b.flag = rs ? 1u : 0u;
}

// Ornith (G = true, HD = 256, BK = 16): all 8 Q heads × 2 D-halves of 128 cols = 16 simdgroups (512 threads),
// keeping only 16 acc tiles in registers per simdgroup (no spilling) and sharing every KV tile across all 8 Q heads
template <bool FP16>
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
        load_kv_tile<HD, BK, KV_STRIDE, 512, FP16>(kc, kv, KvLoad{c0, last_pos, kvh, tid, kv_row});
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) qk_tile<HALF, BK, KV_STRIDE>(qh, P.q_row, kv + dh * HALF, sc_mine);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        load_kv_tile<HD, BK, KV_STRIDE, 512, FP16>(vc, kv, KvLoad{c0, last_pos, kvh, tid, kv_row});
        if (active && dh == 0) {
            const SoftmaxIn si{c0, P.pos0 + t0 + lane, lane, lane < valid_t, P.scale};
            merge_softmax_tile<BK>(MergeBuf{sc0, sc1, dg_h, flag + hh}, si, m, l);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) pv_tile<HALF8, BK, KV_STRIDE>(flag[hh] != 0, dg_h, sc0, kv + dh * HALF, acc);
        if (c0 + BK <= last_pos) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active && dh == 0 && lane < 8) l_tg[hh * 8 + lane] = l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!active) return;
    store_out<true, HD, HALF8>(P, OutIo{q, o, sc_mine, l_tg + hh * 8}, acc, OutAt{t0, valid_t, h, dh * HALF, lane});
}

// clang-format off
#define ATTEND_PF(NAME, IMPL) \
    template [[host_name(NAME)]] kernel void IMPL<false>(device const float*, device const void*, \
        device const void*, device float*, constant AttnPParams&, uint3, uint, uint, uint); \
    template [[host_name(NAME "_f16")]] kernel void IMPL<true>(device const float*, device const void*, \
        device const void*, device float*, constant AttnPParams&, uint3, uint, uint, uint);
// clang-format on
ATTEND_PF("attend_prefill_128", attend_prefill_128_impl)
ATTEND_PF("attend_prefill_256_g", attend_prefill_256_g_impl)
