// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The vision tower of the page reader (Qwen2-VL ViT: layer norms, full attention per image with 2D rotary, quick GELU,
// the 2x2 merger; models/mineru/tower.mm): everything between two matrix products, F32 rows as the GEMMs of gemm.metal
// read them. The attention reads q, k, v as F16 like the HIP and CUDA towers (models/mineru/gpu/reader_kernels.h).

constant constexpr uint MT_THREADS = 256;  // row kernels: 8 simdgroups
constant constexpr uint MT_SG = MT_THREADS / 32;

static inline float mt_block_sum(float v, threadgroup float* red, uint sg, uint lane) {
    v = simd_sum(v);
    if (lane == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0;
    for (uint i = 0; i < MT_SG; ++i) s += red[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}

// One threadgroup per row: y = (x - mean) / sqrt(var + eps) * w + b
kernel void mt_layer_norm(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                          device const float* b [[buffer(2)]], device float* y [[buffer(3)]],
                          constant MtNormParams& P [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[MT_SG];
    device const float* xr = x + ulong(row) * P.d;
    float s = 0;
    for (uint i = tid; i < P.d; i += MT_THREADS) s += xr[i];
    const float mean = mt_block_sum(s, red, sg, lane) / float(P.d);
    float v = 0;
    for (uint i = tid; i < P.d; i += MT_THREADS) v += (xr[i] - mean) * (xr[i] - mean);
    const float inv = 1.0f / sqrt(mt_block_sum(v, red, sg, lane) / float(P.d) + P.eps);
    for (uint i = tid; i < P.d; i += MT_THREADS) y[ulong(row) * P.d + i] = (xr[i] - mean) * inv * w[i] + b[i];
}

// One threadgroup per patch: bias, rotary in the rotate_half form (pair i with i + hd / 2) and the scale of q, as F16
kernel void mt_qkv_post(device const float* y [[buffer(0)]], device const float* bias [[buffer(1)]],
                        device const float* cos_t [[buffer(2)]], device const float* sin_t [[buffer(3)]],
                        device half* out [[buffer(4)]], constant MtQkvParams& P [[buffer(5)]],
                        uint tok [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint E = P.heads * P.hd, pairs = P.hd / 2;
    device const float* yr = y + ulong(tok) * 3 * E;
    device half* o = out + ulong(tok) * 3 * E;
    for (uint idx = tid; idx < 2 * P.heads * pairs; idx += MT_THREADS) {
        const uint part = idx / (P.heads * pairs), rem = idx % (P.heads * pairs), h = rem / pairs, i = rem % pairs;
        const uint at = part * E + h * P.hd + i;
        const float c = cos_t[ulong(tok) * pairs + i], s = sin_t[ulong(tok) * pairs + i];
        const float x0 = yr[at] + bias[at], x1 = yr[at + pairs] + bias[at + pairs];
        const float r0 = fma(x0, c, -(x1 * s)), r1 = fma(x1, c, x0 * s);
        const float k = part == 0 ? P.scale : 1.0f;
        o[at] = half(r0 * k);
        o[at + pairs] = half(r1 * k);
    }
    for (uint i = tid; i < E; i += MT_THREADS) o[2 * E + i] = half(yr[2 * E + i] + bias[2 * E + i]);
}

// erf with a fractional error below 1.2e-7 (Numerical Recipes, erfc by Chebyshev fitting); MSL has no erf
static inline float mt_erf(float x) {
    const float z = fabs(x), t = 1.0f / (1.0f + 0.5f * z);
    const float r =
        t *
        exp(-z * z - 1.26551223f +
            t * (1.00002368f +
                 t * (0.37409196f +
                      t * (0.09678418f +
                           t * (-0.18628806f +
                                t * (0.27886807f + t * (-1.13520398f +
                                                        t * (1.48851587f + t * (-0.82215223f + t * 0.17087277f)))))))));
    return x >= 0 ? 1.0f - r : r - 1.0f;
}

// y = act(y + bias), in place; act 0: quick GELU x * sigmoid(1.702 x), 1: GELU with erf, 2: GELU with tanh
kernel void mt_bias_act(device float* y [[buffer(0)]], device const float* bias [[buffer(1)]],
                        constant MtEltParams& P [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= P.count) return;
    const float v = y[i] + bias[i % P.cols];
    y[i] = P.act == 0   ? v / (1.0f + exp(-1.702f * v))
           : P.act == 1 ? 0.5f * v * (1.0f + mt_erf(v * 0.70710678118654752440f))
                        : 0.5f * v * (1.0f + tanh(0.79788456080286535588f * v * (1.0f + 0.044715f * v * v)));
}

// x += y + bias
kernel void mt_bias_residual(device float* x [[buffer(0)]], device const float* y [[buffer(1)]],
                             device const float* bias [[buffer(2)]], constant MtEltParams& P [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
    if (i < P.count) x[i] += y[i] + bias[i % P.cols];
}

// out = y + bias
kernel void mt_bias_out(device const float* y [[buffer(0)]], device const float* bias [[buffer(1)]],
                        device float* out [[buffer(2)]], constant MtEltParams& P [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    if (i < P.count) out[i] = y[i] + bias[i % P.cols];
}

// Full attention of one image on the 8x8 matrix units. A threadgroup takes one block of up to MT_ATTN_Q queries of one
// head (grid: blocks x heads); simdgroup g owns its 8 queries. Keys and values come in tiles of MT_ATTN_K rows through
// threadgroup memory, shared by the 8 simdgroups. Online softmax in F32: S = Q K^T per tile, the row maximum, P as
// F16, the running output rescaled by a diagonal matrix and O += P V.
constant constexpr uint MT_ATTN_Q = 64, MT_ATTN_K = 48;

template <uint HD>
struct MtAttnTg {
    threadgroup half* ks;     // [MT_ATTN_K][HD]
    threadgroup half* vs;     // [MT_ATTN_K][HD]
    threadgroup float* sc;    // [8][MT_ATTN_K] of this simdgroup
    threadgroup half* pr;     // [8][MT_ATTN_K] of this simdgroup, over the first half of its scores
    threadgroup float* diag;  // [8][8] of this simdgroup
    threadgroup float* rows;  // [8] row factor of this simdgroup
    uint E, head;
};

// K and V of the tile in half4 pieces (hd is a multiple of 8, rows of qkv start at multiples of 8 halves)
template <uint HD>
static inline void mt_stage_kv(device const half* qkv, int k0, int valid, MtAttnTg<HD> m, uint tid) {
    constexpr uint V4 = HD / 4;
    for (uint i = tid; i < MT_ATTN_K * V4; i += MT_THREADS) {
        const uint key = i / V4, c = i % V4 * 4;
        const bool in = int(key) < valid;
        device const half* row = qkv + ulong(k0 + int(key)) * 3 * m.E + m.head * HD + c;
        *reinterpret_cast<threadgroup half4*>(m.ks + key * HD + c) =
            in ? *reinterpret_cast<device const half4*>(row + m.E) : half4(0);
        *reinterpret_cast<threadgroup half4*>(m.vs + key * HD + c) =
            in ? *reinterpret_cast<device const half4*>(row + 2 * m.E) : half4(0);
    }
}

// S = Q K^T of the staged tile into the simdgroup's score rows
template <uint HD>
static inline void mt_scores(thread const simdgroup_half8x8* q, MtAttnTg<HD> m) {
    for (uint j = 0; j < MT_ATTN_K / 8; ++j) {
        simdgroup_float8x8 s = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        for (uint d = 0; d < HD / 8; ++d) {
            simdgroup_half8x8 kt;
            simdgroup_load(kt, m.ks + j * 8 * HD + d * 8, HD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s, q[d], kt, s);
        }
        simdgroup_store(s, m.sc + j * 8, MT_ATTN_K);
    }
}

// Four lanes per row (row lane / 4, MT_ATTN_K / 4 columns each) update the running maximum and sum of the row and the
// factor of the old output; the four keep the same running values. P goes as F16 over the scores once every lane holds
// its own in registers, which keeps the threadgroup memory of 48-key tiles under 32 KB.
template <uint HD>
static inline void mt_softmax_rows(MtAttnTg<HD> m, int valid, uint lane, thread float& mrow, thread float& lrow) {
    constexpr uint COLS = MT_ATTN_K / 4;
    const uint row = lane / 4, c0 = lane % 4 * COLS;
    threadgroup float* r = m.sc + row * MT_ATTN_K;
    float v[COLS];
    float mx = mrow;
    for (uint c = 0; c < COLS; ++c) {
        v[c] = int(c0 + c) < valid ? r[c0 + c] : -INFINITY;
        mx = max(mx, v[c]);
    }
    mx = max(mx, simd_shuffle_xor(mx, 1));
    mx = max(mx, simd_shuffle_xor(mx, 2));
    const float alpha = mrow > -INFINITY ? exp(mrow - mx) : 0.0f;
    float sum = 0;
    for (uint c = 0; c < COLS; ++c) {
        v[c] = int(c0 + c) < valid ? exp(v[c] - mx) : 0.0f;
        sum += v[c];
    }
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 2);
    lrow = lrow * alpha + sum, mrow = mx;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = 0; c < COLS; ++c) m.pr[row * MT_ATTN_K + c0 + c] = half(v[c]);
    if (lane % 4 == 0) m.rows[row] = alpha;
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

// o[d] = diag(rows) * o[d]: the row factors of m.rows applied on the matrix units
template <uint HD>
static inline void mt_scale_rows(thread simdgroup_float8x8* o, MtAttnTg<HD> m, uint lane) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane; e < 64; e += 32) m.diag[e] = e / 8 == e % 8 ? m.rows[e / 8] : 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 dg;
    simdgroup_load(dg, m.diag, 8);
    for (uint d = 0; d < HD / 8; ++d) simdgroup_multiply(o[d], dg, o[d]);
}

// O += P V of the staged tile
template <uint HD>
static inline void mt_accumulate(thread simdgroup_float8x8* o, MtAttnTg<HD> m) {
    for (uint j = 0; j < MT_ATTN_K / 8; ++j) {
        simdgroup_half8x8 p;
        simdgroup_load(p, m.pr + j * 8, MT_ATTN_K);
        for (uint d = 0; d < HD / 8; ++d) {
            simdgroup_half8x8 v;
            simdgroup_load(v, m.vs + j * 8 * HD + d * 8, HD);
            simdgroup_multiply_accumulate(o[d], p, v, o[d]);
        }
    }
}

// The rows of the simdgroup's queries that exist, through its score rows
template <uint HD>
static inline void mt_store_out(thread const simdgroup_float8x8* o, MtAttnTg<HD> m, device float* out, uint q_first,
                                int qn, uint lane) {
    for (uint d = 0; d < HD / 8; ++d) {
        simdgroup_store(o[d], m.sc, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane; e < 64; e += 32)
            if (int(e / 8) < qn) out[ulong(q_first + e / 8) * m.E + m.head * HD + d * 8 + e % 8] = m.sc[e];
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint HD>
kernel void mt_vit_attn(device const half* qkv [[buffer(0)]], device float* out [[buffer(1)]],
                        device const MtAttnBlock* blocks [[buffer(2)]], constant MtAttnParams& P [[buffer(3)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half ks[MT_ATTN_K * HD], vs[MT_ATTN_K * HD];
    threadgroup float sc[MT_SG * 8 * MT_ATTN_K], diag[MT_SG * 64], rows[MT_SG * 8];
    threadgroup float* own = sc + sg * 8 * MT_ATTN_K;
    const MtAttnTg<HD> m{
        ks, vs, own, reinterpret_cast<threadgroup half*>(own), diag + sg * 64, rows + sg * 8, P.heads * HD, tg.y};
    const MtAttnBlock blk = blocks[tg.x];
    const uint q_first = uint(blk.q0) + sg * 8;
    const int qn = clamp(blk.qn - int(sg * 8), 0, 8);  // queries of this simdgroup
    // Q of the simdgroup's 8 queries straight from device memory (a simdgroup past the block reads the block's first)
    simdgroup_half8x8 q[HD / 8];
    for (uint d = 0; d < HD / 8; ++d)
        simdgroup_load(q[d], qkv + ulong(qn > 0 ? q_first : uint(blk.q0)) * 3 * m.E + m.head * HD + d * 8, 3 * m.E);
    simdgroup_float8x8 o[HD / 8];
    for (uint d = 0; d < HD / 8; ++d) o[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    float mrow = -INFINITY, lrow = 0;  // of row lane / 4
    for (int k0 = blk.k_begin; k0 < blk.k_end; k0 += int(MT_ATTN_K)) {
        const int valid = min(int(MT_ATTN_K), blk.k_end - k0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mt_stage_kv<HD>(qkv, k0, valid, m, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mt_scores<HD>(q, m);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const float before = mrow;
        mt_softmax_rows<HD>(m, valid, lane, mrow, lrow);
        // the old output keeps its scale when no row's maximum moved (most tiles after the first few)
        if (!simd_all(mrow == before)) mt_scale_rows<HD>(o, m, lane);
        mt_accumulate<HD>(o, m);
    }
    if (lane % 4 == 0) m.rows[lane / 4] = lrow > 0 ? 1.0f / lrow : 0.0f;
    mt_scale_rows<HD>(o, m, lane);
    mt_store_out<HD>(o, m, out, q_first, qn, lane);
}

template [[host_name("mt_vit_attn_64")]] kernel void mt_vit_attn<64>(device const half*, device float*,
                                                                     device const MtAttnBlock*, constant MtAttnParams&,
                                                                     uint2, uint, uint, uint);
template [[host_name("mt_vit_attn_72")]] kernel void mt_vit_attn<72>(device const half*, device float*,
                                                                     device const MtAttnBlock*, constant MtAttnParams&,
                                                                     uint2, uint, uint, uint);
template [[host_name("mt_vit_attn_80")]] kernel void mt_vit_attn<80>(device const half*, device float*,
                                                                     device const MtAttnBlock*, constant MtAttnParams&,
                                                                     uint2, uint, uint, uint);
