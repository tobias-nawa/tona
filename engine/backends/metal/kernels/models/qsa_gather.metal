// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// QSA prefill attention over each token's own cells (TONA_METAL_QSA_GATHER). attend_t computes the union of the
// windows of 8 tokens for every token: at 64K that union is 2.5 to 3 times one token's windows, and every query head
// scans the bitmaps again (research/measurements/2026-12-22-mac-qwen4-64k-prefill-stall.md). Here one threadgroup takes
// one token and one KV head: the query heads of the group (8 to 16) are the rows of R = 1 or 2 tiles of 8 (the second
// tile starts at head group - 8, so it may repeat heads of the first, never reads past the group), K and V of a cell
// are loaded once for all of them, and the token's cells (its selected blocks ascending, then its block in progress)
// come from its bitmap once per threadgroup. Like the HIP kernel (launch_attn_wmma): per step of 8 cells S = Q K^T,
// online softmax, O += P V. A token's result depends on its own selection only, never on the chunk or the slice, so the
// prefill cut invariance holds. Needs params.h (AttnTParams) and ops.metal (sigmoidf).

constant constexpr uint QG_CELLS = 2048 + 8;       // top_k + one block in progress (the host checks top_k + blk)
constant constexpr uint QG_BLOCKS = QG_CELLS / 4;  // blocks of at least 4 cells (the host checks blk >= 4)

struct QgTg {
    threadgroup uint* blocks;  // selected blocks of the token, ascending
    threadgroup float* kv;     // [8 cells][256]: K, then V of the step
    threadgroup float* sp;     // [R][4][64] S parts per simdgroup (64 dimensions each)
    threadgroup float* p;      // [R][64] probabilities, rows = heads of the tile
    threadgroup float* dg;     // [R][64] diagonal rescale
    threadgroup float* m;      // [8 R] running max per row
    threadgroup float* l;      // [8 R] running sum per row
    threadgroup uint* n;       // [4] count per simdgroup
};

// The token and its cells: the n_sel selected blocks, then the cells tail0 ... pos of its block in progress
struct QgShape {
    uint hd, nkv, blk, kvh, group, n_sel, tail0, n_cells;
    float scale;
};

// First query head of tile r of KV head kvh
static inline uint qg_head0(QgShape s, uint r) { return s.kvh * s.group + min(8 * r, s.group - 8); }

// Thread position: in the threadgroup, its simdgroup, and its lane
struct QgThread {
    uint tid, sg, lane;
};

template <typename T>
struct QgKv {
    device const T* k;
    device const T* v;
};

// Per tile: Q of its 8 heads in this simdgroup's 64 dimensions (rows = heads) and the output columns it owns
template <uint R>
struct QgAcc {
    simdgroup_float8x8 qa[R][8], acc[R][8];
};

// Bitmap word w of b_tail blocks, without the bits at or past b_tail
static inline uint qg_word(device const uint* bm, uint w, uint b_tail) {
    const uint words = (b_tail + 31) / 32;
    return w + 1 == words && b_tail % 32 ? bm[w] & ((1u << (b_tail % 32)) - 1u) : bm[w];
}

// The selected blocks of the token below its block in progress, ascending, into g.blocks; returns their number. Each
// thread takes a contiguous range of bitmap words, so the order is the block order.
static inline uint qg_blocks(device const uint* bm, uint b_tail, QgTg g, QgThread th) {
    const uint words = (b_tail + 31) / 32, per = (words + 127) / 128;
    const uint w0 = min(th.tid * per, words), w1 = min(w0 + per, words);
    uint cnt = 0;
    for (uint w = w0; w < w1; ++w) cnt += popcount(qg_word(bm, w, b_tail));
    const uint before = simd_prefix_exclusive_sum(cnt);
    if (th.lane == 31) g.n[th.sg] = before + cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint at = before;
    for (uint s = 0; s < th.sg; ++s) at += g.n[s];
    for (uint w = w0; w < w1; ++w) {
        for (uint word = qg_word(bm, w, b_tail); word; word &= word - 1u, ++at)
            if (at < QG_BLOCKS) g.blocks[at] = w * 32 + ctz(word);
    }
    const uint total = g.n[0] + g.n[1] + g.n[2] + g.n[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return min(total, QG_BLOCKS);
}

// Cell i of the token: in its selected blocks, then from tail0 on
static inline uint qg_cell(QgTg g, uint i, QgShape s) {
    return i < s.n_sel * s.blk ? g.blocks[i / s.blk] * s.blk + i % s.blk : s.tail0 + (i - s.n_sel * s.blk);
}

// K or V of the 8 cells from c0 to threadgroup memory as f32 (a missing cell reads cell 0; its weight is 0)
template <typename T>
static inline void qg_stage(device const T* cache, QgTg g, QgShape s, uint c0, uint tid) {
    const ulong kv_row = ulong(s.nkv) * s.hd;
    for (uint e = tid; e < 8 * 64; e += 128) {
        const uint c = e / 64, d = (e % 64) * 4, i = c0 + c;
        const uint id = i < s.n_cells ? qg_cell(g, i, s) : 0u;
        const vec<T, 4> v = *(device const vec<T, 4>*)(cache + ulong(id) * kv_row + s.kvh * s.hd + d);
        *(threadgroup float4*)(g.kv + c * 256 + d) = float4(v);
    }
}

// Online softmax of one step for row r = 8 tile + head (thread r of the threadgroup): S from the 4 parts in a fixed
// order
static inline void qg_softmax(QgTg g, uint r, uint used, float scale) {
    const uint tile = r / 8, h = r % 8;
    threadgroup float* row = g.p + tile * 64 + h * 8;
    threadgroup const float* sp = g.sp + tile * 256;
    float s[8];
    const float m_old = g.m[r];
    float m_new = m_old;
    for (uint c = 0; c < 8; ++c) {
        const uint e = h * 8 + c;
        s[c] = ((sp[e] + sp[64 + e]) + sp[128 + e]) + sp[192 + e];
        if (c < used) m_new = max(m_new, s[c] * scale);
    }
    const float f = m_old == -INFINITY ? 0.0f : exp(m_old - m_new);
    float sum = 0.f;
    for (uint c = 0; c < 8; ++c) {
        const float p = c < used ? exp(s[c] * scale - m_new) : 0.0f;
        row[c] = p;
        sum += p;
    }
    g.m[r] = m_new;
    g.l[r] = g.l[r] * f + sum;
    g.dg[tile * 64 + h * 9] = f;
}

// One step of 8 cells: K staged, S parts (simdgroup sg: dimensions 64 sg ... 64 sg + 63), softmax, V staged, O += P V
template <uint R, typename T>
static inline void qg_step(QgKv<T> kv, QgTg g, QgShape s, uint c0, QgThread th, thread QgAcc<R>& a) {
    qg_stage<T>(kv.k, g, s, c0, th.tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < R; ++r) {
        simdgroup_float8x8 sc = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        for (uint k = 0; k < 8; ++k) {
            simdgroup_float8x8 b;
            simdgroup_load(b, g.kv + th.sg * 64 + k * 8, 256, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(sc, a.qa[r][k], b, sc);
        }
        simdgroup_store(sc, g.sp + r * 256 + th.sg * 64, 8);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (th.tid < 8 * R) qg_softmax(g, th.tid, min(8u, s.n_cells - c0), s.scale);
    qg_stage<T>(kv.v, g, s, c0, th.tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < R; ++r) {
        simdgroup_float8x8 p, d;
        simdgroup_load(p, g.p + r * 64, 8);
        simdgroup_load(d, g.dg + r * 64, 8);
        for (uint j = 0; j < 8; ++j) {
            simdgroup_float8x8 v;
            simdgroup_load(v, g.kv + th.sg * 64 + j * 8, 256);
            simdgroup_multiply(a.acc[r][j], d, a.acc[r][j]);
            simdgroup_multiply_accumulate(a.acc[r][j], p, v, a.acc[r][j]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

struct QgOut {
    device const float* q;  // for the gate
    device float* o;
    uint t, q_row, o_row;
};

// o[t][head] = O / l * sigmoid(gate) for the heads of the group; simdgroup sg owns columns 64 sg ... 64 sg + 63. Tile
// r writes only its heads from 8 r on (the heads it repeats come from the tile before).
template <uint R>
static inline void qg_store(QgOut out, QgTg g, QgShape s, QgThread th, thread QgAcc<R>& a) {
    threadgroup float* stage = g.sp + th.sg * 64;
    for (uint r = 0; r < R; ++r) {
        const uint h0 = qg_head0(s, r), first = s.kvh * s.group + 8 * r;
        for (uint j = 0; j < 8; ++j) {
            simdgroup_store(a.acc[r][j], stage, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = 0; e < 2; ++e) {
                const uint idx = th.lane + 32 * e, h = idx / 8, c = th.sg * 64 + j * 8 + idx % 8;
                if (h0 + h < first) continue;
                const float gate = out.q[ulong(out.t) * out.q_row + (h0 + h) * 2 * s.hd + s.hd + c];
                out.o[ulong(out.t) * out.o_row + (h0 + h) * s.hd + c] = stage[idx] / g.l[r * 8 + h] * sigmoidf(gate);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Grid (tokens of the slice, KV heads); 128 threads. A group of 8 (R = 1) or 9 to 16 (R = 2) query heads, head_dim
// 256 (the host checks both).
template <uint R, typename T>
kernel void attend_g_impl(device const float* q [[buffer(0)]], device const T* kc [[buffer(1)]],
                          device const T* vc [[buffer(2)]], device const uint* bits [[buffer(3)]],
                          device float* o [[buffer(4)]], constant AttnTParams& P [[buffer(5)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint blocks[QG_BLOCKS], n[4];
    threadgroup float kv[8 * 256], sp[R * 256], p[R * 64], dg[R * 64], m[8 * R], l[8 * R];
    const QgTg g{blocks, kv, sp, p, dg, m, l, n};
    const QgThread th{tid, sg, lane};
    const uint t = P.t_base + tg.x;
    if (t >= P.nb) return;  // the whole threadgroup
    const uint pos = P.pos0 + t, tail0 = (pos + 1) / P.blk * P.blk;
    if (tid < 64 * R) p[tid] = 0.f, dg[tid] = 0.f;
    if (tid < 8 * R) m[tid] = -INFINITY, l[tid] = 0.f;
    QgShape s{P.hd, P.nkv, P.blk, tg.y, P.nh / P.nkv, 0, tail0, 0, P.scale};
    s.n_sel = qg_blocks(bits + ulong(t) * P.bm_row, tail0 / P.blk, g, th);
    s.n_cells = s.n_sel * P.blk + (pos + 1 - tail0);
    QgAcc<R> a;
    for (uint r = 0; r < R; ++r) {
        device const float* qh = q + ulong(t) * P.q_row + qg_head0(s, r) * 2 * P.hd + sg * 64;
        for (uint k = 0; k < 8; ++k) {
            simdgroup_load(a.qa[r][k], qh + k * 8, 2 * P.hd);
            a.acc[r][k] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        }
    }
    for (uint c0 = 0; c0 < s.n_cells; c0 += 8) qg_step<R, T>(QgKv<T>{kc, vc}, g, s, c0, th, a);
    qg_store<R>(QgOut{q, o, t, P.q_row, P.o_row}, g, s, th, a);
}

// clang-format off
template [[host_name("attend_g")]] kernel void attend_g_impl<1, float>(
    device const float*, device const float*, device const float*, device const uint*, device float*,
    constant AttnTParams&, uint2, uint, uint, uint);
template [[host_name("attend_g_f16")]] kernel void attend_g_impl<1, half>(
    device const float*, device const half*, device const half*, device const uint*, device float*,
    constant AttnTParams&, uint2, uint, uint, uint);
template [[host_name("attend_g2")]] kernel void attend_g_impl<2, float>(
    device const float*, device const float*, device const float*, device const uint*, device float*,
    constant AttnTParams&, uint2, uint, uint, uint);
template [[host_name("attend_g2_f16")]] kernel void attend_g_impl<2, half>(
    device const float*, device const half*, device const half*, device const uint*, device float*,
    constant AttnTParams&, uint2, uint, uint, uint);
// clang-format on
