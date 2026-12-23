// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// QSA layer of one token, as engine/models/qwen4exp/ref/ref_qwen4exp.cpp Qwen4ExpOracle::qsa: the indexer pools raw
// keys per block, scores the blocks, and attention runs over the top blocks plus the block in progress. Needs
// ops.metal.

static inline float tg_max(float v, threadgroup float* tmp, uint sg, uint lane) {
    v = simd_max(v);
    if (lane == 0) tmp[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = tmp[0];
    for (uint i = 1; i < 8; ++i) m = max(m, tmp[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return m;
}

static inline device const float* raw_at(device const float* keys, device const float* ring, constant PoolParams& P,
                                         uint p) {
    return p >= P.pass_pos ? keys + ulong(P.row0 + p - P.pass_pos) * P.idim
                           : ring + ulong(P.ring ? p % P.ring : p) * P.idim;
}

struct PoolIo {
    device const float* keys;  // raw keys of the pass
    device const float* ring;  // earlier raw keys
    device float* pool;
    device const float* w;   // the indexer's k_norm
    device const float* cs;  // RoPE table of the block's first position
};

struct PoolTg {
    uint tid, sg, lane;
    threadgroup float* tmp;  // [8]
    threadgroup float* v;    // [512]
};

// Block b0 of blk positions is complete: mean of its raw keys (this pass's keys, the earlier ones from the ring), RMS
// norm with the indexer's k_norm, RoPE at the block's first position into its pool row
static inline void pool_block(PoolIo io, constant PoolParams& P, uint b0, PoolTg t) {
    const uint tid = t.tid;
    threadgroup float* v = t.v;
    for (uint i = tid; i < P.idim; i += 256) {
        float s = 0.f;
        for (uint m = 0; m < P.blk; ++m) s += raw_at(io.keys, io.ring, P, b0 + m)[i];
        v[i] = s * (1.0f / float(P.blk));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ss = 0.f;
    for (uint i = tid; i < P.idim; i += 256) ss += v[i] * v[i];
    ss = tg_sum(ss, t.tmp, tid, t.sg, t.lane);
    const float scale = 1.0f / sqrt(ss / float(P.idim) + P.eps);
    for (uint i = tid; i < P.idim; i += 256) v[i] = v[i] * scale * io.w[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint h = P.rope_dims / 2;
    if (tid < h) {
        const float c = io.cs[tid], s = io.cs[h + tid], x0 = v[tid], x1 = v[tid + h];
        v[tid] = x0 * c - x1 * s;
        v[tid + h] = x0 * s + x1 * c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* out = io.pool + (b0 / P.blk) * P.idim;
    for (uint i = tid; i < P.idim; i += 256) out[i] = v[i];
}

// One block (P.b0). One threadgroup of 256.
kernel void idx_pool(device const float* keys [[buffer(0)]], device const float* ring [[buffer(1)]],
                     device float* pool [[buffer(2)]], device const float* w [[buffer(3)]],
                     device const float* cs [[buffer(4)]], constant PoolParams& P [[buffer(5)]],
                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[8], v[512];
    pool_block(PoolIo{keys, ring, pool, w, cs}, P, P.b0, PoolTg{tid, sg, lane, tmp, v});
}

// Batched prefill idx_pool: threadgroup tg pools block P.b0 + tg * P.blk using cs + tg * P.rope_dims.
kernel void idx_pool_batch(device const float* keys [[buffer(0)]], device const float* ring [[buffer(1)]],
                           device float* pool [[buffer(2)]], device const float* w [[buffer(3)]],
                           device const float* cs [[buffer(4)]], constant PoolParams& P [[buffer(5)]],
                           uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[8], v[512];
    pool_block(PoolIo{keys, ring, pool, w, cs + ulong(tg) * P.rope_dims}, P, P.b0 + tg * P.blk,
               PoolTg{tid, sg, lane, tmp, v});
}

// The raw keys later passes still need into the ring (after the pool kernels of the pass read it)
kernel void raw_store(device const float* keys [[buffer(0)]], device float* ring [[buffer(1)]],
                      constant RawStoreParams& P [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= P.n * P.idim) return;
    const uint p = P.first + i / P.idim, c = i % P.idim;
    ring[ulong(P.ring ? p % P.ring : p) * P.idim + c] = keys[ulong(P.row0 + p - P.pass_pos) * P.idim + c];
}

// score[b] = sum over heads of ReLU(q_h . k_b) / sqrt(idim); NaN becomes -FLT_MAX (backend/nan_guard.h). One
// simdgroup per block.
kernel void idx_score(device const float* q [[buffer(0)]], device const float* pool [[buffer(1)]],
                      device float* score [[buffer(2)]], constant ScoreParams& P [[buffer(3)]],
                      uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint b = tg * nsg + sg;
    if (b >= P.n_pool) return;
    float s = 0.f;
    for (uint h = 0; h < P.heads; ++h) {
        float d = 0.f;
        for (uint i = lane; i < P.idim; i += 32) d += q[h * P.idim + i] * pool[b * P.idim + i];
        s += max(simd_sum(d), 0.0f);
    }
    s /= sqrt(float(P.idim));
    if (lane == 0) score[b] = isnan(s) ? -FLT_MAX : clamp(s, -FLT_MAX, FLT_MAX);
}

// Decode attention, split over the cells (flash-decoding): threadgroup (part p, Q head h) takes cells
// p * ATTN_PART ... of the token's list and writes its unnormalized output, its maximum and its exp sum to
// part[h][p] = [hd | max | sum]; attend_join combines them. The split depends on the cell count alone (the position),
// never on the width of the pass. q holds per head [q hd | gate hd]; K and V caches [pos][nkv][hd] in f32 or half
// (attend_part_f16); hd a multiple of 128. 256 threads: simdgroup g scores the cells g, g + 8, ... of the part, thread
// i accumulates V column i.
template <typename T>
kernel void attend_part_impl(device const float* q [[buffer(0)]], device const T* kc [[buffer(1)]],
                             device const T* vc [[buffer(2)]], device const int* cells [[buffer(3)]],
                             device float* part [[buffer(4)]], constant AttnParams& P [[buffer(5)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[8];
    threadgroup float sc[ATTN_PART];
    const uint h = tg.y, c0 = tg.x * ATTN_PART, n = min(ATTN_PART, P.ncells - c0);
    const uint kvh = h / (P.nh / P.nkv);
    device const float4* qh = (device const float4*)(q + h * 2 * P.hd);
    for (uint c = sg; c < n; c += 8) {
        device const vec<T, 4>* k = (device const vec<T, 4>*)(kc + (ulong(cells[c0 + c]) * P.nkv + kvh) * P.hd);
        float d = 0.f;
        for (uint i = lane; i < P.hd / 4; i += 32) d += dot(qh[i], float4(k[i]));
        d = simd_sum(d);
        if (lane == 0) sc[c] = d * P.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr float LOG2E = 1.4426950408889634f;
    const float mx = tg_max(tid < n ? sc[tid] : -INFINITY, tmp, sg, lane);
    const float e = tid < n ? fast::exp2((sc[tid] - mx) * LOG2E) : 0.f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < n) sc[tid] = e;
    const float sum = tg_sum(e, tmp, tid, sg, lane);  // its barriers also publish sc
    device float* out = part + (ulong(h) * ATTN_PARTS + tg.x) * (P.hd + 2);
    for (uint i = tid; i < P.hd; i += 256) {
        float acc = 0.f;
        for (uint c = 0; c < n; ++c) acc += sc[c] * float(vc[(ulong(cells[c0 + c]) * P.nkv + kvh) * P.hd + i]);
        out[i] = acc;
    }
    if (tid == 0) out[P.hd] = mx, out[P.hd + 1] = sum;
}

// clang-format off
template [[host_name("attend_part")]] kernel void attend_part_impl<float>(
    device const float*, device const float*, device const float*, device const int*, device float*,
    constant AttnParams&, uint2, uint, uint, uint);
template [[host_name("attend_part_f16")]] kernel void attend_part_impl<half>(
    device const float*, device const half*, device const half*, device const int*, device float*,
    constant AttnParams&, uint2, uint, uint, uint);
// clang-format on

// The parts of Q head h, in part order, scaled to the common maximum, times sigmoid(gate). One threadgroup of 256 per
// head; computes per-part weights once in parallel into threadgroup SRAM with fast::exp2.
kernel void attend_join(device const float* q [[buffer(0)]], device const float* part [[buffer(1)]],
                        device float* o [[buffer(2)]], constant AttnParams& P [[buffer(3)]],
                        uint h [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr float LOG2E = 1.4426950408889634f;
    threadgroup float sm_w[ATTN_PARTS], sm_tmp[8];
    const uint parts = (P.ncells + ATTN_PART - 1) / ATTN_PART, stride = P.hd + 2;
    device const float* ph = part + ulong(h) * ATTN_PARTS * stride;
    const float m_p = tid < parts ? ph[tid * stride + P.hd] : -INFINITY;
    const float mx = tg_max(m_p, sm_tmp, sg, lane);
    const float w_p = (tid < parts && m_p > -INFINITY) ? fast::exp2((m_p - mx) * LOG2E) : 0.f;
    if (tid < parts) sm_w[tid] = w_p;
    const float sum = tg_sum(tid < parts ? w_p * ph[tid * stride + P.hd + 1] : 0.f, sm_tmp, tid, sg, lane);
    const float inv_sum = 1.0f / sum;
    device const float* gate = q + h * 2 * P.hd + P.hd;
    for (uint i = tid; i < P.hd; i += 256) {
        float acc = 0.f;
        for (uint p = 0; p < parts; ++p) acc += sm_w[p] * ph[p * stride + i];
        o[h * P.hd + i] = acc * inv_sum * sigmoidf(gate[i]);
    }
}
