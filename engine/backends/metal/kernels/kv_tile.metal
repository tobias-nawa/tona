// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A threadgroup tile of dequantized K and V cells, shared by the int8 decode attention of Ornith and Bolt
// (attend_group_q8.metal), Ministral (ministral3_kv8.metal) and Inkling (inkling.metal). Their simdgroups are the Q
// heads of one KV head and read the same cells; converting the cells in every simdgroup made the kernel ALU-bound, 2.1x
// the F16 time on Ornith at 64K cells (research/measurements/2026-12-24-mac-ornith-kv8.md). All threads of the
// threadgroup convert KV_TILE cells once, every simdgroup reads them from the tile. A value is the one the format's own
// read gives, so the bits stay those of the kernel that converts per simdgroup.

// 8 cells: 2 * 8 * 256 * 4 = 16 KB of threadgroup memory at head 256, half of the 32 KB of a threadgroup; 8 cells
// beat 4 and 12 in the 64K microbenchmark (same measurement file)
constant uint KV_TILE = 8;

struct KvTile {
    threadgroup float* k;
    threadgroup float* v;
};

// Cells [t0, t0 + tn) into the tile, all threads of the threadgroup. Src::kv4(cell, w, k, v) gives values 4w .. 4w + 3
// of K and V of its KV head at a cell, in the format's own rounding.
template <uint HD, class Src>
static inline void kv_stage(KvTile t, thread const Src& src, uint2 t0_tn, uint2 tid_nt) {
    constexpr uint W = HD / 4;
    const uint t0 = t0_tn.x, tn = t0_tn.y;
    for (uint i = tid_nt.x; i < tn * W; i += tid_nt.y) {
        const uint cell = i / W, w = i % W;
        float4 k, v;
        src.kv4(t0 + cell, w, k, v);
        *(threadgroup float4*)(t.k + cell * HD + 4 * w) = k;
        *(threadgroup float4*)(t.v + cell * HD + 4 * w) = v;
    }
}

// A cell of the tile that starts at cell t0, in attend_group.metal's lane layout (dims 4 lane .. and, at head 256,
// 128 + 4 lane ..)
template <uint HD>
static inline float4 kv_tile_row(threadgroup const float* x, uint t0, uint c, uint lane, uint half_ = 0) {
    return ((threadgroup const float4*)(x + (c - t0) * HD))[lane + 32 * half_];
}

#define KV_TILE_DECL(HD_)                                         \
    threadgroup float tk_[KV_TILE * (HD_)], tv_[KV_TILE * (HD_)]; \
    const KvTile tile { tk_, tv_ }
