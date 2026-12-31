// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host-safe matvec layout constants, block-size helpers, and device task/batch descriptors shared by both pure-host
// C++ translation units and HIP kernel translation units (matvec_dev.h).
#pragma once

#include <algorithm>
#include <cstdint>

#include "backends/hip/kernels/matvec/matvec.h"

namespace tona::gpu {

constexpr int WAVE = 32;
constexpr int ROWS_PER_BLOCK = 8;  // 8 waves = 256 threads

// Elements and bytes per block of a format; the sub-blocks of 32 values live inside (see dot_sub). F32, F16 and BF16
// are listed with the block of 32 that dot_sub reads; their rows are sized by row_bytes_of directly.
struct BlockFmt {
    uint32_t type;
    int elems, bytes;
};
constexpr BlockFmt kBlockFmts[] = {
    {0, 32, 128},   {1, 32, 64},    {30, 32, 64},     {8, 32, 34},   {20, 32, 18},  {42, 64, 18},   {12, 256, 144},
    {13, 256, 176}, {14, 256, 210}, {1019, 256, 210}, {22, 256, 82}, {18, 256, 98}, {21, 256, 110}, {23, 256, 136},
    {16, 256, 66},  {40, 64, 36},   {17, 256, 74},    {19, 256, 50}, {29, 256, 56},
};
constexpr BlockFmt block_fmt(uint32_t type) {
    for (const BlockFmt& f : kBlockFmts)
        if (f.type == type) return f;
    return {type, 0, 0};
}
template <uint32_t T>
constexpr int blk_bytes() {
    return block_fmt(T).bytes;
}
template <uint32_t T>
constexpr int blk_elems() {
    return block_fmt(T).elems ? block_fmt(T).elems : 256;
}

inline int64_t row_bytes_of(uint32_t type, int64_t in) {
    if (type == 0) return in * 4;
    if (type == 1 || type == 30) return in * 2;
    const BlockFmt f = block_fmt(type);
    return f.elems ? in / f.elems * f.bytes : -1;
}

// Largest power of two <= 32 that divides the number of sub-blocks
inline int lanes_per_row(int64_t in) {
    const int64_t subs = in / 32;
    return (int)std::min<int64_t>(WAVE, subs & -subs);
}

// One task of the chain; base = position of its first row in the flat row sequence of the phase.
// int8 path (xq != null): unit = group of 32/L rows that one wave computes at once; otherwise one row.
// Variable per token (megakernel): w += slots[slot_e] * slot_stride (expert slot), y += pos * y_pos_stride
// (KV cache). act_scale != 0: y = silu(y * act_scale).
struct DevTask {
    const uint8_t* w;
    const float* x;
    float* y;
    const int8_t* xq;
    const Q8Meta* xm;
    int64_t rows, units, row_bytes, base;
    uint32_t type;
    int32_t in, L;
    int32_t slot_e = -1;
    int64_t slot_stride = 0, y_pos_stride = 0;
    float act_scale = 0;
    // Group of n_exp experts of the same shape: units [e * upe, (e + 1) * upe) belong to expert e with slot
    // slots[slot_e + e]; x, xq, xm and y move by the strides per expert (elements resp. bytes)
    int32_t n_exp = 1, upe = 0;
    int64_t x_e = 0, y_e = 0;
    // several vectors (verify pass): vector b reads x + b * xb (int8 likewise, metadata xb/32), writes y + b * yb
    int64_t xb = 0, yb = 0;
    // float path with few rows: unit = (row, token), units = rows * tsplit (tokens per pass). Otherwise one wave
    // computed all tokens of a row one after the other, which took 43 us in a single block for the 4 rows of 10,240
    // of the inject in gr.down.
    int32_t tsplit = 0;
    // 1: dense int8 task with a valid float x (x, stride xb): on a wide pass (Batch::wide) it runs through
    // wide_loop (f16 WMMA)
    int32_t wide = 0;
};

// Variable per launch: position, number of vectors, expert slots and masks (bit b: vector b uses expert e)
struct Batch {
    const int32_t* slots = nullptr;
    const uint32_t* masks = nullptr;
    int64_t pos = 0;
    int nb = 1;
    // >= 0: expert groups compute only their first n_u experts (units at run time), possibly none
    int n_u = -1;
    // != null: x of all int8 tasks of the phase is in LDS (same strides as in device memory)
    const int8_t* lx = nullptr;
    const Q8Meta* lm = nullptr;
    // Pass wide enough for wide_loop (nb >= TONA_WIDE_MIN): tasks with DevTask::wide compute 16 rows per wave by WMMA
    bool wide = false;
};

}  // namespace tona::gpu
