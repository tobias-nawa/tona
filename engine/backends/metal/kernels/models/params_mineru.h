// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Parameter structs of the page reader's kernels (mineru_text.metal, mineru_tower.metal), shared by MSL and the host
// like the rest of params.h, which includes this file at its end
#pragma once

TONA_METAL_BEGIN

// The page reader's language model (models/mineru/text.mm, kernels/mineru_text.metal). A row of a pass: its sequence,
// its position (it sees 0 .. at), its cache row and its three rotary positions; the layout of mineru::gpu::TextRow
struct MrTextRow {
    int seq, at, cache_row, pos_t, pos_h, pos_w;
};

struct MrNormParams {
    uint d, use_rows;  // use_rows: output row i reads row rows[i] of x
    float eps;
};

// sec_t, sec_h: the pair index where the height and the width sections of M-RoPE start
struct MrQkvParams {
    uint n_head, n_kv, hd, sec_t, sec_h;
};

struct MrAttnParams {
    uint n_head, n_kv, hd, pages_per_seq, page_rows;
    float scale;
};

// The page reader's vision tower (models/mineru/tower.mm, kernels/mineru_tower.metal)
struct MtNormParams {
    uint d;
    float eps;
};

struct MtQkvParams {
    uint heads, hd;
    float scale;  // 1 / sqrt(hd), applied to q
};

struct MtEltParams {
    uint count, cols, act;  // act: 0 quick GELU, 1 GELU with erf, 2 GELU with tanh
};

struct MtAttnParams {
    uint heads;
};

// A group of queries and the keys it sees (the patches of its image); the layout of mineru::gpu::AttnBlock
struct MtAttnBlock {
    int q0, qn, k_begin, k_end;
};

TONA_METAL_END
