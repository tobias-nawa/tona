// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Additional shared device kernels (HIP and CUDA) for inkling2v, pixtral, and nemotron_omni vision towers.
#pragma once

#include <cstdint>

#include "media/image/gpu/tower_kernels.h"

namespace tona::vision::dev {

struct NormCfg {
    int n, d;
    float eps;
};

// One block per row: y = x / sqrt(mean(x^2) + eps) * w
__global__ void k_rms_norm(const float* x, const float* w, float* y, int d, float eps) {
    __shared__ float red[32];
    const float* xr = x + size_t(blockIdx.x) * d;
    float v = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) v += xr[i] * xr[i];
    const float inv = 1.0f / sqrtf(block_sum(v, red) / float(d) + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) y[size_t(blockIdx.x) * d + i] = xr[i] * inv * w[i];
}

struct RopeNormalArgs {
    float* qkv;       // [n][3 E]: Q at 0, K at E
    const int2* pos;  // (.x = pos_a, .y = pos_b) per token
    int n, heads, D, E;
    float freq_scale_odd;  // 1.0f (inkling2v) or 10000^(-2/D) (pixtral)
};

// 2D RoPE on adjacent pairs (2p, 2p+1) split at D/2: first D/4 pairs use pos.x, next D/4 use pos.y * freq_scale_odd.
__global__ void k_rope_normal(RopeNormalArgs a) {
    const int r = blockIdx.x, half = a.D / 2, quarter = a.D / 4;
    const float scale = powf(10000.0f, -2.0f / float(half));
    const int p = threadIdx.x % half, which = threadIdx.x / half;  // which: 0 = Q, 1 = K
    if (which > 1) return;
    const bool second = p >= quarter;
    const int k = second ? (p - quarter) : p;
    float t = float(second ? a.pos[r].y : a.pos[r].x);
    if (second) t *= a.freq_scale_odd;
    for (int s = 0; s < k; s++) t *= scale;
    const float c = cosf(t), sn = sinf(t);
    for (int h = 0; h < a.heads; h++) {
        float* ptr = a.qkv + size_t(r) * 3 * a.E + size_t(which) * a.E + size_t(h) * a.D;
        const float x0 = ptr[2 * p], x1 = ptr[2 * p + 1];
        ptr[2 * p] = x0 * c - x1 * sn;
        ptr[2 * p + 1] = x0 * sn + x1 * c;
    }
}

// Residual update with per-channel LayerScale: x[r, c] += delta[r, c] * scale[c]
__global__ void k_layerscale_add(float* x, const float* delta, const float* scale, int n, int d) {
    const size_t total = size_t(n) * size_t(d);
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) x[idx] += delta[idx] * scale[idx % size_t(d)];
}

// Elementwise SwiGLU activation: up[i] = silu(gate[i]) * up[i]
__global__ void k_swiglu(const float* gate, float* up, size_t total) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        const float g = gate[idx];
        up[idx] = (g / (1.0f + expf(-g))) * up[idx];
    }
}

struct MergeArgs {
    const float* src;  // [n_reg + grid_h * grid_w][E]
    float* dst;        // [p_y * p_x][4 * E]
    int n_reg, grid_w, grid_h, E;
};

// Spatial 2x2 merge (spatial (dy, dx) outer, channel e inner), stripping leading n_reg tokens.
__global__ void k_merge_spatial(MergeArgs a) {
    const int px = a.grid_w / 2, py = a.grid_h / 2;
    const size_t total = size_t(px) * size_t(py) * 4 * size_t(a.E);
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int e = int(idx % size_t(a.E));
    const size_t slot = idx / size_t(a.E);
    const int sub = int(slot % 4);
    const int tok = int(slot / 4);
    const int ty = tok / px, tx = tok % px;
    const int dy = sub / 2, dx = sub % 2;
    const size_t sr = size_t(a.n_reg) + size_t(ty * 2 + dy) * size_t(a.grid_w) + size_t(tx * 2 + dx);
    a.dst[idx] = a.src[sr * size_t(a.E) + size_t(e)];
}

// Pixtral unfold 2x2 merge (channel e outer, spatial (dy, dx) inner).
__global__ void k_merge_unfold(MergeArgs a) {
    const int px = a.grid_w / 2, py = a.grid_h / 2;
    const size_t total = size_t(px) * size_t(py) * 4 * size_t(a.E);
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int sub = int(idx % 4);
    const size_t slot = idx / 4;
    const int e = int(slot % size_t(a.E));
    const int tok = int(slot / size_t(a.E));
    const int ty = tok / px, tx = tok % px;
    const int dy = sub / 2, dx = sub % 2;
    const size_t sr = size_t(ty * 2 + dy) * size_t(a.grid_w) + size_t(tx * 2 + dx);
    a.dst[idx] = a.src[sr * size_t(a.E) + size_t(e)];
}

struct BreakArgs {
    const float* src;  // [p_y * p_x][proj_dim]
    const float* brk;  // [proj_dim]
    float* dst;        // [p_y * p_x + p_y - 1][proj_dim]
    int px, py, proj_dim;
};

// One block per output row: inserts brk after each merged row 0 .. py - 2.
__global__ void k_insert_img_break(BreakArgs a) {
    const int out_r = int(blockIdx.x);
    const int ty = out_r / (a.px + 1), col = out_r % (a.px + 1);
    const float* src_row = (col == a.px) ? a.brk : a.src + size_t(ty * a.px + col) * size_t(a.proj_dim);
    float* dst_row = a.dst + size_t(out_r) * size_t(a.proj_dim);
    for (int i = threadIdx.x; i < a.proj_dim; i += blockDim.x) dst_row[i] = src_row[i];
}

}  // namespace tona::vision::dev
