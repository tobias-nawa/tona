// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "gguf/quant.h"
#include "models/mineru/gpu_reader.h"
#include "models/mineru/oracle_ops.h"
#include "models/mineru/oracle_vision.h"

namespace tona::mineru {

namespace {

int64_t bytes_of(const TensorInfo* t) { return t ? static_cast<int64_t>(t->bytes) : 0; }

int64_t f32_bytes(const TensorInfo* t) { return t ? static_cast<int64_t>(t->elements()) * 4 : 0; }

int64_t layer_matrices(const VisionLayerWeights& l) {
    return bytes_of(l.q) + bytes_of(l.k) + bytes_of(l.v) + bytes_of(l.out) + bytes_of(l.up) + bytes_of(l.down);
}

int64_t layer_params(const VisionLayerWeights& l) {
    return f32_bytes(l.ln1_w) + f32_bytes(l.ln1_b) + f32_bytes(l.q_b) + f32_bytes(l.k_b) + f32_bytes(l.v_b) +
           f32_bytes(l.out_b) + f32_bytes(l.ln2_w) + f32_bytes(l.ln2_b) + f32_bytes(l.up_b) + f32_bytes(l.down_b);
}

// Activations of one image of n patches: the residual stream (F32), the normed copy, the attention output, the qkv rows
// and the up projection (F16 for the matrix units), the F32 output of the widest matrix product, the patch input and
// the rotary tables; per language-model row the merged output (F32).
int64_t tower_work_bytes(const VisionHparams& v, int64_t n) {
    const int64_t e = v.n_embd, ff = v.n_ff;
    const int64_t residual = n * e * 4, normed = n * e * 2, att = n * e * 2, qkv = n * 3 * e * 2, up = n * ff * 2;
    const int64_t product = n * std::max(3 * e, ff) * 4;
    // patch rows padded to a multiple of 32 for the matrix product; the attention block table: 64 queries per entry,
    // one extra entry per image (an image has at least 4 patches)
    const int64_t patch_cols = (3 * v.patch * v.patch + 31) / 32 * 32;
    const int64_t input = n * patch_cols * 2 + (n / 64 + n / 4 + 1) * 16, rotary = n * v.head_dim / 2 * 2 * 4;
    const int64_t out = n / (v.merge * v.merge) * v.proj_dim * 4;
    return residual + normed + att + qkv + up + product + input + rotary + out;
}

int64_t text_weight_bytes(const TextWeights& tw) {
    int64_t b = bytes_of(tw.tok_embd) + f32_bytes(tw.out_norm);
    for (const TextLayerWeights& l : tw.layers) {
        b += bytes_of(l.q) + bytes_of(l.k) + bytes_of(l.v) + bytes_of(l.o) + bytes_of(l.gate) + bytes_of(l.up) +
             bytes_of(l.down);
        b += f32_bytes(l.attn_norm) + f32_bytes(l.ffn_norm) + f32_bytes(l.q_bias) + f32_bytes(l.k_bias) +
             f32_bytes(l.v_bias);
    }
    return b;
}

// Per row of a pass: the residual (F32), the normed rows, the attention output and the rotated q (F16), the products of
// q, k, v, gate, up and down (F32), the activation (F16) and the row record; per sequence the logits (F32) and its page
// table. The cache itself is text_kv.
int64_t text_work_bytes(const TextHparams& t, const ReaderLimits& lim) {
    const int64_t d = t.n_embd, kvd = static_cast<int64_t>(t.n_head_kv) * t.head_dim, ff = t.n_ff;
    const int64_t row = d * (4 + 2 + 2 + 2 + 4 + 4) + 2 * kvd * 4 + ff * (4 + 4 + 2) + 24;
    return lim.max_rows * row + static_cast<int64_t>(lim.max_seqs) * (static_cast<int64_t>(t.n_vocab) * 4 + 4096);
}

}  // namespace

ReaderLimits reader_limits(const TextHparams& text, const VisionHparams& vision) {
    ReaderLimits l;
    l.max_patches = kMaxPixels / (vision.patch * vision.patch);
    l.max_rows = text.n_ctx / 4;
    l.kv_tokens = 2 * text.n_ctx;
    return l;
}

ReaderBytes reader_bytes(const TextHparams& text, const TextWeights& tw, const VisionHparams& vision,
                         const VisionWeights& vw, const ReaderLimits& lim) {
    ReaderBytes b;
    for (const VisionLayerWeights& l : vw.layers) {
        b.tower_weights += layer_matrices(l);
        b.tower_layer = std::max(b.tower_layer, layer_matrices(l));
        b.tower_params += layer_params(l);
    }
    const int64_t patch_in = 3LL * vision.patch * vision.patch;
    b.tower_fixed += vision.n_embd * ((patch_in + 31) / 32 * 32) * 2 + bytes_of(vw.mm0_w) +
                     bytes_of(vw.mm2_w);  // merged kernel, F16
    b.tower_params += f32_bytes(vw.post_ln_w) + f32_bytes(vw.post_ln_b) + f32_bytes(vw.mm0_b) + f32_bytes(vw.mm2_b);
    b.tower_work = tower_work_bytes(vision, lim.max_patches);
    b.text_weights = text_weight_bytes(tw);
    b.text_kv = static_cast<int64_t>(lim.kv_tokens) * text.n_layer * 2 * text.n_head_kv * text.head_dim * 2;
    b.text_work = text_work_bytes(text, lim);
    return b;
}

GpuPlacement choose_placement(const ReaderBytes& need, int64_t available) {
    if (available >= need.resident()) return GpuPlacement::Resident;
    if (available >= need.streamed()) return GpuPlacement::Streamed;
    return GpuPlacement::None;
}

std::vector<float> first_frame_patches(const PreparedImage& img, const VisionHparams& hp) {
    const int64_t n = static_cast<int64_t>(img.grid_h) * img.grid_w, plane = static_cast<int64_t>(hp.patch) * hp.patch;
    const int64_t row = 3 * hp.temporal * plane;
    std::vector<float> out(static_cast<size_t>(n * 3 * plane));
    for (int64_t p = 0; p < n; ++p) {
        for (int c = 0; c < 3; ++c) {
            std::copy_n(img.pixels.data() + p * row + static_cast<int64_t>(c) * hp.temporal * plane, plane,
                        out.data() + (p * 3 + c) * plane);
        }
    }
    return out;
}

std::vector<float> merged_patch_weights(const VisionWeights& w, const VisionHparams& hp) {
    const int64_t rows = hp.n_embd, cols = 3LL * hp.patch * hp.patch;
    std::vector<float> out(static_cast<size_t>(rows * cols), 0.0f), tmp(static_cast<size_t>(cols));
    for (const TensorInfo* t : w.patch_embd) {
        if (!t || static_cast<int64_t>(t->elements()) != rows * cols) {
            throw std::runtime_error("MinerU: the patch embedding has an unexpected shape");
        }
        for (int64_t r = 0; r < rows; ++r) {
            // the 4D kernel [14, 14, 3, width] is a matrix of rows of 14 * 14 * 3 weights (expand_row would read rows
            // of 14)
            dequantize_rows(t->type, t->data, r, 1, cols, tmp.data());
            for (int64_t c = 0; c < cols; ++c) out[static_cast<size_t>(r * cols + c)] += tmp[static_cast<size_t>(c)];
        }
    }
    return out;
}

RotaryTables vision_rotary_tables(int grid_h, int grid_w, const VisionHparams& hp) {
    const std::vector<float> ang = ref::vision_rope_angles(grid_h, grid_w, hp.merge, hp.head_dim, hp.rope_base);
    RotaryTables t;
    t.cos.resize(ang.size());
    t.sin.resize(ang.size());
    for (size_t i = 0; i < ang.size(); ++i) {
        t.cos[i] = std::cos(ang[i]);
        t.sin[i] = std::sin(ang[i]);
    }
    return t;
}

}  // namespace tona::mineru
