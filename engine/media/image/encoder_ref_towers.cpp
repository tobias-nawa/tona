// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CPU reference forward passes for inkling2v, pixtral, and nemotron_omni vision towers.
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "cpu/team_pool.h"
#include "media/image/encoder_ref_ops.h"

namespace tona::vision::ref_detail {

namespace {

std::vector<float> opt_f32(const TensorInfo* t) { return t ? tensor_f32(*t) : std::vector<float>{}; }
const std::vector<float>* opt_ptr(const std::vector<float>& v) { return v.empty() ? nullptr : &v; }

void add_scaled(std::vector<float>& x, const std::vector<float>& delta, const std::vector<float>& scale, int n, int E) {
    if (scale.empty()) {
        for (size_t i = 0; i < x.size(); i++) x[i] += delta[i];
        return;
    }
    for (int r = 0; r < n; r++)
        for (int e = 0; e < E; e++) x[size_t(r) * E + e] += delta[size_t(r) * E + e] * scale[size_t(e)];
}

// Spatial 2x2 merge (spatial (dy, dx) outer, channel e inner), stripping leading n_reg tokens.
std::vector<float> merge_spatial(const std::vector<float>& x, int n_reg, int grid_w, int grid_h, int E) {
    const int py = grid_h / 2, px = grid_w / 2;
    std::vector<float> out(size_t(py) * px * 4 * E);
    for (int ty = 0; ty < py; ty++) {
        for (int tx = 0; tx < px; tx++) {
            const size_t tok = size_t(ty) * px + tx;
            for (int dy = 0; dy < 2; dy++) {
                for (int dx = 0; dx < 2; dx++) {
                    const size_t sr = size_t(n_reg) + size_t(ty * 2 + dy) * grid_w + (tx * 2 + dx);
                    std::copy_n(&x[sr * E], E, &out[(tok * 4 + size_t(dy * 2 + dx)) * E]);
                }
            }
        }
    }
    return out;
}

// Pixtral unfold merge (channel e outer, spatial (dy, dx) inner).
std::vector<float> merge_unfold(const std::vector<float>& x, int grid_w, int grid_h, int E) {
    const int py = grid_h / 2, px = grid_w / 2;
    std::vector<float> out(size_t(py) * px * 4 * E);
    for (int ty = 0; ty < py; ty++) {
        for (int tx = 0; tx < px; tx++) {
            const size_t tok = size_t(ty) * px + tx;
            for (int e = 0; e < E; e++) {
                float* dst = &out[tok * 4 * E + size_t(e) * 4];
                for (int dy = 0; dy < 2; dy++)
                    for (int dx = 0; dx < 2; dx++)
                        dst[dy * 2 + dx] = x[(size_t(ty * 2 + dy) * grid_w + (tx * 2 + dx)) * E + e];
            }
        }
    }
    return out;
}

void block_ln_gelu(std::vector<float>& x, int n, const TowerDims& d, const TowerLayer& l,
                   const std::vector<std::pair<int, int>>* rope_pos) {
    const int E = d.n_embd;
    std::vector<float> h = x, q, k, v, qkv, att, proj, up, down;
    layer_norm(h, n, E, tensor_f32(*l.ln1_w), tensor_f32(*l.ln1_b), d.eps);
    const auto qb = tensor_f32(*l.q_b), kb = tensor_f32(*l.k_b), vb = tensor_f32(*l.v_b);
    linear(h, n, {tensor_f32(*l.q_w), &qb, E, E}, q);
    linear(h, n, {tensor_f32(*l.k_w), &kb, E, E}, k);
    linear(h, n, {tensor_f32(*l.v_w), &vb, E, E}, v);
    pack_qkv(q, k, v, n, E, qkv);
    if (rope_pos) rope_normal(qkv, n, d, *rope_pos, false);
    attention(qkv, n, E, d.n_head, att);
    const auto ob = tensor_f32(*l.out_b);
    linear(att, n, {tensor_f32(*l.out_w), &ob, E, E}, proj);
    add_scaled(x, proj, opt_f32(l.ls1_w), n, E);
    h = x;
    layer_norm(h, n, E, tensor_f32(*l.ln2_w), tensor_f32(*l.ln2_b), d.eps);
    const auto ub = tensor_f32(*l.up_b), db = tensor_f32(*l.down_b);
    linear(h, n, {tensor_f32(*l.up_w), &ub, E, d.n_ff}, up);
    for (float& val : up) val = gelu_erf(val);
    linear(up, n, {tensor_f32(*l.down_w), &db, d.n_ff, E}, down);
    add_scaled(x, down, opt_f32(l.ls2_w), n, E);
}

void block_pixtral(std::vector<float>& x, int n, const TowerDims& d, const TowerLayer& l,
                   const std::vector<std::pair<int, int>>& rope_pos) {
    const int E = d.n_embd;
    std::vector<float> h = x, q, k, v, qkv, att, proj, gate, up, down;
    rms_norm(h, n, E, tensor_f32(*l.ln1_w), d.eps);
    linear(h, n, {tensor_f32(*l.q_w), nullptr, E, E}, q);
    linear(h, n, {tensor_f32(*l.k_w), nullptr, E, E}, k);
    linear(h, n, {tensor_f32(*l.v_w), nullptr, E, E}, v);
    pack_qkv(q, k, v, n, E, qkv);
    rope_normal(qkv, n, d, rope_pos, true);
    attention(qkv, n, E, d.n_head, att);
    linear(att, n, {tensor_f32(*l.out_w), nullptr, E, E}, proj);
    for (size_t i = 0; i < x.size(); i++) x[i] += proj[i];
    h = x;
    rms_norm(h, n, E, tensor_f32(*l.ln2_w), d.eps);
    linear(h, n, {tensor_f32(*l.gate_w), nullptr, E, d.n_ff}, gate);
    linear(h, n, {tensor_f32(*l.up_w), nullptr, E, d.n_ff}, up);
    for (size_t i = 0; i < up.size(); i++) up[i] = silu(gate[i]) * up[i];
    linear(up, n, {tensor_f32(*l.down_w), nullptr, d.n_ff, E}, down);
    for (size_t i = 0; i < x.size(); i++) x[i] += down[i];
}

void conv_patches_raster(const std::vector<float>& w, const std::vector<float>& img, const Plan& plan,
                         const TowerDims& d, const std::vector<float>* pos, std::vector<float>& out) {
    const int E = d.n_embd, P = d.patch, W = plan.grid_w, H = plan.grid_h;
    const size_t plane = size_t(plan.px_w) * plan.px_h;
    const size_t kernel_elems = size_t(3) * P * P;
    const int n_patches = W * H;
    const int row_offset = int(out.size() / size_t(E)) - n_patches;
    cpu::parallel_for(n_patches, [&](int64_t p) {
        const PatchPos loc{int(p / W), int(p % W)};
        float* dst = &out[size_t(row_offset + p) * E];
        for (int e = 0; e < E; e++) {
            const float acc = patch_dot(&w[size_t(e) * kernel_elems], img, plane, plan.px_w, P, loc);
            dst[e] = acc + (pos ? (*pos)[size_t(p) * E + e] : 0.0f);
        }
    });
}

}  // namespace

std::vector<float> position_rows_raster(const Mmproj& tower, const Plan& plan) {
    const TowerDims& d = tower.dims();
    const std::vector<float> table = tensor_f32(*tower.pos);
    const int side = d.pos_grid, E = d.n_embd, W = plan.grid_w, H = plan.grid_h;
    std::vector<float> out(size_t(W) * H * E);
    auto src = [&](int y, int x, int e) { return table[(size_t(y) * side + x) * E + e]; };
    const float sf_y = float(H) / float(side), sf_x = float(W) / float(side);
    for (int y = 0; y < H; y++) {
        // Bilinear interpolation with align_corners = false (matches PyTorch / ggml_interpolate)
        const float sy = std::clamp((float(y) + 0.5f) / sf_y - 0.5f, 0.0f, float(side - 1));
        const int y0 = int(std::floor(sy)), y1 = std::min(y0 + 1, side - 1);
        const float wy = sy - float(y0);
        for (int x = 0; x < W; x++) {
            const float sx = std::clamp((float(x) + 0.5f) / sf_x - 0.5f, 0.0f, float(side - 1));
            const int x0 = int(std::floor(sx)), x1 = std::min(x0 + 1, side - 1);
            const float wx = sx - float(x0);
            const size_t p = size_t(y) * W + x;
            for (int e = 0; e < E; e++)
                out[p * E + e] = (src(y0, x0, e) * (1.0f - wx) + src(y0, x1, e) * wx) * (1.0f - wy) +
                                 (src(y1, x0, e) * (1.0f - wx) + src(y1, x1, e) * wx) * wy;
        }
    }
    return out;
}

std::vector<float> embed_inkling2v(const Mmproj& tower, const Image& resized, const Plan& plan) {
    const TowerDims& d = tower.dims();
    if (resized.w != plan.eff_resize_w() || resized.h != plan.eff_resize_h() || resized.w > plan.px_w ||
        resized.h > plan.px_h)
        throw std::invalid_argument("image does not match its plan");
    const int E = d.n_embd, n_patches = plan.grid_w * plan.grid_h;
    const std::vector<float> img = normalize_planar(resized, d, plan);
    const std::vector<float> w = tensor_f32(*tower.patch0);
    const std::vector<float> pos = position_rows_raster(tower, plan);
    const std::vector<float> cls = tensor_f32(*tower.class_embd);
    const std::vector<float> cls_pos = tensor_f32(*tower.class_pos_embd);
    std::vector<float> out(size_t(1 + n_patches) * E);
    for (int e = 0; e < E; e++) out[size_t(e)] = cls[size_t(e)] + cls_pos[size_t(e)];
    conv_patches_raster(w, img, plan, d, &pos, out);
    return out;
}

std::vector<float> embed_pixtral(const Mmproj& tower, const Image& resized, const Plan& plan) {
    const TowerDims& d = tower.dims();
    if (resized.w != plan.px_w || resized.h != plan.px_h) throw std::invalid_argument("image does not match its plan");
    const int E = d.n_embd, n_patches = plan.grid_w * plan.grid_h;
    const std::vector<float> img = normalize_planar(resized, d, plan);
    const std::vector<float> w = tensor_f32(*tower.patch0);
    std::vector<float> out(size_t(n_patches) * E);
    conv_patches_raster(w, img, plan, d, nullptr, out);
    return out;
}

std::vector<float> embed_nemotron_omni(const Mmproj& tower, const Image& resized, const Plan& plan) {
    const TowerDims& d = tower.dims();
    if (resized.w != plan.px_w || resized.h != plan.px_h) throw std::invalid_argument("image does not match its plan");
    const int E = d.n_embd, n_reg = d.n_registers, n_patches = plan.grid_w * plan.grid_h;
    const std::vector<float> img = normalize_planar(resized, d, plan);
    const std::vector<float> w = tensor_f32(*tower.patch0);
    const std::vector<float> pos = position_rows_raster(tower, plan);
    const std::vector<float> reg = tensor_f32(*tower.class_embd);
    std::vector<float> out(size_t(n_reg + n_patches) * E);
    std::copy_n(reg.data(), size_t(n_reg) * E, out.data());
    conv_patches_raster(w, img, plan, d, &pos, out);
    return out;
}

std::vector<float> encode_inkling2v(const Mmproj& tower, const Image& resized, const Plan& plan) {
    const TowerDims& d = tower.dims();
    const int n_patches = plan.grid_w * plan.grid_h, n_seq = 1 + n_patches, E = d.n_embd;
    std::vector<float> x = embed_inkling2v(tower, resized, plan);
    layer_norm(x, n_seq, E, tensor_f32(*tower.pre_ln_w), tensor_f32(*tower.pre_ln_b), d.eps);
    std::vector<std::pair<int, int>> rope_pos(static_cast<size_t>(n_seq));
    rope_pos[0] = {0, 0};
    for (int y = 0; y < plan.grid_h; y++)
        for (int x_i = 0; x_i < plan.grid_w; x_i++)
            rope_pos[size_t{1} + size_t(y) * size_t(plan.grid_w) + size_t(x_i)] = {x_i + 1, y + 1};
    for (const TowerLayer& l : tower.layers()) block_ln_gelu(x, n_seq, d, l, &rope_pos);
    const std::vector<float> merged = merge_spatial(x, 1, plan.grid_w, plan.grid_h, E);
    const int n_tok = n_patches / 4;
    const auto w1 = tensor_f32(*tower.mm1_w), b1 = opt_f32(tower.mm1_b);
    const auto w2 = tensor_f32(*tower.mm2_w), b2 = opt_f32(tower.mm2_b);
    std::vector<float> h1, y;
    linear(merged, n_tok, {w1, opt_ptr(b1), 4 * E, 4 * E}, h1);
    for (float& v : h1) v = gelu_erf(v);
    linear(h1, n_tok, {w2, opt_ptr(b2), 4 * E, d.proj_dim}, y);
    return y;
}

std::vector<float> encode_pixtral(const Mmproj& tower, const Image& resized, const Plan& plan) {
    const TowerDims& d = tower.dims();
    const int n_seq = plan.grid_w * plan.grid_h, E = d.n_embd, D = d.proj_dim;
    std::vector<float> x = embed_pixtral(tower, resized, plan);
    rms_norm(x, n_seq, E, tensor_f32(*tower.pre_ln_w), d.eps);
    std::vector<std::pair<int, int>> rope_pos(static_cast<size_t>(n_seq));
    for (int y = 0; y < plan.grid_h; y++)
        for (int x_i = 0; x_i < plan.grid_w; x_i++) rope_pos[size_t(y) * size_t(plan.grid_w) + size_t(x_i)] = {y, x_i};
    for (const TowerLayer& l : tower.layers()) block_pixtral(x, n_seq, d, l, rope_pos);
    rms_norm(x, n_seq, E, tensor_f32(*tower.mm_input_norm), d.eps);
    const std::vector<float> merged = merge_unfold(x, plan.grid_w, plan.grid_h, E);
    const int px = plan.grid_w / 2, py = plan.grid_h / 2, n_merged = px * py;
    std::vector<float> pm, h1, rows;
    linear(merged, n_merged, {tensor_f32(*tower.mm_patch_merger), nullptr, 4 * E, E}, pm);
    const auto w1 = tensor_f32(*tower.mm1_w), b1 = opt_f32(tower.mm1_b);
    const auto w2 = tensor_f32(*tower.mm2_w), b2 = opt_f32(tower.mm2_b);
    linear(pm, n_merged, {w1, opt_ptr(b1), E, D}, h1);
    for (float& v : h1) v = gelu_tanh(v);
    linear(h1, n_merged, {w2, opt_ptr(b2), D, D}, rows);
    const std::vector<float> brk = tensor_f32(*tower.img_break);
    std::vector<float> out;
    out.reserve(size_t(plan.tokens()) * D);
    for (int ty = 0; ty < py; ty++) {
        const float* row_src = &rows[size_t(ty) * px * D];
        out.insert(out.end(), row_src, row_src + size_t(px) * D);
        if (ty + 1 < py) out.insert(out.end(), brk.begin(), brk.end());
    }
    return out;
}

std::vector<float> encode_nemotron_omni(const Mmproj& tower, const Image& resized, const Plan& plan) {
    const TowerDims& d = tower.dims();
    const int n_patches = plan.grid_w * plan.grid_h, n_reg = d.n_registers, n_seq = n_reg + n_patches, E = d.n_embd;
    std::vector<float> x = embed_nemotron_omni(tower, resized, plan);
    for (const TowerLayer& l : tower.layers()) block_ln_gelu(x, n_seq, d, l, nullptr);
    std::vector<float> merged = merge_spatial(x, n_reg, plan.grid_w, plan.grid_h, E);
    const int n_tok = n_patches / 4;
    // Nemotron Omni projector RMSNorm uses hardcoded eps = 1e-5f (independent of vision attention eps = 1e-6f).
    rms_norm(merged, n_tok, 4 * E, tensor_f32(*tower.mm_mlp0_w), 1e-5f);
    const int inter = int(tower.mm_mlp1_w->dims[1]);
    std::vector<float> h1, y;
    linear(merged, n_tok, {tensor_f32(*tower.mm_mlp1_w), nullptr, 4 * E, inter}, h1);
    for (float& v : h1) v = relu_sqr(v);
    linear(h1, n_tok, {tensor_f32(*tower.mm_mlp3_w), nullptr, inter, d.proj_dim}, y);
    return y;
}

}  // namespace tona::vision::ref_detail
