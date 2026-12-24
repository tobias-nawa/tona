// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/metal/models/granite_docling/vision_metal.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include "backends/metal/kernels/params.h"
#include "backends/metal/models/granite_docling/shape_check.h"
#include "gguf/gguf.h"
#include "gguf/quant.h"

namespace tona::metal::gd {

namespace {

constexpr uint32_t kGgmlTypeF32 = 0;  // ggml_type::GGML_TYPE_F32 (engine/gguf/gguf.cpp)
constexpr uint32_t kGgmlTypeF16 = 1;  // ggml_type::GGML_TYPE_F16 (engine/gguf/gguf.cpp)

MTLSize n1(uint64_t n) { return MTLSizeMake(n, 1, 1); }
uint64_t ceil_div(uint64_t a, uint64_t b) { return (a + b - 1) / b; }

std::vector<float> tensor_to_f32(const TensorInfo& t) {
    const uint64_t total = t.elements();
    const int64_t k = static_cast<int64_t>(t.dims[0]);
    const int64_t rows = static_cast<int64_t>(total) / k;
    std::vector<float> out(static_cast<size_t>(total), 0.0f);
    dequantize_rows(t.type, t.data, 0, rows, k, out.data());
    return out;
}

float cubic_weight(float t) {
    constexpr float kA = -0.75f;  // PyTorch bicubic kernel (Keys a = -0.75)
    const float x = std::fabs(t);
    if (x <= 1.0f) return ((kA + 2.0f) * x - (kA + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f) return ((kA * x - 5.0f * kA) * x + 8.0f * kA) * x - 4.0f * kA;
    return 0.0f;
}

void sample_bicubic(const std::vector<float>& table, uint32_t src_side, uint32_t d, float fy, float fx, float* dst) {
    const int iy = static_cast<int>(std::floor(fy));
    const int ix = static_cast<int>(std::floor(fx));
    float wy[4], wx[4];
    for (int k = 0; k < 4; ++k) {
        wy[k] = cubic_weight(fy - static_cast<float>(iy - 1 + k));
        wx[k] = cubic_weight(fx - static_cast<float>(ix - 1 + k));
    }
    float wsum = 0.0f;
    for (int ky = 0; ky < 4; ++ky)
        for (int kx = 0; kx < 4; ++kx) wsum += wy[ky] * wx[kx];
    std::fill_n(dst, d, 0.0f);
    for (int ky = 0; ky < 4; ++ky) {
        const int cy = std::clamp(iy - 1 + ky, 0, static_cast<int>(src_side) - 1);
        for (int kx = 0; kx < 4; ++kx) {
            const int cx = std::clamp(ix - 1 + kx, 0, static_cast<int>(src_side) - 1);
            const float wt = wsum != 0.0f ? (wy[ky] * wx[kx]) / wsum : 0.0f;
            const float* src = &table[(static_cast<size_t>(cy) * src_side + static_cast<size_t>(cx)) * d];
            for (uint32_t c = 0; c < d; ++c) dst[c] += wt * src[c];
        }
    }
}

void write_pos_embed(const std::vector<float>& table, uint32_t src_side, uint32_t gh, uint32_t gw, uint32_t d,
                     float* dst) {
    const float sy = static_cast<float>(src_side) / static_cast<float>(gh);
    const float sx = static_cast<float>(src_side) / static_cast<float>(gw);
    for (uint32_t dy = 0; dy < gh; ++dy) {
        const float fy = (static_cast<float>(dy) + 0.5f) * sy - 0.5f;
        for (uint32_t dx = 0; dx < gw; ++dx) {
            const float fx = (static_cast<float>(dx) + 0.5f) * sx - 0.5f;
            sample_bicubic(table, src_side, d, fy, fx, dst + (static_cast<size_t>(dy) * gw + dx) * d);
        }
    }
}

void pack_patches(const VisionTileInput& in, const GraniteDoclingVisionHparams& v, uint32_t gh, uint32_t gw,
                  float* dst) {
    const uint32_t p = v.patch_size;
    const uint32_t k_dim = v.num_channels * p * p;
    const size_t plane = static_cast<size_t>(in.height) * in.width;
    for (uint32_t py = 0; py < gh; ++py) {
        for (uint32_t px = 0; px < gw; ++px) {
            float* out = dst + (static_cast<size_t>(py) * gw + px) * k_dim;
            for (uint32_t c = 0; c < v.num_channels; ++c) {
                const size_t pbase = c * plane;
                for (uint32_t ky = 0; ky < p; ++ky) {
                    const size_t src_off =
                        pbase + (static_cast<size_t>(py) * p + ky) * in.width + static_cast<size_t>(px) * p;
                    std::memcpy(out + (static_cast<size_t>(c) * p + ky) * p, in.pixels + src_off, p * sizeof(float));
                }
            }
        }
    }
}

TileGrid validate_tile(const VisionTileInput& in, const GraniteDoclingVisionHparams& v, bool has_fine) {
    if (!in.pixels || in.height == 0 || in.width == 0)
        throw std::invalid_argument("Metal (granite_docling): empty tile input");
    if (in.height % v.patch_size != 0 || in.width % v.patch_size != 0)
        throw std::invalid_argument("Metal (granite_docling): tile dimensions must be multiples of patch_size");
    if (in.fine && !has_fine) throw std::invalid_argument("Metal (granite_docling): fine connector route unavailable");
    const uint32_t gh = in.height / v.patch_size;
    const uint32_t gw = in.width / v.patch_size;
    const uint32_t scale = v.route_scale(in.fine);
    if (scale == 0 || gh % scale != 0 || gw % scale != 0)
        throw std::invalid_argument("Metal (granite_docling): patch grid not divisible by connector scale_factor");
    return {gh, gw, scale, in.fine};
}

}  // namespace

VisionForward::VisionForward(Device& dev, const GraniteDoclingVisionWeights& w, GraniteDoclingVisionHparams v)
    : dev_(dev), v_(std::move(v)), has_fine_(w.has_fine), has_router_(w.has_router) {
    check_vision_shapes(v_, has_fine_);
    dummy_bias_ = dev_.floats(1);
    const uint32_t patch_k = v_.num_channels * v_.patch_size * v_.patch_size;
    patch_w_ = upload_mat(w.patch_embd_w, v_.d, patch_k);
    patch_b_ = upload_vec(w.patch_embd_b);
    pos_embd_host_ = tensor_to_f32(*w.pos_embd_w);
    pos_embd_dev_ = dev_.floats(pos_embd_host_.size());
    std::memcpy(pos_embd_dev_.f32(), pos_embd_host_.data(), pos_embd_host_.size() * sizeof(float));
    weight_bytes_ += static_cast<uint64_t>(pos_embd_host_.size()) * sizeof(float);

    layers_.resize(v_.n_layer);
    for (uint32_t l = 0; l < v_.n_layer; ++l) {
        const auto& src = w.layers[l];
        auto& dst = layers_[l];
        dst.ln1_w = upload_vec(src.ln1_w);
        dst.ln1_b = upload_vec(src.ln1_b);
        dst.q_w = upload_mat(src.attn_q_w, v_.d, v_.d);
        dst.q_b = upload_vec(src.attn_q_b);
        dst.k_w = upload_mat(src.attn_k_w, v_.d, v_.d);
        dst.k_b = upload_vec(src.attn_k_b);
        dst.v_w = upload_mat(src.attn_v_w, v_.d, v_.d);
        dst.v_b = upload_vec(src.attn_v_b);
        dst.o_w = upload_mat(src.attn_out_w, v_.d, v_.d);
        dst.o_b = upload_vec(src.attn_out_b);
        dst.ln2_w = upload_vec(src.ln2_w);
        dst.ln2_b = upload_vec(src.ln2_b);
        dst.up_w = upload_mat(src.ffn_up_w, v_.d_ff, v_.d);
        dst.up_b = upload_vec(src.ffn_up_b);
        dst.down_w = upload_mat(src.ffn_down_w, v_.d, v_.d_ff);
        dst.down_b = upload_vec(src.ffn_down_b);
    }
    post_ln_w_ = upload_vec(w.post_ln_w);
    post_ln_b_ = upload_vec(w.post_ln_b);
    conn_ln_in_w_ = upload_vec(w.conn_ln_in_w);
    conn_ln_in_b_ = upload_vec(w.conn_ln_in_b);
    conn_ln_mid_w_ = upload_vec(w.conn_ln_mid_w);
    conn_ln_mid_b_ = upload_vec(w.conn_ln_mid_b);
    conn_mlp_fc2_w_ = upload_mat(w.conn_mlp_fc2_w, v_.out_d, v_.out_d);
    conn_ln_out_w_ = upload_vec(w.conn_ln_out_w);
    conn_ln_out_b_ = upload_vec(w.conn_ln_out_b);
    coarse_ = upload_path(w.coarse, v_.scale_factor);
    if (has_fine_) fine_ = upload_path(w.fine, v_.scale_factor / 2);
    if (has_router_) {
        router_.att_w = upload_mat(w.router.att_w, 1, v_.d);
        router_.att_b = upload_vec(w.router.att_b);
        router_.norm_w = upload_vec(w.router.norm_w);
        router_.norm_b = upload_vec(w.router.norm_b);
        router_.fc1_w = upload_mat(w.router.fc1_w, v_.density_router_d, v_.d);
        router_.fc1_b = upload_vec(w.router.fc1_b);
        router_.fc2_w = upload_mat(w.router.fc2_w, 1, v_.density_router_d);
        router_.fc2_b = upload_vec(w.router.fc2_b);
    }
}

VitWeight VisionForward::upload_mat(T t, uint32_t out_d, uint32_t in_d) {
    const uint64_t elems = static_cast<uint64_t>(out_d) * in_d;
    VitWeight w{};
    w.out_d = out_d;
    w.in_d = in_d;
    if (t->type == kGgmlTypeF32) {
        w.is_f32 = true;
        w.buf = dev_.floats(elems);
        std::memcpy(w.buf.f32(), t->data, static_cast<size_t>(elems) * sizeof(float));
        weight_bytes_ += elems * sizeof(float);
        return w;
    }
    w.is_f32 = false;
    w.buf = dev_.floats(ceil_div(elems, 2));
    if (t->type == kGgmlTypeF16) {
        std::memcpy(w.buf.b.contents, t->data, static_cast<size_t>(elems) * sizeof(uint16_t));
    } else {
        const std::vector<float> f = tensor_to_f32(*t);
        auto* dst = reinterpret_cast<uint16_t*>(w.buf.b.contents);
        for (uint64_t i = 0; i < elems; ++i) dst[i] = fp32_to_fp16(f[static_cast<size_t>(i)]);
    }
    weight_bytes_ += elems * sizeof(uint16_t);
    return w;
}

Buf VisionForward::upload_vec(T t) {
    const std::vector<float> f = tensor_to_f32(*t);
    Buf b = dev_.floats(f.size());
    std::memcpy(b.f32(), f.data(), f.size() * sizeof(float));
    weight_bytes_ += static_cast<uint64_t>(f.size()) * sizeof(float);
    return b;
}

VitConnPathBufs VisionForward::upload_path(const GraniteDoclingConnectorPathWeights& p, uint32_t scale) {
    VitConnPathBufs out{};
    const uint32_t merged_d = v_.d * scale * scale;
    out.proj_w = upload_mat(p.proj_w, v_.out_d, merged_d);
    out.deepstack_mergers.resize(p.deepstack_mergers.size());
    for (size_t k = 0; k < p.deepstack_mergers.size(); ++k) {
        const auto& src = p.deepstack_mergers[k];
        auto& dst = out.deepstack_mergers[k];
        dst.ln_w = upload_vec(src.ln_w);
        dst.ln_b = upload_vec(src.ln_b);
        dst.fc1_w = upload_mat(src.fc1_w, v_.out_d, merged_d);
        dst.fc1_b = upload_vec(src.fc1_b);
        dst.fc2_w = upload_mat(src.fc2_w, v_.out_d, v_.out_d);
        dst.fc2_b = upload_vec(src.fc2_b);
    }
    return out;
}

void VisionForward::ensure_scratch(uint32_t n_patches, uint32_t n_tokens, uint32_t merged_d) {
    const uint32_t new_patches = std::max(scratch_.n_patches, n_patches);
    const uint32_t new_tokens = std::max(scratch_.n_tokens, n_tokens);
    const uint32_t new_merged = std::max(scratch_.merged_d, merged_d);
    const uint64_t patch_elems = static_cast<uint64_t>(new_patches) * v_.d;
    const uint64_t out_elems = static_cast<uint64_t>(new_tokens) * v_.out_d;
    const uint64_t shuf_elems = static_cast<uint64_t>(new_tokens) * new_merged;
    auto realloc_buf = [&](Buf& b, uint64_t n) {
        if (b.b) dev_.release(b);
        b = dev_.floats(n);
    };
    const bool grow_patches = new_patches > scratch_.n_patches;
    const bool grow_tokens = new_tokens > scratch_.n_tokens || new_merged > scratch_.merged_d;
    if (grow_patches) {
        const uint64_t patch_k = static_cast<uint64_t>(v_.num_channels) * v_.patch_size * v_.patch_size;
        realloc_buf(patch_in_, static_cast<uint64_t>(new_patches) * patch_k);
        realloc_buf(pos_tmp_, patch_elems);
        realloc_buf(hidden_, patch_elems);
        realloc_buf(norm_buf_, patch_elems);
        realloc_buf(q_buf_, patch_elems);
        realloc_buf(k_buf_, patch_elems);
        realloc_buf(v_buf_, patch_elems);
        realloc_buf(att_buf_, patch_elems);
        realloc_buf(ffn_buf_, static_cast<uint64_t>(new_patches) * v_.d_ff);
        if (has_router_) {
            realloc_buf(router_att_, new_patches);
            realloc_buf(router_pool_, v_.d);
            realloc_buf(router_hid_, v_.density_router_d);
            realloc_buf(router_out_, 1);
        }
        scratch_.n_patches = new_patches;
    }
    if (grow_tokens || grow_patches) {
        const uint64_t need_shuf = std::max(shuf_elems, patch_elems);
        realloc_buf(shuf_buf_, need_shuf);
        realloc_buf(proj_buf_, out_elems);
        realloc_buf(pos2d_buf_, out_elems);
        realloc_buf(out_buf_, out_elems);
        realloc_buf(ds_h1_, out_elems);
        const size_t n_ds = v_.deepstack_indexes.size();
        for (Buf& b : ds_shuf_) dev_.release(b);
        for (Buf& b : ds_out_) dev_.release(b);
        ds_shuf_.assign(n_ds, Buf{});
        ds_out_.assign(n_ds, Buf{});
        for (size_t k = 0; k < n_ds; ++k) {
            ds_shuf_[k] = dev_.floats(need_shuf);
            ds_out_[k] = dev_.floats(out_elems);
        }
        scratch_.n_tokens = new_tokens;
        scratch_.merged_d = new_merged;
    }
}

void VisionForward::gemm(Dispatch& d, const VitGemmOp& op) {
    const bool has_bias = op.bias.b != nil;
    const Buf& b = has_bias ? op.bias : dummy_bias_;
    const GdVitGemmParams p{op.m, op.w.out_d, op.w.in_d, has_bias ? 1u : 0u, op.ep};
    const std::string kn = op.w.is_f32 ? "gd_vit_gemm_f32" : "gd_vit_gemm_f16";
    d.run(kn, {op.x, op.w.buf, b, op.y}, p, MTLSizeMake(ceil_div(op.w.out_d, 32), ceil_div(op.m, 32), 1),
          MTLSizeMake(16, 16, 1));
}

void VisionForward::layer_norm(Dispatch& d, const VitLnOp& op) {
    d.run("gd_vit_layernorm", {op.x, op.w, op.b, op.y}, GdVitLnParams{op.dim, op.eps}, n1(op.rows), n1(256));
}

void VisionForward::encode_vit_layer(Dispatch& d, uint32_t l, uint32_t n_patches) {
    const auto& L = layers_[l];
    layer_norm(d, {hidden_, L.ln1_w, L.ln1_b, norm_buf_, n_patches, v_.d, v_.layer_norm_eps});
    gemm(d, {norm_buf_, L.q_w, L.q_b, q_buf_, n_patches, 0});
    gemm(d, {norm_buf_, L.k_w, L.k_b, k_buf_, n_patches, 0});
    gemm(d, {norm_buf_, L.v_w, L.v_b, v_buf_, n_patches, 0});
    const uint32_t hd = v_.head_dim();
    const GdVitMhaParams mp{n_patches, v_.n_head, hd, 1.0f / std::sqrt(static_cast<float>(hd))};
    d.run("gd_vit_mha", {q_buf_, k_buf_, v_buf_, att_buf_}, mp, MTLSizeMake(n_patches, v_.n_head, 1), n1(128));
    gemm(d, {att_buf_, L.o_w, L.o_b, hidden_, n_patches, 1});
    layer_norm(d, {hidden_, L.ln2_w, L.ln2_b, norm_buf_, n_patches, v_.d, v_.layer_norm_eps});
    gemm(d, {norm_buf_, L.up_w, L.up_b, ffn_buf_, n_patches, 2});
    gemm(d, {ffn_buf_, L.down_w, L.down_b, hidden_, n_patches, 1});
}

void VisionForward::encode_router(Dispatch& d, uint32_t n_patches) {
    gemm(d, {hidden_, router_.att_w, router_.att_b, router_att_, n_patches, 0});
    d.run("gd_router_pool", {hidden_, router_att_, router_pool_}, GdRouterPoolParams{n_patches, v_.d}, n1(1), n1(256));
    layer_norm(d, {router_pool_, router_.norm_w, router_.norm_b, router_pool_, 1, v_.d, 1e-5f});
    gemm(d, {router_pool_, router_.fc1_w, router_.fc1_b, router_hid_, 1, 3});
    gemm(d, {router_hid_, router_.fc2_w, router_.fc2_b, router_out_, 1, 0});
}

void VisionForward::encode_connector(Dispatch& d, const TileGrid& g) {
    const uint32_t n_patches = g.gh * g.gw;
    const uint32_t out_h = g.gh / g.scale;
    const uint32_t out_w = g.gw / g.scale;
    const uint32_t n_tokens = out_h * out_w;
    const uint32_t merged_d = v_.d * g.scale * g.scale;
    const uint32_t out_elems = n_tokens * v_.out_d;
    const auto& path = g.fine ? fine_ : coarse_;

    layer_norm(d, {hidden_, conn_ln_in_w_, conn_ln_in_b_, norm_buf_, n_patches, v_.d, 1e-5f});
    d.run("gd_vit_pixel_shuffle", {norm_buf_, shuf_buf_}, GdVitShuffleParams{g.gh, g.gw, v_.d, g.scale},
          n1(ceil_div(static_cast<uint64_t>(n_tokens) * merged_d, 256)), n1(256));
    gemm(d, {shuf_buf_, path.proj_w, Buf{}, proj_buf_, n_tokens, 0});
    d.run("gd_vit_add_inplace", {proj_buf_, pos2d_buf_}, u32(out_elems), n1(ceil_div(out_elems, 256)), n1(256));
    layer_norm(d, {proj_buf_, conn_ln_mid_w_, conn_ln_mid_b_, proj_buf_, n_tokens, v_.out_d, 1e-5f});
    d.run("gd_vit_gelu_exact_inplace", {proj_buf_}, u32(out_elems), n1(ceil_div(out_elems, 256)), n1(256));
    gemm(d, {proj_buf_, conn_mlp_fc2_w_, Buf{}, out_buf_, n_tokens, 0});
    layer_norm(d, {out_buf_, conn_ln_out_w_, conn_ln_out_b_, out_buf_, n_tokens, v_.out_d, 1e-5f});

    for (size_t k = 0; k < path.deepstack_mergers.size(); ++k) {
        const auto& m = path.deepstack_mergers[k];
        layer_norm(d, {ds_shuf_[k], m.ln_w, m.ln_b, ds_shuf_[k], n_tokens, merged_d, 1e-5f});
        gemm(d, {ds_shuf_[k], m.fc1_w, m.fc1_b, ds_h1_, n_tokens, 3});
        gemm(d, {ds_h1_, m.fc2_w, m.fc2_b, ds_out_[k], n_tokens, 0});
    }
}

GraniteDoclingVisionOutput VisionForward::encode(const VisionTileInput& in) {
    const TileGrid g = validate_tile(in, v_, has_fine_);
    const uint32_t n_patches = g.gh * g.gw;
    const uint32_t out_h = g.gh / g.scale;
    const uint32_t out_w = g.gw / g.scale;
    const uint32_t n_tokens = out_h * out_w;
    const uint32_t merged_d = v_.d * g.scale * g.scale;
    ensure_scratch(n_patches, n_tokens, merged_d);

    pack_patches(in, v_, g.gh, g.gw, patch_in_.f32());
    const bool native_pos = (g.gh == v_.grid_side() && g.gw == v_.grid_side());
    if (!native_pos) write_pos_embed(pos_embd_host_, v_.grid_side(), g.gh, g.gw, v_.d, pos_tmp_.f32());
    const std::vector<float> pos2d = build_2d_sinusoidal_pos_embed(out_h, out_w, v_.out_d);
    std::memcpy(pos2d_buf_.f32(), pos2d.data(), pos2d.size() * sizeof(float));

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        ComputeEncoderGuard enc_guard{enc};
        Dispatch d{enc, dev_};
        gemm(d, {patch_in_, patch_w_, patch_b_, hidden_, n_patches, 0});
        const uint32_t patch_elems = n_patches * v_.d;
        d.run("gd_vit_add_inplace", {hidden_, native_pos ? pos_embd_dev_ : pos_tmp_}, u32(patch_elems),
              n1(ceil_div(patch_elems, 256)), n1(256));
        for (uint32_t l = 0; l < v_.n_layer; ++l) {
            encode_vit_layer(d, l, n_patches);
            const auto it = std::find(v_.deepstack_indexes.begin(), v_.deepstack_indexes.end(), l);
            if (it != v_.deepstack_indexes.end()) {
                const size_t tap = static_cast<size_t>(it - v_.deepstack_indexes.begin());
                d.run("gd_vit_pixel_shuffle", {hidden_, ds_shuf_[tap]}, GdVitShuffleParams{g.gh, g.gw, v_.d, g.scale},
                      n1(ceil_div(static_cast<uint64_t>(n_tokens) * merged_d, 256)), n1(256));
            }
        }
        layer_norm(d, {hidden_, post_ln_w_, post_ln_b_, hidden_, n_patches, v_.d, v_.layer_norm_eps});
        if (has_router_) encode_router(d, n_patches);
        encode_connector(d, g);
        enc_guard.end();
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error)
            throw std::runtime_error(std::string("Metal (granite_docling): vision pass failed: ") +
                                     cb.error.description.UTF8String);
    }

    GraniteDoclingVisionOutput out{};
    out.n_tokens = n_tokens;
    const size_t out_elems = static_cast<size_t>(n_tokens) * v_.out_d;
    out.image_features.assign(out_buf_.f32(), out_buf_.f32() + out_elems);
    out.deepstack.resize(v_.deepstack_indexes.size());
    for (size_t k = 0; k < out.deepstack.size(); ++k)
        out.deepstack[k].assign(ds_out_[k].f32(), ds_out_[k].f32() + out_elems);
    if (has_router_) {
        out.has_router_logit = true;
        out.router_logit = router_out_.f32()[0];
        out.prefer_fine = (1.0f / (1.0f + std::exp(-out.router_logit))) >= v_.density_router_thr;
    }
    return out;
}

}  // namespace tona::metal::gd
