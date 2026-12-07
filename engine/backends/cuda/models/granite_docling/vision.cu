// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include "backends/cuda/models/granite_docling/plan.h"
#include "backends/cuda/models/granite_docling/vision_cuda.h"
#include "backends/cuda/models/granite_docling/vision_kernels.h"
#include "gguf/quant.h"

namespace tona::cuda::granite_docling {

namespace {

std::vector<float> tensor_to_f32(const TensorInfo& t) {
    const uint64_t total = t.elements();
    const int64_t k = static_cast<int64_t>(t.dims[0]);
    const int64_t rows = static_cast<int64_t>(total) / k;
    std::vector<float> out(static_cast<size_t>(total), 0.0f);
    dequantize_rows(t.type, t.data, 0, rows, k, out.data());
    return out;
}

size_t matrix_dev_bytes(const TensorInfo& t) {
    return gd_align_up(static_cast<size_t>(t.elements()) * (t.type == 0 ? sizeof(float) : sizeof(__half)));
}

size_t vec_dev_bytes(const TensorInfo& t) { return gd_align_up(static_cast<size_t>(t.elements()) * sizeof(float)); }

struct ArenaCursor {
    uint8_t* arena = nullptr;
    size_t off = 0;
    cudaStream_t st = nullptr;
};

const float* upload_vec(const TensorInfo& t, ArenaCursor& cur) {
    float* dst = reinterpret_cast<float*>(cur.arena + cur.off);
    const size_t n = static_cast<size_t>(t.elements());
    if (t.type == 0) {
        cuda_check(cudaMemcpyAsync(dst, t.data, n * sizeof(float), cudaMemcpyHostToDevice, cur.st), "vit upload vec");
    } else {
        const std::vector<float> tmp = tensor_to_f32(t);
        cuda_check(cudaMemcpyAsync(dst, tmp.data(), n * sizeof(float), cudaMemcpyHostToDevice, cur.st),
                   "vit upload vec deq");
        cuda_check(cudaStreamSynchronize(cur.st), "vit upload vec sync");
    }
    cur.off += vec_dev_bytes(t);
    return dst;
}

VitWeight upload_mat(const TensorInfo& t, int in, int out, ArenaCursor& cur) {
    void* dst = cur.arena + cur.off;
    const size_t n = static_cast<size_t>(t.elements());
    const bool is_f32 = (t.type == 0);
    if (is_f32 || t.type == 1) {
        cuda_check(
            cudaMemcpyAsync(dst, t.data, n * (is_f32 ? sizeof(float) : sizeof(__half)), cudaMemcpyHostToDevice, cur.st),
            "vit upload mat");
    } else {
        const std::vector<float> f32 = tensor_to_f32(t);
        std::vector<uint16_t> f16(n);
        for (size_t i = 0; i < n; ++i) f16[i] = tona::fp32_to_fp16(f32[i]);
        cuda_check(cudaMemcpyAsync(dst, f16.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice, cur.st),
                   "vit upload mat f16");
        cuda_check(cudaStreamSynchronize(cur.st), "vit upload mat sync");
    }
    cur.off += matrix_dev_bytes(t);
    return {dst, is_f32, in, out};
}

size_t path_arena_bytes(const GraniteDoclingConnectorPathWeights& p) {
    size_t b = matrix_dev_bytes(*p.proj_w);
    for (const auto& m : p.deepstack_mergers) {
        b += vec_dev_bytes(*m.ln_w) + vec_dev_bytes(*m.ln_b) + matrix_dev_bytes(*m.fc1_w) + vec_dev_bytes(*m.fc1_b) +
             matrix_dev_bytes(*m.fc2_w) + vec_dev_bytes(*m.fc2_b);
    }
    return b;
}

size_t vision_arena_bytes(const GraniteDoclingVisionWeights& w) {
    size_t b = matrix_dev_bytes(*w.patch_embd_w) + vec_dev_bytes(*w.patch_embd_b) + vec_dev_bytes(*w.pos_embd_w) +
               vec_dev_bytes(*w.post_ln_w) + vec_dev_bytes(*w.post_ln_b) + vec_dev_bytes(*w.conn_ln_in_w) +
               vec_dev_bytes(*w.conn_ln_in_b) + vec_dev_bytes(*w.conn_ln_mid_w) + vec_dev_bytes(*w.conn_ln_mid_b) +
               matrix_dev_bytes(*w.conn_mlp_fc2_w) + vec_dev_bytes(*w.conn_ln_out_w) + vec_dev_bytes(*w.conn_ln_out_b);
    for (const auto& L : w.layers) {
        b += vec_dev_bytes(*L.ln1_w) + vec_dev_bytes(*L.ln1_b) + matrix_dev_bytes(*L.attn_q_w) +
             vec_dev_bytes(*L.attn_q_b) + matrix_dev_bytes(*L.attn_k_w) + vec_dev_bytes(*L.attn_k_b) +
             matrix_dev_bytes(*L.attn_v_w) + vec_dev_bytes(*L.attn_v_b) + matrix_dev_bytes(*L.attn_out_w) +
             vec_dev_bytes(*L.attn_out_b) + vec_dev_bytes(*L.ln2_w) + vec_dev_bytes(*L.ln2_b) +
             matrix_dev_bytes(*L.ffn_up_w) + vec_dev_bytes(*L.ffn_up_b) + matrix_dev_bytes(*L.ffn_down_w) +
             vec_dev_bytes(*L.ffn_down_b);
    }
    b += path_arena_bytes(w.coarse);
    if (w.has_fine) b += path_arena_bytes(w.fine);
    if (w.has_router) {
        b += matrix_dev_bytes(*w.router.att_w) + vec_dev_bytes(*w.router.att_b) + vec_dev_bytes(*w.router.norm_w) +
             vec_dev_bytes(*w.router.norm_b) + matrix_dev_bytes(*w.router.fc1_w) + vec_dev_bytes(*w.router.fc1_b) +
             matrix_dev_bytes(*w.router.fc2_w) + vec_dev_bytes(*w.router.fc2_b);
    }
    return b;
}

VitConnectorPathWeights upload_path(const GraniteDoclingConnectorPathWeights& src, ArenaCursor& cur) {
    VitConnectorPathWeights dst{};
    dst.proj_w =
        upload_mat(*src.proj_w, static_cast<int>(src.proj_w->dims[0]), static_cast<int>(src.proj_w->dims[1]), cur);
    dst.deepstack.resize(src.deepstack_mergers.size());
    for (size_t k = 0; k < src.deepstack_mergers.size(); ++k) {
        const auto& S = src.deepstack_mergers[k];
        auto& D = dst.deepstack[k];
        D.ln_w = upload_vec(*S.ln_w, cur);
        D.ln_b = upload_vec(*S.ln_b, cur);
        D.fc1_w = upload_mat(*S.fc1_w, static_cast<int>(S.fc1_w->dims[0]), static_cast<int>(S.fc1_w->dims[1]), cur);
        D.fc1_b = upload_vec(*S.fc1_b, cur);
        D.fc2_w = upload_mat(*S.fc2_w, static_cast<int>(S.fc2_w->dims[0]), static_cast<int>(S.fc2_w->dims[1]), cur);
        D.fc2_b = upload_vec(*S.fc2_b, cur);
    }
    return dst;
}

float cubic_weight(float t) {
    const float a = -0.75f;  // Keys bicubic interpolation kernel (matches PyTorch)
    const float x = std::fabs(t);
    if (x <= 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f) return ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a;
    return 0.0f;
}

void sample_bicubic_pixel(const std::vector<float>& table, uint32_t src_side, uint32_t d, float fy, float fx,
                          float* dst) {
    const int iy = static_cast<int>(std::floor(fy)), ix = static_cast<int>(std::floor(fx));
    float wy[4], wx[4], wsum = 0.0f;
    for (int k = 0; k < 4; ++k) {
        wy[k] = cubic_weight(fy - static_cast<float>(iy - 1 + k));
        wx[k] = cubic_weight(fx - static_cast<float>(ix - 1 + k));
    }
    for (int ky = 0; ky < 4; ++ky)
        for (int kx = 0; kx < 4; ++kx) wsum += wy[ky] * wx[kx];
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

std::vector<float> interpolate_pos_2d(const std::vector<float>& table, uint32_t src_side, uint32_t dst_h,
                                      uint32_t dst_w, uint32_t d) {
    std::vector<float> out(static_cast<size_t>(dst_h) * dst_w * d, 0.0f);
    const float sy = static_cast<float>(src_side) / static_cast<float>(dst_h);
    const float sx = static_cast<float>(src_side) / static_cast<float>(dst_w);
    for (uint32_t dy = 0; dy < dst_h; ++dy) {
        const float fy = (static_cast<float>(dy) + 0.5f) * sy - 0.5f;
        for (uint32_t dx = 0; dx < dst_w; ++dx) {
            const float fx = (static_cast<float>(dx) + 0.5f) * sx - 0.5f;
            sample_bicubic_pixel(table, src_side, d, fy, fx, &out[(static_cast<size_t>(dy) * dst_w + dx) * d]);
        }
    }
    return out;
}

}  // namespace

VisionForward::VisionForward(const GraniteDoclingVisionWeights& w, GraniteDoclingVisionHparams v, cudaStream_t st)
    : v_(std::move(v)), st_(st) {
    if (v_.head_dim() > 256) throw std::runtime_error("CUDA granite_docling: vision head_dim > 256 unsupported");
    pos_embd_host_ = tensor_to_f32(*w.pos_embd_w);
    upload_weights(w);
    cuda_check(cudaStreamSynchronize(st_), "vit init sync");
}

void VisionForward::upload_weights(const GraniteDoclingVisionWeights& w) {
    const size_t arena_b = vision_arena_bytes(w);
    w_arena_.alloc(std::max<size_t>(arena_b, 16));
    vram_bytes_ += w_arena_.bytes();
    ArenaCursor cur{w_arena_.as<uint8_t>(), 0, st_};
    const int patch_k = static_cast<int>(v_.num_channels * v_.patch_size * v_.patch_size);
    const int d = static_cast<int>(v_.d), dff = static_cast<int>(v_.d_ff), od = static_cast<int>(v_.out_d);
    patch_w_ = upload_mat(*w.patch_embd_w, patch_k, d, cur);
    patch_b_ = upload_vec(*w.patch_embd_b, cur);
    pos_embd_ = upload_vec(*w.pos_embd_w, cur);
    layers_.resize(v_.n_layer);
    for (uint32_t l = 0; l < v_.n_layer; ++l) {
        const auto& S = w.layers[l];
        auto& D = layers_[l];
        D.ln1_w = upload_vec(*S.ln1_w, cur);
        D.ln1_b = upload_vec(*S.ln1_b, cur);
        D.q_w = upload_mat(*S.attn_q_w, d, d, cur);
        D.q_b = upload_vec(*S.attn_q_b, cur);
        D.k_w = upload_mat(*S.attn_k_w, d, d, cur);
        D.k_b = upload_vec(*S.attn_k_b, cur);
        D.v_w = upload_mat(*S.attn_v_w, d, d, cur);
        D.v_b = upload_vec(*S.attn_v_b, cur);
        D.o_w = upload_mat(*S.attn_out_w, d, d, cur);
        D.o_b = upload_vec(*S.attn_out_b, cur);
        D.ln2_w = upload_vec(*S.ln2_w, cur);
        D.ln2_b = upload_vec(*S.ln2_b, cur);
        D.up_w = upload_mat(*S.ffn_up_w, d, dff, cur);
        D.up_b = upload_vec(*S.ffn_up_b, cur);
        D.down_w = upload_mat(*S.ffn_down_w, dff, d, cur);
        D.down_b = upload_vec(*S.ffn_down_b, cur);
    }
    post_ln_w_ = upload_vec(*w.post_ln_w, cur);
    post_ln_b_ = upload_vec(*w.post_ln_b, cur);
    conn_ln_in_w_ = upload_vec(*w.conn_ln_in_w, cur);
    conn_ln_in_b_ = upload_vec(*w.conn_ln_in_b, cur);
    conn_ln_mid_w_ = upload_vec(*w.conn_ln_mid_w, cur);
    conn_ln_mid_b_ = upload_vec(*w.conn_ln_mid_b, cur);
    conn_mlp_fc2_w_ = upload_mat(*w.conn_mlp_fc2_w, od, od, cur);
    conn_ln_out_w_ = upload_vec(*w.conn_ln_out_w, cur);
    conn_ln_out_b_ = upload_vec(*w.conn_ln_out_b, cur);
    coarse_ = upload_path(w.coarse, cur);
    has_fine_ = w.has_fine;
    if (has_fine_) fine_ = upload_path(w.fine, cur);
    has_router_ = w.has_router;
    if (has_router_) {
        const int rd = static_cast<int>(v_.density_router_d);
        router_.att_w = upload_mat(*w.router.att_w, d, 1, cur);
        router_.att_b = upload_vec(*w.router.att_b, cur);
        router_.norm_w = upload_vec(*w.router.norm_w, cur);
        router_.norm_b = upload_vec(*w.router.norm_b, cur);
        router_.fc1_w = upload_mat(*w.router.fc1_w, d, rd, cur);
        router_.fc1_b = upload_vec(*w.router.fc1_b, cur);
        router_.fc2_w = upload_mat(*w.router.fc2_w, rd, 1, cur);
        router_.fc2_b = upload_vec(*w.router.fc2_b, cur);
    }
}

void VisionForward::ensure_scratch(uint32_t n_patches, uint32_t n_tokens, uint32_t merged_d) {
    if (n_patches <= sc_.n_patches && n_tokens <= sc_.max_tok && merged_d <= sc_.max_merged) return;
    const uint32_t np = std::max(n_patches, v_.num_patches());
    const uint32_t mt = std::max(n_tokens, v_.tokens_per_tile(v_.use_fine_route));
    const uint32_t mm = std::max(merged_d, v_.d * v_.scale_factor * v_.scale_factor);
    auto af = [](DevBuf& b, size_t cnt) { b.alloc(std::max<size_t>(cnt * sizeof(float), 16)); };
    af(sc_.x, static_cast<size_t>(np) * v_.d);
    af(sc_.h, static_cast<size_t>(np) * v_.d);
    af(sc_.q, static_cast<size_t>(np) * v_.d);
    af(sc_.k, static_cast<size_t>(np) * v_.d);
    af(sc_.v, static_cast<size_t>(np) * v_.d);
    af(sc_.att, static_cast<size_t>(np) * v_.d);
    af(sc_.ffn, static_cast<size_t>(np) * v_.d_ff);
    af(sc_.shuf, static_cast<size_t>(mt) * mm);
    af(sc_.proj, std::max<size_t>(static_cast<size_t>(mt) * v_.out_d, v_.density_router_d + 16));
    af(sc_.feat, static_cast<size_t>(mt) * v_.out_d);
    af(sc_.pos_tmp, std::max<size_t>(static_cast<size_t>(np) * v_.d, static_cast<size_t>(mt) * v_.out_d));
    af(sc_.patch_in, static_cast<size_t>(np) * v_.num_channels * v_.patch_size * v_.patch_size);
    af(sc_.router_buf, static_cast<size_t>(np) + v_.d + 16);
    sc_.ds_taps.resize(v_.deepstack_indexes.size());
    for (DevBuf& b : sc_.ds_taps) af(b, static_cast<size_t>(np) * v_.d);
    sc_.n_patches = np;
    sc_.max_tok = mt;
    sc_.max_merged = mm;
}

void VisionForward::run_patch_embed(const VisionTileInput& in, uint32_t gh, uint32_t gw) {
    const uint32_t p = v_.patch_size, n_patches = gh * gw;
    const size_t patch_k = static_cast<size_t>(v_.num_channels) * p * p;
    const size_t plane = static_cast<size_t>(in.height) * in.width;
    std::vector<float> host_patches(static_cast<size_t>(n_patches) * patch_k, 0.0f);
    for (uint32_t py = 0; py < gh; ++py) {
        for (uint32_t px = 0; px < gw; ++px) {
            float* dst = &host_patches[(static_cast<size_t>(py) * gw + px) * patch_k];
            for (uint32_t c = 0; c < v_.num_channels; ++c) {
                for (uint32_t ky = 0; ky < p; ++ky) {
                    const size_t src =
                        c * plane + (static_cast<size_t>(py) * p + ky) * in.width + static_cast<size_t>(px) * p;
                    std::memcpy(dst + (c * p + ky) * p, in.pixels + src, p * sizeof(float));
                }
            }
        }
    }
    cuda_check(cudaMemcpyAsync(sc_.patch_in.raw(), host_patches.data(), host_patches.size() * sizeof(float),
                               cudaMemcpyHostToDevice, st_),
               "vit copy patches");
    launch_vit_gemm(sc_.patch_in.as<float>(), sc_.x.as<float>(), static_cast<int>(n_patches),
                    {patch_w_, patch_b_, VitEpilogue::None}, st_);
    const float* pos_dev = pos_embd_;
    std::vector<float> pos_interp;
    if (gh != v_.grid_side() || gw != v_.grid_side()) {
        pos_interp = interpolate_pos_2d(pos_embd_host_, v_.grid_side(), gh, gw, v_.d);
        cuda_check(cudaMemcpyAsync(sc_.pos_tmp.raw(), pos_interp.data(), pos_interp.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, st_),
                   "vit copy pos");
        pos_dev = sc_.pos_tmp.as<float>();
    }
    const int64_t total = static_cast<int64_t>(n_patches) * v_.d;
    k_gd_vit_add_inplace<<<static_cast<unsigned>((total + 255) / 256), 256, 0, st_>>>(sc_.x.as<float>(), pos_dev,
                                                                                      total);
    cuda_check(cudaStreamSynchronize(st_), "vit patch sync");
}

void VisionForward::run_layer(const VitLayerWeights& L, uint32_t n_patches) {
    const int M = static_cast<int>(n_patches), d = static_cast<int>(v_.d), hd = static_cast<int>(v_.head_dim());
    float* xd = sc_.x.as<float>();
    float* hd_buf = sc_.h.as<float>();
    k_gd_vit_layernorm<<<static_cast<unsigned>(M), 256, 0, st_>>>({xd, L.ln1_w, L.ln1_b, hd_buf, d, v_.layer_norm_eps});
    launch_vit_gemm(hd_buf, sc_.q.as<float>(), M, {L.q_w, L.q_b, VitEpilogue::None}, st_);
    launch_vit_gemm(hd_buf, sc_.k.as<float>(), M, {L.k_w, L.k_b, VitEpilogue::None}, st_);
    launch_vit_gemm(hd_buf, sc_.v.as<float>(), M, {L.v_w, L.v_b, VitEpilogue::None}, st_);
    k_gd_vit_mha<<<dim3(static_cast<unsigned>(M), v_.n_head), 128, 0, st_>>>(
        {sc_.q.as<float>(), sc_.k.as<float>(), sc_.v.as<float>(), sc_.att.as<float>(), M, static_cast<int>(v_.n_head),
         hd, 1.0f / std::sqrt(static_cast<float>(hd))});
    launch_vit_gemm(sc_.att.as<float>(), xd, M, {L.o_w, L.o_b, VitEpilogue::AddResidual}, st_);
    k_gd_vit_layernorm<<<static_cast<unsigned>(M), 256, 0, st_>>>({xd, L.ln2_w, L.ln2_b, hd_buf, d, v_.layer_norm_eps});
    launch_vit_gemm(hd_buf, sc_.ffn.as<float>(), M, {L.up_w, L.up_b, VitEpilogue::GeluTanh}, st_);
    launch_vit_gemm(sc_.ffn.as<float>(), xd, M, {L.down_w, L.down_b, VitEpilogue::AddResidual}, st_);
}

float VisionForward::run_router(uint32_t n_patches) {
    float* rb = sc_.router_buf.as<float>();
    launch_vit_gemm(sc_.x.as<float>(), rb, static_cast<int>(n_patches),
                    {router_.att_w, router_.att_b, VitEpilogue::None}, st_);
    float* pooled = rb + n_patches;
    k_gd_router_pool<<<1, 256, 0, st_>>>(sc_.x.as<float>(), rb, pooled, static_cast<int>(n_patches),
                                         static_cast<int>(v_.d));
    k_gd_vit_layernorm<<<1, 256, 0, st_>>>(
        {pooled, router_.norm_w, router_.norm_b, pooled, static_cast<int>(v_.d), 1e-5f});
    launch_vit_gemm(pooled, sc_.proj.as<float>(), 1, {router_.fc1_w, router_.fc1_b, VitEpilogue::GeluExact}, st_);
    launch_vit_gemm(sc_.proj.as<float>(), rb, 1, {router_.fc2_w, router_.fc2_b, VitEpilogue::None}, st_);
    float logit = 0.0f;
    cuda_check(cudaMemcpyAsync(&logit, rb, sizeof(float), cudaMemcpyDeviceToHost, st_), "vit router copy");
    cuda_check(cudaStreamSynchronize(st_), "vit router sync");
    return logit;
}

void VisionForward::run_connector(uint32_t gh, uint32_t gw, uint32_t scale, bool fine,
                                  GraniteDoclingVisionOutput& out) {
    const uint32_t n_patches = gh * gw, out_h = gh / scale, out_w = gw / scale;
    const uint32_t n_tokens = out_h * out_w, merged_d = v_.d * scale * scale;
    const auto& path = fine ? fine_ : coarse_;
    out.n_tokens = n_tokens;

    k_gd_vit_layernorm<<<n_patches, 256, 0, st_>>>(
        {sc_.x.as<float>(), conn_ln_in_w_, conn_ln_in_b_, sc_.h.as<float>(), static_cast<int>(v_.d), 1e-5f});
    const int64_t shuf_n = static_cast<int64_t>(n_tokens) * merged_d;
    k_gd_vit_pixel_shuffle<<<static_cast<unsigned>((shuf_n + 255) / 256), 256, 0, st_>>>(
        {sc_.h.as<float>(), sc_.shuf.as<float>(), static_cast<int>(gh), static_cast<int>(gw), static_cast<int>(v_.d),
         static_cast<int>(scale)});
    launch_vit_gemm(sc_.shuf.as<float>(), sc_.proj.as<float>(), static_cast<int>(n_tokens),
                    {path.proj_w, nullptr, VitEpilogue::None}, st_);
    const std::vector<float> pos2d = build_2d_sinusoidal_pos_embed(out_h, out_w, v_.out_d);
    cuda_check(
        cudaMemcpyAsync(sc_.pos_tmp.raw(), pos2d.data(), pos2d.size() * sizeof(float), cudaMemcpyHostToDevice, st_),
        "vit copy pos2d");
    const int64_t feat_n = static_cast<int64_t>(n_tokens) * v_.out_d;
    k_gd_vit_add_inplace<<<static_cast<unsigned>((feat_n + 255) / 256), 256, 0, st_>>>(sc_.proj.as<float>(),
                                                                                       sc_.pos_tmp.as<float>(), feat_n);
    k_gd_vit_layernorm<<<n_tokens, 256, 0, st_>>>({sc_.proj.as<float>(), conn_ln_mid_w_, conn_ln_mid_b_,
                                                   sc_.proj.as<float>(), static_cast<int>(v_.out_d), 1e-5f});
    k_gd_vit_gelu_exact_inplace<<<static_cast<unsigned>((feat_n + 255) / 256), 256, 0, st_>>>(sc_.proj.as<float>(),
                                                                                              feat_n);
    launch_vit_gemm(sc_.proj.as<float>(), sc_.feat.as<float>(), static_cast<int>(n_tokens),
                    {conn_mlp_fc2_w_, nullptr, VitEpilogue::None}, st_);
    k_gd_vit_layernorm<<<n_tokens, 256, 0, st_>>>({sc_.feat.as<float>(), conn_ln_out_w_, conn_ln_out_b_,
                                                   sc_.feat.as<float>(), static_cast<int>(v_.out_d), 1e-5f});
    out.image_features.resize(static_cast<size_t>(feat_n));
    cuda_check(cudaMemcpyAsync(out.image_features.data(), sc_.feat.raw(), static_cast<size_t>(feat_n) * sizeof(float),
                               cudaMemcpyDeviceToHost, st_),
               "vit copy feat");

    out.deepstack.resize(sc_.ds_taps.size());
    for (size_t k = 0; k < sc_.ds_taps.size(); ++k) {
        const auto& dm = path.deepstack[k];
        k_gd_vit_pixel_shuffle<<<static_cast<unsigned>((shuf_n + 255) / 256), 256, 0, st_>>>(
            {sc_.ds_taps[k].as<float>(), sc_.shuf.as<float>(), static_cast<int>(gh), static_cast<int>(gw),
             static_cast<int>(v_.d), static_cast<int>(scale)});
        k_gd_vit_layernorm<<<n_tokens, 256, 0, st_>>>(
            {sc_.shuf.as<float>(), dm.ln_w, dm.ln_b, sc_.shuf.as<float>(), static_cast<int>(merged_d), 1e-5f});
        launch_vit_gemm(sc_.shuf.as<float>(), sc_.proj.as<float>(), static_cast<int>(n_tokens),
                        {dm.fc1_w, dm.fc1_b, VitEpilogue::GeluExact}, st_);
        launch_vit_gemm(sc_.proj.as<float>(), sc_.feat.as<float>(), static_cast<int>(n_tokens),
                        {dm.fc2_w, dm.fc2_b, VitEpilogue::None}, st_);
        out.deepstack[k].resize(static_cast<size_t>(feat_n));
        cuda_check(cudaMemcpyAsync(out.deepstack[k].data(), sc_.feat.raw(), static_cast<size_t>(feat_n) * sizeof(float),
                                   cudaMemcpyDeviceToHost, st_),
                   "vit copy ds");
    }
    cuda_check(cudaStreamSynchronize(st_), "vit conn sync");
}

GraniteDoclingVisionOutput VisionForward::encode(const VisionTileInput& in) {
    if (!in.pixels || in.height == 0 || in.width == 0)
        throw std::invalid_argument("CUDA granite_docling: empty tile input");
    if (in.height % v_.patch_size != 0 || in.width % v_.patch_size != 0)
        throw std::invalid_argument("CUDA granite_docling: tile dimensions must be multiples of patch_size");
    if (in.fine && !has_fine_) throw std::invalid_argument("CUDA granite_docling: fine connector route not available");
    const uint32_t gh = in.height / v_.patch_size, gw = in.width / v_.patch_size;
    const uint32_t scale = v_.route_scale(in.fine);
    if (gh % scale != 0 || gw % scale != 0)
        throw std::invalid_argument("CUDA granite_docling: tile patch grid not divisible by connector scale_factor");
    const uint32_t n_patches = gh * gw, n_tokens = (gh / scale) * (gw / scale);
    ensure_scratch(n_patches, n_tokens, v_.d * scale * scale);
    run_patch_embed(in, gh, gw);
    size_t tap_i = 0;
    for (uint32_t l = 0; l < v_.n_layer; ++l) {
        run_layer(layers_[l], n_patches);
        if (std::find(v_.deepstack_indexes.begin(), v_.deepstack_indexes.end(), l) != v_.deepstack_indexes.end()) {
            cuda_check(
                cudaMemcpyAsync(sc_.ds_taps[tap_i++].raw(), sc_.x.raw(),
                                static_cast<size_t>(n_patches) * v_.d * sizeof(float), cudaMemcpyDeviceToDevice, st_),
                "vit copy tap");
        }
    }
    k_gd_vit_layernorm<<<n_patches, 256, 0, st_>>>(
        {sc_.x.as<float>(), post_ln_w_, post_ln_b_, sc_.x.as<float>(), static_cast<int>(v_.d), v_.layer_norm_eps});
    GraniteDoclingVisionOutput out{};
    if (has_router_) {
        out.has_router_logit = true;
        out.router_logit = run_router(n_patches);
        out.prefer_fine = (1.0f / (1.0f + std::exp(-out.router_logit))) >= v_.density_router_thr;
    }
    run_connector(gh, gw, scale, in.fine, out);
    return out;
}

}  // namespace tona::cuda::granite_docling
