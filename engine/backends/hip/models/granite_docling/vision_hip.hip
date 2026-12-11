// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include "backends/hip/kernels/forward_util.h"
#include "backends/hip/models/granite_docling/plan.h"
#include "backends/hip/models/granite_docling/vision_hip.h"
#include "backends/hip/models/granite_docling/vision_kernels.h"
#include "gguf/quant.h"

namespace tona::gpu::granite_docling {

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
    return gd_align_up(static_cast<size_t>(t.elements()) * (t.type == 0 ? sizeof(float) : sizeof(_Float16)));
}

size_t vec_dev_bytes(const TensorInfo& t) { return gd_align_up(static_cast<size_t>(t.elements()) * sizeof(float)); }

struct ArenaCursor {
    uint8_t* arena = nullptr;
    size_t off = 0;
    hipStream_t st = nullptr;
};

const float* upload_vec(const TensorInfo& t, ArenaCursor& cur) {
    float* dst = reinterpret_cast<float*>(cur.arena + cur.off);
    const size_t n = static_cast<size_t>(t.elements());
    if (t.type == 0) {
        HIPCHECK(hipMemcpyAsync(dst, t.data, n * sizeof(float), hipMemcpyHostToDevice, cur.st));
    } else {
        const std::vector<float> tmp = tensor_to_f32(t);
        HIPCHECK(hipMemcpyAsync(dst, tmp.data(), n * sizeof(float), hipMemcpyHostToDevice, cur.st));
        HIPCHECK(hipStreamSynchronize(cur.st));
    }
    cur.off += vec_dev_bytes(t);
    return dst;
}

VitWeight upload_mat(const TensorInfo& t, int in, int out, ArenaCursor& cur) {
    void* dst = cur.arena + cur.off;
    const size_t n = static_cast<size_t>(t.elements());
    const bool is_f32 = (t.type == 0);
    if (is_f32 || t.type == 1) {
        HIPCHECK(hipMemcpyAsync(dst, t.data, n * (is_f32 ? sizeof(float) : sizeof(_Float16)), hipMemcpyHostToDevice,
                                cur.st));
    } else {
        const std::vector<float> f32 = tensor_to_f32(t);
        std::vector<_Float16> f16(n);
        for (size_t i = 0; i < n; ++i) f16[i] = static_cast<_Float16>(f32[i]);
        HIPCHECK(hipMemcpyAsync(dst, f16.data(), n * sizeof(_Float16), hipMemcpyHostToDevice, cur.st));
        HIPCHECK(hipStreamSynchronize(cur.st));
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
    dst.proj_w = upload_mat(*src.proj_w, (int)src.proj_w->dims[0], (int)src.proj_w->dims[1], cur);
    dst.deepstack.resize(src.deepstack_mergers.size());
    for (size_t k = 0; k < src.deepstack_mergers.size(); ++k) {
        const auto& S = src.deepstack_mergers[k];
        auto& D = dst.deepstack[k];
        D.ln_w = upload_vec(*S.ln_w, cur);
        D.ln_b = upload_vec(*S.ln_b, cur);
        D.fc1_w = upload_mat(*S.fc1_w, (int)S.fc1_w->dims[0], (int)S.fc1_w->dims[1], cur);
        D.fc1_b = upload_vec(*S.fc1_b, cur);
        D.fc2_w = upload_mat(*S.fc2_w, (int)S.fc2_w->dims[0], (int)S.fc2_w->dims[1], cur);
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
    const int iy = (int)std::floor(fy), ix = (int)std::floor(fx);
    float wy[4], wx[4], wsum = 0.0f;
    for (int k = 0; k < 4; ++k) {
        wy[k] = cubic_weight(fy - (float)(iy - 1 + k));
        wx[k] = cubic_weight(fx - (float)(ix - 1 + k));
    }
    for (int ky = 0; ky < 4; ++ky)
        for (int kx = 0; kx < 4; ++kx) wsum += wy[ky] * wx[kx];
    for (int ky = 0; ky < 4; ++ky) {
        const int cy = std::clamp(iy - 1 + ky, 0, (int)src_side - 1);
        for (int kx = 0; kx < 4; ++kx) {
            const int cx = std::clamp(ix - 1 + kx, 0, (int)src_side - 1);
            const float wt = wsum != 0.0f ? (wy[ky] * wx[kx]) / wsum : 0.0f;
            const float* src = &table[((size_t)cy * src_side + (size_t)cx) * d];
            for (uint32_t c = 0; c < d; ++c) dst[c] += wt * src[c];
        }
    }
}

std::vector<float> interpolate_pos_2d(const std::vector<float>& table, uint32_t src_side, uint32_t dst_h,
                                      uint32_t dst_w, uint32_t d) {
    std::vector<float> out((size_t)dst_h * dst_w * d, 0.0f);
    const float sy = (float)src_side / (float)dst_h;
    const float sx = (float)src_side / (float)dst_w;
    for (uint32_t dy = 0; dy < dst_h; ++dy) {
        const float fy = ((float)dy + 0.5f) * sy - 0.5f;
        for (uint32_t dx = 0; dx < dst_w; ++dx) {
            const float fx = ((float)dx + 0.5f) * sx - 0.5f;
            sample_bicubic_pixel(table, src_side, d, fy, fx, &out[((size_t)dy * dst_w + dx) * d]);
        }
    }
    return out;
}

float* alloc_f32(size_t count, size_t& bytes) {
    float* p = nullptr;
    const size_t n = std::max<size_t>(count * sizeof(float), 16);
    HIPCHECK(hipMalloc(&p, n));
    bytes += n;
    return p;
}

}  // namespace

VisionForward::VisionForward(const GraniteDoclingVisionWeights& w, GraniteDoclingVisionHparams v, hipStream_t st)
    : v_(std::move(v)), st_(st) {
    if (v_.head_dim() > 256) throw std::runtime_error("HIP granite_docling: vision head_dim > 256 unsupported");
    pos_embd_host_ = tensor_to_f32(*w.pos_embd_w);
    try {
        upload_weights(w);
        HIPCHECK(hipStreamSynchronize(st_));
    } catch (...) {
        if (st_) (void)hipStreamSynchronize(st_);
        free_scratch();
        if (w_arena_) (void)hipFree(w_arena_), w_arena_ = nullptr;
        throw;
    }
}

VisionForward::~VisionForward() {
    free_scratch();
    if (w_arena_) (void)hipFree(w_arena_), w_arena_ = nullptr;
}

void VisionForward::upload_weights(const GraniteDoclingVisionWeights& w) {
    const size_t arena_b = vision_arena_bytes(w);
    HIPCHECK(hipMalloc(&w_arena_, std::max<size_t>(arena_b, 16)));
    vram_bytes_ += arena_b;
    ArenaCursor cur{w_arena_, 0, st_};
    const int patch_k = (int)(v_.num_channels * v_.patch_size * v_.patch_size);
    patch_w_ = upload_mat(*w.patch_embd_w, patch_k, (int)v_.d, cur);
    patch_b_ = upload_vec(*w.patch_embd_b, cur);
    pos_embd_ = upload_vec(*w.pos_embd_w, cur);
    layers_.resize(v_.n_layer);
    for (uint32_t l = 0; l < v_.n_layer; ++l) {
        const auto& S = w.layers[l];
        auto& D = layers_[l];
        D.ln1_w = upload_vec(*S.ln1_w, cur);
        D.ln1_b = upload_vec(*S.ln1_b, cur);
        D.q_w = upload_mat(*S.attn_q_w, (int)v_.d, (int)v_.d, cur);
        D.q_b = upload_vec(*S.attn_q_b, cur);
        D.k_w = upload_mat(*S.attn_k_w, (int)v_.d, (int)v_.d, cur);
        D.k_b = upload_vec(*S.attn_k_b, cur);
        D.v_w = upload_mat(*S.attn_v_w, (int)v_.d, (int)v_.d, cur);
        D.v_b = upload_vec(*S.attn_v_b, cur);
        D.o_w = upload_mat(*S.attn_out_w, (int)v_.d, (int)v_.d, cur);
        D.o_b = upload_vec(*S.attn_out_b, cur);
        D.ln2_w = upload_vec(*S.ln2_w, cur);
        D.ln2_b = upload_vec(*S.ln2_b, cur);
        D.up_w = upload_mat(*S.ffn_up_w, (int)v_.d, (int)v_.d_ff, cur);
        D.up_b = upload_vec(*S.ffn_up_b, cur);
        D.down_w = upload_mat(*S.ffn_down_w, (int)v_.d_ff, (int)v_.d, cur);
        D.down_b = upload_vec(*S.ffn_down_b, cur);
    }
    post_ln_w_ = upload_vec(*w.post_ln_w, cur);
    post_ln_b_ = upload_vec(*w.post_ln_b, cur);
    conn_ln_in_w_ = upload_vec(*w.conn_ln_in_w, cur);
    conn_ln_in_b_ = upload_vec(*w.conn_ln_in_b, cur);
    conn_ln_mid_w_ = upload_vec(*w.conn_ln_mid_w, cur);
    conn_ln_mid_b_ = upload_vec(*w.conn_ln_mid_b, cur);
    conn_mlp_fc2_w_ = upload_mat(*w.conn_mlp_fc2_w, (int)v_.out_d, (int)v_.out_d, cur);
    conn_ln_out_w_ = upload_vec(*w.conn_ln_out_w, cur);
    conn_ln_out_b_ = upload_vec(*w.conn_ln_out_b, cur);
    coarse_ = upload_path(w.coarse, cur);
    has_fine_ = w.has_fine;
    if (has_fine_) fine_ = upload_path(w.fine, cur);
    has_router_ = w.has_router;
    if (has_router_) {
        router_.att_w = upload_mat(*w.router.att_w, (int)v_.d, 1, cur);
        router_.att_b = upload_vec(*w.router.att_b, cur);
        router_.norm_w = upload_vec(*w.router.norm_w, cur);
        router_.norm_b = upload_vec(*w.router.norm_b, cur);
        router_.fc1_w = upload_mat(*w.router.fc1_w, (int)v_.d, (int)v_.density_router_d, cur);
        router_.fc1_b = upload_vec(*w.router.fc1_b, cur);
        router_.fc2_w = upload_mat(*w.router.fc2_w, (int)v_.density_router_d, 1, cur);
        router_.fc2_b = upload_vec(*w.router.fc2_b, cur);
    }
}

void VisionForward::free_scratch() {
    auto freep = [](float*& p) {
        if (p) (void)hipFree(p), p = nullptr;
    };
    freep(sc_.x), freep(sc_.h), freep(sc_.q), freep(sc_.k), freep(sc_.v), freep(sc_.att), freep(sc_.ffn);
    freep(sc_.shuf), freep(sc_.proj), freep(sc_.feat), freep(sc_.pos_tmp), freep(sc_.patch_in), freep(sc_.router_buf);
    for (float*& p : sc_.ds_taps) freep(p);
    sc_.ds_taps.clear();
    sc_.n_patches = sc_.max_tok = sc_.max_merged = 0;
}

void VisionForward::ensure_scratch(uint32_t n_patches, uint32_t n_tokens, uint32_t merged_d) {
    if (n_patches <= sc_.n_patches && n_tokens <= sc_.max_tok && merged_d <= sc_.max_merged) return;
    free_scratch();
    const uint32_t np = std::max(n_patches, v_.num_patches());
    const uint32_t mt = std::max(n_tokens, v_.tokens_per_tile(v_.use_fine_route));
    const uint32_t mm = std::max(merged_d, v_.d * v_.scale_factor * v_.scale_factor);
    size_t sb = 0;
    sc_.x = alloc_f32((size_t)np * v_.d, sb);
    sc_.h = alloc_f32((size_t)np * v_.d, sb);
    sc_.q = alloc_f32((size_t)np * v_.d, sb);
    sc_.k = alloc_f32((size_t)np * v_.d, sb);
    sc_.v = alloc_f32((size_t)np * v_.d, sb);
    sc_.att = alloc_f32((size_t)np * v_.d, sb);
    sc_.ffn = alloc_f32((size_t)np * v_.d_ff, sb);
    sc_.shuf = alloc_f32((size_t)mt * mm, sb);
    sc_.proj = alloc_f32(std::max<size_t>((size_t)mt * v_.out_d, v_.density_router_d + 16), sb);
    sc_.feat = alloc_f32((size_t)mt * v_.out_d, sb);
    sc_.pos_tmp = alloc_f32(std::max<size_t>((size_t)np * v_.d, (size_t)mt * v_.out_d), sb);
    sc_.patch_in = alloc_f32((size_t)np * v_.num_channels * v_.patch_size * v_.patch_size, sb);
    sc_.router_buf = alloc_f32((size_t)np + v_.d + 16, sb);
    sc_.ds_taps.resize(v_.deepstack_indexes.size());
    for (float*& p : sc_.ds_taps) p = alloc_f32((size_t)np * v_.d, sb);
    sc_.n_patches = np;
    sc_.max_tok = mt;
    sc_.max_merged = mm;
}

void VisionForward::run_patch_embed(const VisionTileInput& in, uint32_t gh, uint32_t gw) {
    const uint32_t p = v_.patch_size, n_patches = gh * gw;
    const size_t patch_k = (size_t)v_.num_channels * p * p, plane = (size_t)in.height * in.width;
    std::vector<float> host_patches((size_t)n_patches * patch_k, 0.0f);
    for (uint32_t py = 0; py < gh; ++py) {
        for (uint32_t px = 0; px < gw; ++px) {
            float* dst = &host_patches[((size_t)py * gw + px) * patch_k];
            for (uint32_t c = 0; c < v_.num_channels; ++c) {
                for (uint32_t ky = 0; ky < p; ++ky) {
                    const size_t src = c * plane + ((size_t)py * p + ky) * in.width + (size_t)px * p;
                    std::memcpy(dst + (c * p + ky) * p, in.pixels + src, p * sizeof(float));
                }
            }
        }
    }
    HIPCHECK(hipMemcpyAsync(sc_.patch_in, host_patches.data(), host_patches.size() * sizeof(float),
                            hipMemcpyHostToDevice, st_));
    launch_vit_gemm(sc_.patch_in, sc_.x, (int)n_patches, {patch_w_, patch_b_, VitEpilogue::None}, st_);
    const float* pos_dev = pos_embd_;
    std::vector<float> pos_interp;
    if (gh != v_.grid_side() || gw != v_.grid_side()) {
        pos_interp = interpolate_pos_2d(pos_embd_host_, v_.grid_side(), gh, gw, v_.d);
        HIPCHECK(hipMemcpyAsync(sc_.pos_tmp, pos_interp.data(), pos_interp.size() * sizeof(float),
                                hipMemcpyHostToDevice, st_));
        pos_dev = sc_.pos_tmp;
    }
    const int64_t total = (int64_t)n_patches * v_.d;
    k_gd_vit_add_inplace<<<(unsigned)((total + 255) / 256), 256, 0, st_>>>(sc_.x, pos_dev, total);
    HIPCHECK(hipStreamSynchronize(st_));
}

void VisionForward::run_layer(const VitLayerWeights& L, uint32_t n_patches) {
    const int M = (int)n_patches, d = (int)v_.d;
    k_gd_vit_layernorm<<<(unsigned)M, 256, 0, st_>>>({sc_.x, L.ln1_w, L.ln1_b, sc_.h, d, v_.layer_norm_eps});
    launch_vit_gemm(sc_.h, sc_.q, M, {L.q_w, L.q_b, VitEpilogue::None}, st_);
    launch_vit_gemm(sc_.h, sc_.k, M, {L.k_w, L.k_b, VitEpilogue::None}, st_);
    launch_vit_gemm(sc_.h, sc_.v, M, {L.v_w, L.v_b, VitEpilogue::None}, st_);
    const int hd = (int)v_.head_dim();
    k_gd_vit_mha<<<dim3((unsigned)M, v_.n_head), 128, 0, st_>>>(
        {sc_.q, sc_.k, sc_.v, sc_.att, M, (int)v_.n_head, hd, 1.0f / std::sqrt((float)hd)});
    launch_vit_gemm(sc_.att, sc_.x, M, {L.o_w, L.o_b, VitEpilogue::AddResidual}, st_);
    k_gd_vit_layernorm<<<(unsigned)M, 256, 0, st_>>>({sc_.x, L.ln2_w, L.ln2_b, sc_.h, d, v_.layer_norm_eps});
    launch_vit_gemm(sc_.h, sc_.ffn, M, {L.up_w, L.up_b, VitEpilogue::GeluTanh}, st_);
    launch_vit_gemm(sc_.ffn, sc_.x, M, {L.down_w, L.down_b, VitEpilogue::AddResidual}, st_);
}

float VisionForward::run_router(uint32_t n_patches) {
    launch_vit_gemm(sc_.x, sc_.router_buf, (int)n_patches, {router_.att_w, router_.att_b, VitEpilogue::None}, st_);
    float* pooled = sc_.router_buf + n_patches;
    k_gd_router_pool<<<1, 256, 0, st_>>>(sc_.x, sc_.router_buf, pooled, (int)n_patches, (int)v_.d);
    k_gd_vit_layernorm<<<1, 256, 0, st_>>>({pooled, router_.norm_w, router_.norm_b, pooled, (int)v_.d, 1e-5f});
    launch_vit_gemm(pooled, sc_.proj, 1, {router_.fc1_w, router_.fc1_b, VitEpilogue::GeluExact}, st_);
    launch_vit_gemm(sc_.proj, sc_.router_buf, 1, {router_.fc2_w, router_.fc2_b, VitEpilogue::None}, st_);
    float logit = 0.0f;
    HIPCHECK(hipMemcpyAsync(&logit, sc_.router_buf, sizeof(float), hipMemcpyDeviceToHost, st_));
    HIPCHECK(hipStreamSynchronize(st_));
    return logit;
}

void VisionForward::run_connector(uint32_t gh, uint32_t gw, uint32_t scale, bool fine,
                                  GraniteDoclingVisionOutput& out) {
    const uint32_t n_patches = gh * gw, out_h = gh / scale, out_w = gw / scale;
    const uint32_t n_tokens = out_h * out_w, merged_d = v_.d * scale * scale;
    const auto& path = fine ? fine_ : coarse_;
    out.n_tokens = n_tokens;

    k_gd_vit_layernorm<<<n_patches, 256, 0, st_>>>({sc_.x, conn_ln_in_w_, conn_ln_in_b_, sc_.h, (int)v_.d, 1e-5f});
    const int64_t shuf_n = (int64_t)n_tokens * merged_d;
    k_gd_vit_pixel_shuffle<<<(unsigned)((shuf_n + 255) / 256), 256, 0, st_>>>(
        {sc_.h, sc_.shuf, (int)gh, (int)gw, (int)v_.d, (int)scale});
    launch_vit_gemm(sc_.shuf, sc_.proj, (int)n_tokens, {path.proj_w, nullptr, VitEpilogue::None}, st_);
    const std::vector<float> pos2d = build_2d_sinusoidal_pos_embed(out_h, out_w, v_.out_d);
    HIPCHECK(hipMemcpyAsync(sc_.pos_tmp, pos2d.data(), pos2d.size() * sizeof(float), hipMemcpyHostToDevice, st_));
    const int64_t feat_n = (int64_t)n_tokens * v_.out_d;
    k_gd_vit_add_inplace<<<(unsigned)((feat_n + 255) / 256), 256, 0, st_>>>(sc_.proj, sc_.pos_tmp, feat_n);
    k_gd_vit_layernorm<<<n_tokens, 256, 0, st_>>>(
        {sc_.proj, conn_ln_mid_w_, conn_ln_mid_b_, sc_.proj, (int)v_.out_d, 1e-5f});
    k_gd_vit_gelu_exact_inplace<<<(unsigned)((feat_n + 255) / 256), 256, 0, st_>>>(sc_.proj, feat_n);
    launch_vit_gemm(sc_.proj, sc_.feat, (int)n_tokens, {conn_mlp_fc2_w_, nullptr, VitEpilogue::None}, st_);
    k_gd_vit_layernorm<<<n_tokens, 256, 0, st_>>>(
        {sc_.feat, conn_ln_out_w_, conn_ln_out_b_, sc_.feat, (int)v_.out_d, 1e-5f});
    out.image_features.resize((size_t)feat_n);
    HIPCHECK(hipMemcpyAsync(out.image_features.data(), sc_.feat, (size_t)feat_n * sizeof(float), hipMemcpyDeviceToHost,
                            st_));

    out.deepstack.resize(sc_.ds_taps.size());
    for (size_t k = 0; k < sc_.ds_taps.size(); ++k) {
        const auto& dm = path.deepstack[k];
        k_gd_vit_pixel_shuffle<<<(unsigned)((shuf_n + 255) / 256), 256, 0, st_>>>(
            {sc_.ds_taps[k], sc_.shuf, (int)gh, (int)gw, (int)v_.d, (int)scale});
        k_gd_vit_layernorm<<<n_tokens, 256, 0, st_>>>({sc_.shuf, dm.ln_w, dm.ln_b, sc_.shuf, (int)merged_d, 1e-5f});
        launch_vit_gemm(sc_.shuf, sc_.proj, (int)n_tokens, {dm.fc1_w, dm.fc1_b, VitEpilogue::GeluExact}, st_);
        launch_vit_gemm(sc_.proj, sc_.feat, (int)n_tokens, {dm.fc2_w, dm.fc2_b, VitEpilogue::None}, st_);
        out.deepstack[k].resize((size_t)feat_n);
        HIPCHECK(hipMemcpyAsync(out.deepstack[k].data(), sc_.feat, (size_t)feat_n * sizeof(float),
                                hipMemcpyDeviceToHost, st_));
    }
    HIPCHECK(hipStreamSynchronize(st_));
}

GraniteDoclingVisionOutput VisionForward::encode(const VisionTileInput& in) {
    if (!in.pixels || in.height == 0 || in.width == 0)
        throw std::invalid_argument("HIP granite_docling: empty tile input");
    if (in.height % v_.patch_size != 0 || in.width % v_.patch_size != 0)
        throw std::invalid_argument("HIP granite_docling: tile dimensions must be multiples of patch_size");
    if (in.fine && !has_fine_) throw std::invalid_argument("HIP granite_docling: fine connector route not available");
    const uint32_t gh = in.height / v_.patch_size, gw = in.width / v_.patch_size;
    const uint32_t scale = v_.route_scale(in.fine);
    if (gh % scale != 0 || gw % scale != 0)
        throw std::invalid_argument("HIP granite_docling: tile patch grid not divisible by connector scale_factor");
    const uint32_t n_patches = gh * gw, n_tokens = (gh / scale) * (gw / scale);
    ensure_scratch(n_patches, n_tokens, v_.d * scale * scale);
    run_patch_embed(in, gh, gw);
    size_t tap_i = 0;
    for (uint32_t l = 0; l < v_.n_layer; ++l) {
        run_layer(layers_[l], n_patches);
        if (std::find(v_.deepstack_indexes.begin(), v_.deepstack_indexes.end(), l) != v_.deepstack_indexes.end()) {
            HIPCHECK(hipMemcpyAsync(sc_.ds_taps[tap_i++], sc_.x, (size_t)n_patches * v_.d * sizeof(float),
                                    hipMemcpyDeviceToDevice, st_));
        }
    }
    k_gd_vit_layernorm<<<n_patches, 256, 0, st_>>>(
        {sc_.x, post_ln_w_, post_ln_b_, sc_.x, (int)v_.d, v_.layer_norm_eps});
    GraniteDoclingVisionOutput out{};
    if (has_router_) {
        out.has_router_logit = true;
        out.router_logit = run_router(n_patches);
        out.prefer_fine = (1.0f / (1.0f + std::exp(-out.router_logit))) >= v_.density_router_thr;
    }
    run_connector(gh, gw, scale, in.fine, out);
    return out;
}

}  // namespace tona::gpu::granite_docling
