// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/granite_docling/vision.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "gguf/quant.h"

namespace tona {

namespace {

constexpr float kClipMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
constexpr float kClipStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};

std::vector<float> tensor_to_f32(const TensorInfo& t) {
    const uint64_t total = t.elements();
    const int64_t k = static_cast<int64_t>(t.dims[0]);
    const int64_t rows = static_cast<int64_t>(total) / k;
    std::vector<float> out(static_cast<size_t>(total), 0.0f);
    dequantize_rows(t.type, t.data, 0, rows, k, out.data());
    return out;
}

float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + std::tanh(0.79788456080286535588f * x * (1.0f + 0.044715f * x * x)));
}

float gelu_exact(float x) { return 0.5f * x * (1.0f + std::erff(x * 0.70710678118654752440f)); }

float cubic_weight(float t) {
    const float a = -0.75f;  // PyTorch bicubic interpolation kernel (Keys a = -0.75)
    const float x = std::fabs(t);
    if (x <= 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f) return ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a;
    return 0.0f;
}

std::vector<float> linear_rows(const std::vector<float>& x, uint32_t n_rows, const TensorInfo& w, const TensorInfo* b) {
    const uint32_t in_d = static_cast<uint32_t>(w.dims[0]);
    const uint32_t out_d = static_cast<uint32_t>(w.dims[1]);
    const std::vector<float> wf = tensor_to_f32(w);
    const std::vector<float> bf = b ? tensor_to_f32(*b) : std::vector<float>{};
    std::vector<float> y(static_cast<size_t>(n_rows) * out_d, 0.0f);
    for (uint32_t r = 0; r < n_rows; ++r) {
        const float* xr = &x[static_cast<size_t>(r) * in_d];
        float* yr = &y[static_cast<size_t>(r) * out_d];
        for (uint32_t o = 0; o < out_d; ++o) {
            const float* wr = &wf[static_cast<size_t>(o) * in_d];
            double acc = 0.0;
            for (uint32_t i = 0; i < in_d; ++i) acc += static_cast<double>(xr[i]) * static_cast<double>(wr[i]);
            yr[o] = static_cast<float>(acc) + (b ? bf[o] : 0.0f);
        }
    }
    return y;
}

void layer_norm_rows(std::vector<float>& x, uint32_t n_rows, const TensorInfo& w, const TensorInfo& b, float eps) {
    const uint32_t d = static_cast<uint32_t>(w.dims[0]);
    const std::vector<float> wf = tensor_to_f32(w);
    const std::vector<float> bf = tensor_to_f32(b);
    for (uint32_t r = 0; r < n_rows; ++r) {
        float* p = &x[static_cast<size_t>(r) * d];
        double mean = 0.0;
        for (uint32_t i = 0; i < d; ++i) mean += p[i];
        mean /= static_cast<double>(d);
        double var = 0.0;
        for (uint32_t i = 0; i < d; ++i) {
            const double diff = p[i] - mean;
            var += diff * diff;
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(var / static_cast<double>(d)) + eps);
        for (uint32_t i = 0; i < d; ++i) p[i] = (p[i] - static_cast<float>(mean)) * inv * wf[i] + bf[i];
    }
}

void sample_bicubic_pixel(const std::vector<float>& table, uint32_t src_side, uint32_t d, float fy, float fx,
                          float* dst) {
    const int iy = static_cast<int>(std::floor(fy));
    const int ix = static_cast<int>(std::floor(fx));
    float wy[4], wx[4];
    for (int k = 0; k < 4; ++k) {
        wy[k] = cubic_weight(fy - static_cast<float>(iy - 1 + k));
        wx[k] = cubic_weight(fx - static_cast<float>(ix - 1 + k));
    }
    float wsum = 0.0f;
    for (int ky = 0; ky < 4; ++ky) {
        for (int kx = 0; kx < 4; ++kx) wsum += wy[ky] * wx[kx];
    }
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

float patch_channel_dot(const std::vector<float>& kw, const VisionTileInput& in, const GraniteDoclingVisionHparams& v,
                        uint32_t py, uint32_t px, uint32_t e) {
    const uint32_t p = v.patch_size;
    const size_t plane = static_cast<size_t>(in.height) * in.width;
    double acc = 0.0;
    for (uint32_t c = 0; c < v.num_channels; ++c) {
        const size_t kbase = (static_cast<size_t>(e) * v.num_channels + c) * p * p;
        const size_t pbase = c * plane;
        for (uint32_t ky = 0; ky < p; ++ky) {
            const size_t row_off = pbase + (static_cast<size_t>(py) * p + ky) * in.width + static_cast<size_t>(px) * p;
            for (uint32_t kx = 0; kx < p; ++kx)
                acc += static_cast<double>(kw[kbase + static_cast<size_t>(ky) * p + kx]) * in.pixels[row_off + kx];
        }
    }
    return static_cast<float>(acc);
}

std::vector<float> patch_embed(const GraniteDoclingVisionWeights& w, const GraniteDoclingVisionHparams& v,
                               const VisionTileInput& in) {
    const uint32_t gh = in.height / v.patch_size;
    const uint32_t gw = in.width / v.patch_size;
    const uint32_t n_patches = gh * gw;
    const std::vector<float> kw = tensor_to_f32(*w.patch_embd_w);
    const std::vector<float> kb = tensor_to_f32(*w.patch_embd_b);
    const std::vector<float> pos = interpolate_pos_2d(tensor_to_f32(*w.pos_embd_w), v.grid_side(), gh, gw, v.d);
    std::vector<float> out(static_cast<size_t>(n_patches) * v.d, 0.0f);
    for (uint32_t py = 0; py < gh; ++py) {
        for (uint32_t px = 0; px < gw; ++px) {
            const size_t tok = static_cast<size_t>(py) * gw + px;
            for (uint32_t e = 0; e < v.d; ++e)
                out[tok * v.d + e] = patch_channel_dot(kw, in, v, py, px, e) + kb[e] + pos[tok * v.d + e];
        }
    }
    return out;
}

std::vector<float> full_mha(const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v,
                            uint32_t n_tok, uint32_t n_head, uint32_t hd) {
    const uint32_t d = n_head * hd;
    const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
    std::vector<float> out(static_cast<size_t>(n_tok) * d, 0.0f);
    std::vector<double> scores(n_tok, 0.0);
    for (uint32_t h = 0; h < n_head; ++h) {
        for (uint32_t i = 0; i < n_tok; ++i) {
            const float* qi = &q[static_cast<size_t>(i) * d + static_cast<size_t>(h) * hd];
            double mx = -std::numeric_limits<double>::infinity();
            for (uint32_t j = 0; j < n_tok; ++j) {
                const float* kj = &k[static_cast<size_t>(j) * d + static_cast<size_t>(h) * hd];
                double dot = 0.0;
                for (uint32_t s = 0; s < hd; ++s) dot += static_cast<double>(qi[s]) * kj[s];
                scores[j] = dot * scale;
                mx = std::max(mx, scores[j]);
            }
            double sum = 0.0;
            for (double& s : scores) sum += (s = std::exp(s - mx));
            float* oi = &out[static_cast<size_t>(i) * d + static_cast<size_t>(h) * hd];
            for (uint32_t j = 0; j < n_tok; ++j) {
                const float w = static_cast<float>(scores[j] / sum);
                const float* vj = &v[static_cast<size_t>(j) * d + static_cast<size_t>(h) * hd];
                for (uint32_t s = 0; s < hd; ++s) oi[s] += w * vj[s];
            }
        }
    }
    return out;
}

void run_encoder_layer(std::vector<float>& x, uint32_t n_tok, const GraniteDoclingVisionLayer& L,
                       const GraniteDoclingVisionHparams& v) {
    std::vector<float> h = x;
    layer_norm_rows(h, n_tok, *L.ln1_w, *L.ln1_b, v.layer_norm_eps);
    const std::vector<float> q = linear_rows(h, n_tok, *L.attn_q_w, L.attn_q_b);
    const std::vector<float> k = linear_rows(h, n_tok, *L.attn_k_w, L.attn_k_b);
    const std::vector<float> val = linear_rows(h, n_tok, *L.attn_v_w, L.attn_v_b);
    const std::vector<float> att = full_mha(q, k, val, n_tok, v.n_head, v.head_dim());
    const std::vector<float> proj = linear_rows(att, n_tok, *L.attn_out_w, L.attn_out_b);
    for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];
    h = x;
    layer_norm_rows(h, n_tok, *L.ln2_w, *L.ln2_b, v.layer_norm_eps);
    std::vector<float> up = linear_rows(h, n_tok, *L.ffn_up_w, L.ffn_up_b);
    for (float& val_f : up) val_f = gelu_tanh(val_f);
    const std::vector<float> down = linear_rows(up, n_tok, *L.ffn_down_w, L.ffn_down_b);
    for (size_t i = 0; i < x.size(); ++i) x[i] += down[i];
}

float run_density_router(const std::vector<float>& x, uint32_t n_tok, uint32_t d,
                         const GraniteDoclingDensityRouterWeights& r) {
    const std::vector<float> att_logits = linear_rows(x, n_tok, *r.att_w, r.att_b);
    float mx = -std::numeric_limits<float>::infinity();
    for (float v : att_logits) mx = std::max(mx, v);
    double sum = 0.0;
    std::vector<double> w(n_tok, 0.0);
    for (uint32_t i = 0; i < n_tok; ++i) sum += (w[i] = std::exp(static_cast<double>(att_logits[i] - mx)));
    std::vector<float> pooled(d, 0.0f);
    for (uint32_t i = 0; i < n_tok; ++i) {
        const float wi = static_cast<float>(w[i] / sum);
        for (uint32_t j = 0; j < d; ++j) pooled[j] += wi * x[static_cast<size_t>(i) * d + j];
    }
    layer_norm_rows(pooled, 1, *r.norm_w, *r.norm_b, 1e-5f);
    std::vector<float> hid = linear_rows(pooled, 1, *r.fc1_w, r.fc1_b);
    for (float& v : hid) v = gelu_exact(v);
    const std::vector<float> out = linear_rows(hid, 1, *r.fc2_w, r.fc2_b);
    return out[0];
}

GraniteDoclingConnectorPathWeights bind_connector_path(Binder& b, const std::string& prefix,
                                                       const GraniteDoclingVisionHparams& v, uint32_t scale) {
    GraniteDoclingConnectorPathWeights p{};
    const uint64_t scale_sq = static_cast<uint64_t>(scale) * scale;
    if (v.d > 0 && scale_sq > std::numeric_limits<uint64_t>::max() / v.d)
        throw std::overflow_error("GraniteDocling: connector merged dimension overflow");
    const uint64_t merged_d = static_cast<uint64_t>(v.d) * scale_sq;
    p.proj_w = b.need(prefix + "proj.weight", {merged_d, v.out_d});
    for (size_t k = 0; k < v.deepstack_indexes.size(); ++k) {
        const std::string dp = prefix + "ds." + std::to_string(k) + ".";
        GraniteDoclingDeepStackMergerWeights m{};
        m.ln_w = b.need(dp + "ln.weight", {merged_d});
        m.ln_b = b.need(dp + "ln.bias", {merged_d});
        m.fc1_w = b.need(dp + "fc1.weight", {merged_d, v.out_d});
        m.fc1_b = b.need(dp + "fc1.bias", {v.out_d});
        m.fc2_w = b.need(dp + "fc2.weight", {v.out_d, v.out_d});
        m.fc2_b = b.need(dp + "fc2.bias", {v.out_d});
        p.deepstack_mergers.push_back(m);
    }
    return p;
}

uint64_t connector_path_bytes(const GraniteDoclingConnectorPathWeights& p) {
    uint64_t total = p.proj_w ? p.proj_w->bytes : 0;
    for (const auto& m : p.deepstack_mergers)
        total += m.ln_w->bytes + m.ln_b->bytes + m.fc1_w->bytes + m.fc1_b->bytes + m.fc2_w->bytes + m.fc2_b->bytes;
    return total;
}

struct ConnectorDims {
    uint32_t gh = 0, gw = 0, scale = 0;
    bool fine = false;
};

void run_connector(const GraniteDoclingVisionWeights& w, const GraniteDoclingVisionHparams& v,
                   const std::vector<float>& hidden, const std::vector<std::vector<float>>& ds_taps,
                   const ConnectorDims& cd, GraniteDoclingVisionOutput& result) {
    const uint32_t n_patches = cd.gh * cd.gw;
    const uint32_t out_h = cd.gh / cd.scale;
    const uint32_t out_w = cd.gw / cd.scale;
    const uint32_t n_tokens = out_h * out_w;
    result.n_tokens = n_tokens;

    // Connector: ln_in applies only to last_hidden_state (DeepStack taps bypass ln_in, verified in upstream).
    std::vector<float> conn_in = hidden;
    layer_norm_rows(conn_in, n_patches, *w.conn_ln_in_w, *w.conn_ln_in_b, 1e-5f);
    const auto& path = cd.fine ? w.fine : w.coarse;
    std::vector<float> shuffled = pixel_shuffle(conn_in, cd.gh, cd.gw, v.d, cd.scale);
    std::vector<float> projected = linear_rows(shuffled, n_tokens, *path.proj_w, nullptr);
    const std::vector<float> pos2d = build_2d_sinusoidal_pos_embed(out_h, out_w, v.out_d);
    for (size_t i = 0; i < projected.size(); ++i) projected[i] += pos2d[i];
    layer_norm_rows(projected, n_tokens, *w.conn_ln_mid_w, *w.conn_ln_mid_b, 1e-5f);
    for (float& val : projected) val = gelu_exact(val);
    result.image_features = linear_rows(projected, n_tokens, *w.conn_mlp_fc2_w, nullptr);
    layer_norm_rows(result.image_features, n_tokens, *w.conn_ln_out_w, *w.conn_ln_out_b, 1e-5f);

    result.deepstack.reserve(ds_taps.size());
    for (size_t k = 0; k < ds_taps.size(); ++k) {
        const auto& m = path.deepstack_mergers[k];
        std::vector<float> ds = pixel_shuffle(ds_taps[k], cd.gh, cd.gw, v.d, cd.scale);
        layer_norm_rows(ds, n_tokens, *m.ln_w, *m.ln_b, 1e-5f);
        std::vector<float> h1 = linear_rows(ds, n_tokens, *m.fc1_w, m.fc1_b);
        for (float& val : h1) val = gelu_exact(val);
        result.deepstack.push_back(linear_rows(h1, n_tokens, *m.fc2_w, m.fc2_b));
    }
}

void validate_tile_input(const GraniteDoclingVisionWeights& w, const GraniteDoclingVisionHparams& v,
                         const VisionTileInput& in, uint32_t& gh, uint32_t& gw, uint32_t& scale) {
    if (!in.pixels || in.height == 0 || in.width == 0) throw std::invalid_argument("GraniteDocling: empty tile input");
    if (in.height % v.patch_size != 0 || in.width % v.patch_size != 0)
        throw std::invalid_argument("GraniteDocling: tile dimensions must be multiples of patch_size");
    if (in.fine && !w.has_fine) throw std::invalid_argument("GraniteDocling: fine connector route not available");
    gh = in.height / v.patch_size;
    gw = in.width / v.patch_size;
    scale = v.route_scale(in.fine);
    if (gh % scale != 0 || gw % scale != 0)
        throw std::invalid_argument("GraniteDocling: tile patch grid not divisible by connector scale_factor");
}

}  // namespace

GraniteDoclingVisionWeights bind_vision_weights(Binder& b, const GraniteDoclingVisionHparams& v) {
    b.check(v.n_layer <= b.gguf().tensors().size(), "vision block_count exceeds tensor count");
    GraniteDoclingVisionWeights w{};
    w.patch_embd_w = b.need("v.patch_embd.weight", {v.patch_size, v.patch_size, v.num_channels, v.d});
    w.patch_embd_b = b.need("v.patch_embd.bias", {v.d});
    w.pos_embd_w = b.need("v.position_embd.weight", {v.d, v.num_patches()});
    for (uint32_t l = 0; l < v.n_layer; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        GraniteDoclingVisionLayer L{};
        L.ln1_w = b.need(p + "ln1.weight", {v.d});
        L.ln1_b = b.need(p + "ln1.bias", {v.d});
        L.attn_q_w = b.need(p + "attn_q.weight", {v.d, v.d});
        L.attn_q_b = b.need(p + "attn_q.bias", {v.d});
        L.attn_k_w = b.need(p + "attn_k.weight", {v.d, v.d});
        L.attn_k_b = b.need(p + "attn_k.bias", {v.d});
        L.attn_v_w = b.need(p + "attn_v.weight", {v.d, v.d});
        L.attn_v_b = b.need(p + "attn_v.bias", {v.d});
        L.attn_out_w = b.need(p + "attn_out.weight", {v.d, v.d});
        L.attn_out_b = b.need(p + "attn_out.bias", {v.d});
        L.ln2_w = b.need(p + "ln2.weight", {v.d});
        L.ln2_b = b.need(p + "ln2.bias", {v.d});
        L.ffn_up_w = b.need(p + "ffn_up.weight", {v.d, v.d_ff});
        L.ffn_up_b = b.need(p + "ffn_up.bias", {v.d_ff});
        L.ffn_down_w = b.need(p + "ffn_down.weight", {v.d_ff, v.d});
        L.ffn_down_b = b.need(p + "ffn_down.bias", {v.d});
        w.layers.push_back(L);
    }
    w.post_ln_w = b.need("v.post_ln.weight", {v.d});
    w.post_ln_b = b.need("v.post_ln.bias", {v.d});
    w.conn_ln_in_w = b.need("v.conn.ln_in.weight", {v.d});
    w.conn_ln_in_b = b.need("v.conn.ln_in.bias", {v.d});
    w.conn_ln_mid_w = b.need("v.conn.ln_mid.weight", {v.out_d});
    w.conn_ln_mid_b = b.need("v.conn.ln_mid.bias", {v.out_d});
    w.conn_mlp_fc2_w = b.need("v.conn.mlp_fc2.weight", {v.out_d, v.out_d});
    w.conn_ln_out_w = b.need("v.conn.ln_out.weight", {v.out_d});
    w.conn_ln_out_b = b.need("v.conn.ln_out.bias", {v.out_d});
    w.coarse = bind_connector_path(b, "v.conn.coarse.", v, v.scale_factor);
    if (v.use_fine_route) {
        w.has_fine = true;
        w.fine = bind_connector_path(b, "v.conn.fine.", v, v.scale_factor / 2);
    }
    if (v.density_router_d > 0) {
        w.has_router = true;
        w.router.att_w = b.need("v.router.att.weight", {v.d, 1});
        w.router.att_b = b.need("v.router.att.bias", {1});
        w.router.norm_w = b.need("v.router.norm.weight", {v.d});
        w.router.norm_b = b.need("v.router.norm.bias", {v.d});
        w.router.fc1_w = b.need("v.router.fc1.weight", {v.d, v.density_router_d});
        w.router.fc1_b = b.need("v.router.fc1.bias", {v.density_router_d});
        w.router.fc2_w = b.need("v.router.fc2.weight", {v.density_router_d, 1});
        w.router.fc2_b = b.need("v.router.fc2.bias", {1});
    }
    return w;
}

uint64_t vision_weight_bytes(const GraniteDoclingVisionWeights& w) {
    if (!w.patch_embd_w) return 0;
    uint64_t total = w.patch_embd_w->bytes + w.patch_embd_b->bytes + w.pos_embd_w->bytes + w.post_ln_w->bytes +
                     w.post_ln_b->bytes + w.conn_ln_in_w->bytes + w.conn_ln_in_b->bytes + w.conn_ln_mid_w->bytes +
                     w.conn_ln_mid_b->bytes + w.conn_mlp_fc2_w->bytes + w.conn_ln_out_w->bytes + w.conn_ln_out_b->bytes;
    for (const auto& L : w.layers) {
        total += L.ln1_w->bytes + L.ln1_b->bytes + L.attn_q_w->bytes + L.attn_q_b->bytes + L.attn_k_w->bytes +
                 L.attn_k_b->bytes + L.attn_v_w->bytes + L.attn_v_b->bytes + L.attn_out_w->bytes + L.attn_out_b->bytes +
                 L.ln2_w->bytes + L.ln2_b->bytes + L.ffn_up_w->bytes + L.ffn_up_b->bytes + L.ffn_down_w->bytes +
                 L.ffn_down_b->bytes;
    }
    total += connector_path_bytes(w.coarse);
    if (w.has_fine) total += connector_path_bytes(w.fine);
    if (w.has_router) {
        total += w.router.att_w->bytes + w.router.att_b->bytes + w.router.norm_w->bytes + w.router.norm_b->bytes +
                 w.router.fc1_w->bytes + w.router.fc1_b->bytes + w.router.fc2_w->bytes + w.router.fc2_b->bytes;
    }
    return total;
}

std::vector<float> normalize_rgb_tile(const uint8_t* rgb, uint32_t height, uint32_t width) {
    if (!rgb || height == 0 || width == 0) throw std::invalid_argument("GraniteDocling: empty image tile");
    const size_t plane = static_cast<size_t>(height) * width;
    std::vector<float> out(plane * 3, 0.0f);
    constexpr float kScale = 1.0f / 255.0f;
    for (size_t i = 0; i < plane; ++i) {
        for (size_t c = 0; c < 3; ++c) {
            const float px = static_cast<float>(rgb[i * 3 + c]) * kScale;
            out[c * plane + i] = (px - kClipMean[c]) / kClipStd[c];
        }
    }
    return out;
}

std::vector<float> build_2d_sinusoidal_pos_embed(uint32_t grid_h, uint32_t grid_w, uint32_t embed_dim) {
    if (embed_dim == 0 || embed_dim % 4 != 0)
        throw std::invalid_argument("GraniteDocling: 2D sinusoidal embed_dim must be a positive multiple of 4");
    const uint32_t pos_dim = embed_dim / 4;
    std::vector<double> omega(pos_dim, 0.0);
    for (uint32_t k = 0; k < pos_dim; ++k)
        omega[k] = 1.0 / std::pow(10000.0, static_cast<double>(k) / static_cast<double>(pos_dim));
    // Upstream GraniteDoclingPositionEmbedding rolls [sin_h|cos_h|sin_w|cos_w] by embed_dim/2 ->
    // [sin_w|cos_w|sin_h|cos_h]
    std::vector<float> out(static_cast<size_t>(grid_h) * grid_w * embed_dim, 0.0f);
    for (uint32_t h = 0; h < grid_h; ++h) {
        for (uint32_t w = 0; w < grid_w; ++w) {
            float* dst = &out[(static_cast<size_t>(h) * grid_w + w) * embed_dim];
            for (uint32_t k = 0; k < pos_dim; ++k) {
                const double aw = static_cast<double>(w) * omega[k];
                const double ah = static_cast<double>(h) * omega[k];
                dst[k] = static_cast<float>(std::sin(aw));
                dst[pos_dim + k] = static_cast<float>(std::cos(aw));
                dst[2 * pos_dim + k] = static_cast<float>(std::sin(ah));
                dst[3 * pos_dim + k] = static_cast<float>(std::cos(ah));
            }
        }
    }
    return out;
}

std::vector<float> interpolate_pos_2d(const std::vector<float>& table, uint32_t src_side, uint32_t dst_h,
                                      uint32_t dst_w, uint32_t d) {
    if (src_side == 0 || src_side > GraniteDoclingVisionHparams::kMaxGridSide || dst_h == 0 || dst_w == 0 || d == 0)
        throw std::runtime_error("GraniteDocling: invalid position embedding interpolation grid");
    const uint64_t expected = static_cast<uint64_t>(src_side) * src_side * d;
    if (expected > std::numeric_limits<size_t>::max() || table.size() != static_cast<size_t>(expected))
        throw std::runtime_error("GraniteDocling: position embedding table size mismatch");
    if (dst_h == src_side && dst_w == src_side) return table;
    const uint64_t out_patches = static_cast<uint64_t>(dst_h) * dst_w;
    if (out_patches > std::numeric_limits<size_t>::max() / d)
        throw std::runtime_error("GraniteDocling: interpolated position embedding size overflow");
    std::vector<float> out(static_cast<size_t>(out_patches) * d, 0.0f);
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

std::vector<float> pixel_shuffle(const std::vector<float>& x, uint32_t grid_h, uint32_t grid_w, uint32_t d,
                                 uint32_t scale) {
    if (scale == 0 || grid_h % scale != 0 || grid_w % scale != 0)
        throw std::invalid_argument("GraniteDocling: vision grid not divisible by pixel_shuffle scale");
    const uint64_t grid_n = static_cast<uint64_t>(grid_h) * grid_w;
    if (d > 0 && grid_n > std::numeric_limits<size_t>::max() / d)
        throw std::overflow_error("GraniteDocling: pixel_shuffle input size overflow");
    if (x.size() != static_cast<size_t>(grid_n) * d)
        throw std::invalid_argument("GraniteDocling: pixel_shuffle input size mismatch");
    const uint32_t out_h = grid_h / scale;
    const uint32_t out_w = grid_w / scale;
    const uint64_t scale_sq = static_cast<uint64_t>(scale) * scale;
    if (d > 0 && scale_sq > std::numeric_limits<size_t>::max() / d)
        throw std::overflow_error("GraniteDocling: pixel_shuffle output dimension overflow");
    const size_t out_d = static_cast<size_t>(scale_sq) * d;
    std::vector<float> out(static_cast<size_t>(out_h) * out_w * out_d, 0.0f);
    for (uint32_t by = 0; by < out_h; ++by) {
        for (uint32_t bx = 0; bx < out_w; ++bx) {
            float* dst = &out[(static_cast<size_t>(by) * out_w + bx) * out_d];
            for (uint32_t dy = 0; dy < scale; ++dy) {
                for (uint32_t dx = 0; dx < scale; ++dx) {
                    const size_t src_tok = static_cast<size_t>(by * scale + dy) * grid_w + (bx * scale + dx);
                    const size_t dst_off = (static_cast<size_t>(dy) * scale + dx) * d;
                    std::copy_n(&x[src_tok * d], d, dst + dst_off);
                }
            }
        }
    }
    return out;
}

GraniteDoclingVisionOutput encode_vision_tile(const GraniteDoclingVisionWeights& w,
                                              const GraniteDoclingVisionHparams& v, const VisionTileInput& in) {
    uint32_t gh = 0, gw = 0, scale = 0;
    validate_tile_input(w, v, in, gh, gw, scale);
    const uint32_t n_patches = gh * gw;
    std::vector<float> hidden = patch_embed(w, v, in);
    std::vector<std::vector<float>> ds_taps;
    ds_taps.reserve(v.deepstack_indexes.size());
    for (uint32_t l = 0; l < v.n_layer; ++l) {
        run_encoder_layer(hidden, n_patches, w.layers[l], v);
        if (std::find(v.deepstack_indexes.begin(), v.deepstack_indexes.end(), l) != v.deepstack_indexes.end())
            ds_taps.push_back(hidden);
    }
    layer_norm_rows(hidden, n_patches, *w.post_ln_w, *w.post_ln_b, v.layer_norm_eps);

    GraniteDoclingVisionOutput result{};
    if (w.has_router) {
        result.has_router_logit = true;
        result.router_logit = run_density_router(hidden, n_patches, v.d, w.router);
        const float prob = 1.0f / (1.0f + std::exp(-result.router_logit));
        result.prefer_fine = prob >= v.density_router_thr;
    }
    run_connector(w, v, hidden, ds_taps, {gh, gw, scale, in.fine}, result);
    return result;
}

}  // namespace tona
