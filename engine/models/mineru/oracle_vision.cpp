// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/mineru/oracle_vision.h"

#include <algorithm>
#include <atomic>
#include <cmath>

#include "cpu/ops/attn.h"
#include "cpu/team_pool.h"
#include "gguf/quant.h"
#include "models/mineru/oracle_ops.h"

namespace tona::mineru::ref {

std::vector<float> vision_rope_angles(int grid_h, int grid_w, int merge, int head_dim, float base) {
    const int pairs = head_dim / 2, per_axis = pairs / 2;
    std::vector<float> inv(per_axis);
    for (int j = 0; j < per_axis; ++j) {
        inv[j] = 1.0f / std::pow(base, static_cast<float>(2 * j) / static_cast<float>(pairs));
    }
    std::vector<float> ang(static_cast<size_t>(grid_h) * grid_w * pairs);
    size_t p = 0;
    for (int by = 0; by < grid_h / merge; ++by) {
        for (int bx = 0; bx < grid_w / merge; ++bx) {
            for (int i = 0; i < merge * merge; ++i, ++p) {
                const float row = static_cast<float>(by * merge + i / merge);
                const float col = static_cast<float>(bx * merge + i % merge);
                for (int j = 0; j < per_axis; ++j) {
                    ang[p * pairs + j] = row * inv[j];
                    ang[p * pairs + per_axis + j] = col * inv[j];
                }
            }
        }
    }
    return ang;
}

namespace {

// Turns pair (i, i + head_dim / 2) of every head of x [n, heads * head_dim] by its angle (rotate_half form).
void apply_rotary(float* x, int64_t n, int heads, int head_dim, const std::vector<float>& ang) {
    const int pairs = head_dim / 2;
    for (int64_t p = 0; p < n; ++p) {
        for (int h = 0; h < heads; ++h) {
            float* v = x + (p * heads + h) * head_dim;
            for (int i = 0; i < pairs; ++i) {
                const float c = std::cos(ang[p * pairs + i]), s = std::sin(ang[p * pairs + i]);
                const float a = v[i], b = v[i + pairs];
                v[i] = a * c - b * s;
                v[i + pairs] = b * c + a * s;
            }
        }
    }
}

// Patch embedding: the two frame kernels applied to the two copies of the frame, summed.
std::vector<float> patch_embed(const PreparedImage& img, const VisionHparams& hp, const VisionWeights& w, int threads,
                               const Kernels& kn) {
    const int64_t n = static_cast<int64_t>(img.grid_h) * img.grid_w;
    const int64_t per_frame = 3LL * hp.patch * hp.patch, row = per_frame * hp.temporal;
    std::vector<float> out(static_cast<size_t>(n * hp.n_embd)), part(out.size()),
        frame(static_cast<size_t>(n * per_frame));
    for (int t = 0; t < hp.temporal; ++t) {
        for (int64_t p = 0; p < n; ++p) {
            for (int c = 0; c < 3; ++c) {
                const float* src =
                    img.pixels.data() + p * row + (static_cast<int64_t>(c) * hp.temporal + t) * hp.patch * hp.patch;
                std::copy_n(src, hp.patch * hp.patch,
                            frame.data() + p * per_frame + static_cast<int64_t>(c) * hp.patch * hp.patch);
            }
        }
        kn.linear(frame.data(), n, *w.patch_embd[t], nullptr, t == 0 ? out.data() : part.data(), threads);
        if (t > 0) {
            for (size_t i = 0; i < out.size(); ++i) out[i] += part[i];
        }
    }
    return out;
}

// Full attention of one head set: q, k, v are [n, heads * head_dim]
struct Qkv {
    const float *q, *k, *v;
};

void attention(const Qkv& qkv, int64_t n, const VisionHparams& hp, int threads, float* out) {
    const float *q = qkv.q, *k = qkv.k, *v = qkv.v;
    const int64_t d = hp.n_embd, hd = hp.head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    cpu::parallel_for(
        n * hp.n_head,
        [&](int64_t idx) {
            thread_local std::vector<float> sc;
            const int64_t i = idx / hp.n_head, h = idx % hp.n_head;
            sc.resize(static_cast<size_t>(n));
            const float* qi = q + i * d + h * hd;
            float mx = -INFINITY;
            for (int64_t j = 0; j < n; ++j) {
                const float* kj = k + j * d + h * hd;
                float s = 0.0f;
                for (int64_t c = 0; c < hd; ++c) s += qi[c] * kj[c];
                sc[j] = s * scale;
                mx = std::max(mx, sc[j]);
            }
            float sum = 0.0f;
            for (int64_t j = 0; j < n; ++j) sum += (sc[j] = std::exp(sc[j] - mx));
            float* o = out + i * d + h * hd;
            std::fill_n(o, hd, 0.0f);
            for (int64_t j = 0; j < n; ++j) {
                const float wgt = sc[j] / sum;
                const float* vj = v + j * d + h * hd;
                for (int64_t c = 0; c < hd; ++c) o[c] += wgt * vj[c];
            }
        },
        threads);
}

struct Scratch {
    std::vector<float> norm, q, k, v, att, proj, ffn;
};

struct BlockContext {
    int64_t n;
    const VisionHparams& hp;
    const std::vector<float>& ang;
    int threads;
    const Kernels& kn;
};

void block(std::vector<float>& x, const VisionLayerWeights& l, const BlockContext& c, Scratch& s) {
    const int64_t n = c.n, d = c.hp.n_embd, ff = c.hp.n_ff;
    const VisionHparams& hp = c.hp;
    const std::vector<float>& ang = c.ang;
    const int threads = c.threads;
    const Kernels& kn = c.kn;
    s.norm.resize(static_cast<size_t>(n * d));
    s.q.resize(s.norm.size());
    s.k.resize(s.norm.size());
    s.v.resize(s.norm.size());
    s.att.resize(s.norm.size());
    s.proj.resize(s.norm.size());
    s.ffn.resize(static_cast<size_t>(n * ff));
    layer_norm(x.data(), n, d, {l.ln1_w, l.ln1_b, hp.ln_eps}, s.norm.data());
    kn.linear(s.norm.data(), n, *l.q, l.q_b, s.q.data(), threads);
    kn.linear(s.norm.data(), n, *l.k, l.k_b, s.k.data(), threads);
    kn.linear(s.norm.data(), n, *l.v, l.v_b, s.v.data(), threads);
    apply_rotary(s.q.data(), n, hp.n_head, hp.head_dim, ang);
    apply_rotary(s.k.data(), n, hp.n_head, hp.head_dim, ang);
    if (kn.simd_attention) {
        cpu::ops::SdpaArgs a;
        a.q = s.q.data();
        a.k = s.k.data();
        a.v = s.v.data();
        a.out = s.att.data();
        a.t_q = a.t_kv = static_cast<int>(n);
        a.n_heads = a.n_kv_heads = hp.n_head;
        a.head_dim = hp.head_dim;
        a.n_threads = threads;
        cpu::ops::sdpa_bidirectional(a);
    } else {
        attention({s.q.data(), s.k.data(), s.v.data()}, n, hp, threads, s.att.data());
    }
    kn.linear(s.att.data(), n, *l.out, l.out_b, s.proj.data(), threads);
    for (size_t i = 0; i < x.size(); ++i) x[i] += s.proj[i];
    layer_norm(x.data(), n, d, {l.ln2_w, l.ln2_b, hp.ln_eps}, s.norm.data());
    kn.linear(s.norm.data(), n, *l.up, l.up_b, s.ffn.data(), threads);
    for (float& f : s.ffn) f = quick_gelu(f);
    kn.linear(s.ffn.data(), n, *l.down, l.down_b, s.proj.data(), threads);
    for (size_t i = 0; i < x.size(); ++i) x[i] += s.proj[i];
}

std::vector<float> merger(const std::vector<float>& x, int64_t n, const VisionHparams& hp, const VisionWeights& w,
                          const BlockContext& c) {
    const int threads = c.threads;
    const Kernels& kn = c.kn;
    const int64_t d = hp.n_embd, merged = d * hp.merge * hp.merge, rows = n / (hp.merge * hp.merge);
    std::vector<float> normed(x.size()), hid(static_cast<size_t>(rows * merged)),
        out(static_cast<size_t>(rows * hp.proj_dim));
    layer_norm(x.data(), n, d, {w.post_ln_w, w.post_ln_b, hp.ln_eps}, normed.data());
    // four consecutive patches of the merge order are one row of the merger input: the view(-1, 4 * d) of the reference
    kn.linear(normed.data(), rows, *w.mm0_w, w.mm0_b, hid.data(), threads);
    for (float& f : hid) f = gelu_erf(f);
    kn.linear(hid.data(), rows, *w.mm2_w, w.mm2_b, out.data(), threads);
    return out;
}

}  // namespace

std::vector<float> encode_image(const PreparedImage& img, const VisionHparams& hp, const VisionWeights& w, int threads,
                                const std::atomic<bool>* cancel, const Kernels& kernels) {
    const int64_t n = static_cast<int64_t>(img.grid_h) * img.grid_w;
    std::vector<float> x = patch_embed(img, hp, w, threads, kernels);
    const std::vector<float> ang = vision_rope_angles(img.grid_h, img.grid_w, hp.merge, hp.head_dim, hp.rope_base);
    Scratch scratch;
    const BlockContext ctx{n, hp, ang, threads, kernels};
    for (const VisionLayerWeights& l : w.layers) {
        if (cancel && cancel->load(std::memory_order_relaxed)) return {};
        block(x, l, ctx, scratch);
    }
    return merger(x, n, hp, w, ctx);
}

}  // namespace tona::mineru::ref
