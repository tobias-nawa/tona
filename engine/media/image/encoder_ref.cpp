// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/image/encoder_ref.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "cpu/team_pool.h"

namespace tona::vision {

namespace {

float bf16_to_f32(uint16_t v) {
    const uint32_t u = uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h >> 15) << 31, exp = (h >> 10) & 0x1f, man = h & 0x3ff;
    uint32_t u;
    if (exp == 0) {
        if (man == 0) {
            u = sign;
        } else {  // subnormal: normalise
            int e = -1;
            uint32_t m = man;
            do e++, m <<= 1;
            while (!(m & 0x400));
            u = sign | uint32_t(127 - 15 - e) << 23 | (m & 0x3ff) << 13;
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | man << 13;
    } else {
        u = sign | (exp + 127 - 15) << 23 | man << 13;
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Weights of one linear layer: w is row-major [out][in]
struct Dense {
    const std::vector<float>& w;
    const std::vector<float>& b;
    int in, out;
};

// y[n][o] = sum_i x[n][i] * w[o][i] + b[o]
void linear(const std::vector<float>& x, int n, const Dense& l, std::vector<float>& y) {
    const int in = l.in, out = l.out;
    const std::vector<float>&w = l.w, &b = l.b;
    y.assign(size_t(n) * out, 0.0f);
    cpu::parallel_for(n, [&](int64_t r) {
        const float* xr = &x[size_t(r) * in];
        for (int o = 0; o < out; o++) {
            const float* wr = &w[size_t(o) * in];
            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            int i = 0;
            for (; i + 8 <= in; i += 8)
                for (int k = 0; k < 8; k++) acc[k] += xr[i + k] * wr[i + k];
            float s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
            for (; i < in; i++) s += xr[i] * wr[i];
            y[size_t(r) * out + o] = s + b[size_t(o)];
        }
    });
}

void layer_norm(std::vector<float>& x, int n, int d, const std::vector<float>& w, const std::vector<float>& b,
                float eps) {
    cpu::parallel_for(n, [&](int64_t r) {
        float* p = &x[size_t(r) * d];
        double mean = 0;
        for (int i = 0; i < d; i++) mean += p[i];
        mean /= d;
        double var = 0;
        for (int i = 0; i < d; i++) var += (p[i] - mean) * (p[i] - mean);
        const float inv = 1.0f / std::sqrt(float(var / d) + eps);
        for (int i = 0; i < d; i++) p[i] = (p[i] - float(mean)) * inv * w[size_t(i)] + b[size_t(i)];
    });
}

// ggml_gelu: the tanh approximation
float gelu(float x) { return 0.5f * x * (1.0f + std::tanh(0.79788456080286535588f * x * (1.0f + 0.044715f * x * x))); }

// 2D rotary embedding of the vision tower: head size D, the first D/2 rotation angles follow the row, the others the
// column; element i pairs with i + D/2. theta runs as repeated products like ggml, so the angles match it bit for bit.
struct RopeView {
    int heads, D;            // heads and head size
    int row_stride, offset;  // floats per row of qkv, first float of the part (Q at 0, K at E)
};

void rope(std::vector<float>& qk, int n, const RopeView& v, const std::vector<PatchPos>& pos) {
    const int heads = v.heads, D = v.D, row_stride = v.row_stride, offset = v.offset;
    const int half = D / 2, quarter = D / 4;
    const float scale = std::pow(10000.0f, -2.0f / float(half));
    cpu::parallel_for(n, [&](int64_t r) {
        std::vector<float> c(size_t(half), 0.0f);
        std::vector<float> s(size_t(half), 0.0f);
        float ty = float(pos[size_t(r)].y), tx = float(pos[size_t(r)].x);
        for (int i = 0; i < half; i++) {
            if (i == quarter) tx = float(pos[size_t(r)].x), ty = float(pos[size_t(r)].y);
            const float theta = i < quarter ? ty : tx;
            c[size_t(i)] = std::cos(theta), s[size_t(i)] = std::sin(theta);
            ty *= scale, tx *= scale;
        }
        for (int h = 0; h < heads; h++) {
            float* p = &qk[size_t(r) * row_stride + offset + size_t(h) * D];
            for (int i = 0; i < half; i++) {
                const float x0 = p[i], x1 = p[i + half];
                p[i] = x0 * c[size_t(i)] - x1 * s[size_t(i)];
                p[i + half] = x0 * s[size_t(i)] + x1 * c[size_t(i)];
            }
        }
    });
}

void attention(const std::vector<float>& qkv, int n, int E, int heads, std::vector<float>& out) {
    const int D = E / heads;
    const float scale = 1.0f / std::sqrt(float(D));
    out.assign(size_t(n) * E, 0.0f);
    const int64_t total = static_cast<int64_t>(heads) * n;
    if (total <= 0) return;
    const int nt = static_cast<int>(std::min<int64_t>(cpu::default_threads(), total));
    cpu::TeamPool::instance().run(nt, [&](cpu::Team& team) {
        std::vector<float> sc(static_cast<size_t>(n), 0.0f);
        team.blocks(total, [&](int64_t idx) {
            const int h = static_cast<int>(idx / n), i = static_cast<int>(idx % n);
            const float* q = &qkv[size_t(i) * 3 * E + size_t(h) * D];
            float mx = -INFINITY;
            for (int j = 0; j < n; j++) {
                const float* k = &qkv[size_t(j) * 3 * E + E + size_t(h) * D];
                float a = 0;
                for (int d = 0; d < D; d++) a += q[d] * k[d];
                sc[size_t(j)] = a * scale;
                mx = std::max(mx, sc[size_t(j)]);
            }
            float sum = 0;
            for (int j = 0; j < n; j++) sum += (sc[size_t(j)] = std::exp(sc[size_t(j)] - mx));
            float* o = &out[size_t(i) * E + size_t(h) * D];
            for (int j = 0; j < n; j++) {
                const float w = sc[size_t(j)] / sum;
                const float* v = &qkv[size_t(j) * 3 * E + 2 * size_t(E) + size_t(h) * D];
                for (int d = 0; d < D; d++) o[d] += w * v[d];
            }
        });
    });
}

struct LayerWeights {
    std::vector<float> ln1_w, ln1_b, qkv_w, qkv_b, out_w, out_b, ln2_w, ln2_b, up_w, up_b, down_w, down_b;
};

LayerWeights load_layer(const TowerLayer& l) {
    return {tensor_f32(*l.ln1_w), tensor_f32(*l.ln1_b), tensor_f32(*l.qkv_w),  tensor_f32(*l.qkv_b),
            tensor_f32(*l.out_w), tensor_f32(*l.out_b), tensor_f32(*l.ln2_w),  tensor_f32(*l.ln2_b),
            tensor_f32(*l.up_w),  tensor_f32(*l.up_b),  tensor_f32(*l.down_w), tensor_f32(*l.down_b)};
}

void block(std::vector<float>& x, int n, const TowerDims& d, const LayerWeights& w, const std::vector<PatchPos>& pos) {
    const int E = d.n_embd;
    std::vector<float> h = x, qkv, att, proj, up, down;
    layer_norm(h, n, E, w.ln1_w, w.ln1_b, d.eps);
    linear(h, n, {w.qkv_w, w.qkv_b, E, 3 * E}, qkv);
    rope(qkv, n, {d.n_head, d.head_dim(), 3 * E, 0}, pos);  // Q
    rope(qkv, n, {d.n_head, d.head_dim(), 3 * E, E}, pos);  // K
    attention(qkv, n, E, d.n_head, att);
    linear(att, n, {w.out_w, w.out_b, E, E}, proj);
    for (size_t i = 0; i < x.size(); i++) x[i] += proj[i];
    h = x;
    layer_norm(h, n, E, w.ln2_w, w.ln2_b, d.eps);
    linear(h, n, {w.up_w, w.up_b, E, d.n_ff}, up);
    for (float& v : up) v = gelu(v);
    linear(up, n, {w.down_w, w.down_b, d.n_ff, E}, down);
    for (size_t i = 0; i < x.size(); i++) x[i] += down[i];
}

float patch_dot(const float* w_e, const std::vector<float>& img, size_t plane, int img_w, int P, PatchPos loc) {
    float acc = 0;
    for (int c = 0; c < 3; c++)
        for (int ky = 0; ky < P; ky++)
            for (int kx = 0; kx < P; kx++)
                acc += w_e[(size_t(c) * P + ky) * P + kx] *
                       img[c * plane + size_t(loc.y * P + ky) * img_w + size_t(loc.x * P + kx)];
    return acc;
}

}  // namespace

std::vector<float> tensor_f32(const TensorInfo& t) {
    const size_t n = size_t(t.elements());
    std::vector<float> out(n);
    if (t.type == 0) {
        std::memcpy(out.data(), t.data, n * 4);
    } else if (t.type == 1 || t.type == 30) {
        std::vector<uint16_t> raw(n);
        std::memcpy(raw.data(), t.data, n * 2);
        for (size_t i = 0; i < n; i++) out[i] = t.type == 30 ? bf16_to_f32(raw[i]) : f16_to_f32(raw[i]);
    } else if (t.type == 8) {
        if (t.dims.empty() || t.dims[0] % 32 != 0 || n % 32 != 0)
            throw std::runtime_error("Q8_0 tensor " + t.name + " has width not divisible by 32");
        for (size_t b = 0; b < n / 32; b++) {
            const uint8_t* blk = t.data + b * 34;
            uint16_t dh = 0;
            std::memcpy(&dh, blk, 2);
            const float d = f16_to_f32(dh);
            for (size_t j = 0; j < 32; j++) out[b * 32 + j] = d * float(static_cast<int8_t>(blk[2 + j]));
        }
    } else {
        throw std::runtime_error("tensor " + t.name + " is not F32, F16, BF16 or Q8_0");
    }
    return out;
}

std::vector<float> position_rows(const Mmproj& tower, const Plan& plan) {
    const TowerDims& d = tower.dims();
    const std::vector<float> table = tensor_f32(*tower.pos);  // [side * side][E], row y * side + x
    const int side = d.pos_grid, E = d.n_embd, W = plan.grid_w, H = plan.grid_h;
    std::vector<float> out(size_t(W) * H * E);
    auto src = [&](int y, int x, int e) { return table[(size_t(y) * side + x) * E + e]; };
    const auto pos = patch_positions(plan);
    for (size_t p = 0; p < pos.size(); p++) {
        // align_corners: the corners of the source and target grid coincide
        const float fy = H > 1 ? float(pos[p].y) * float(side - 1) / float(H - 1) : 0.0f;
        const float fx = W > 1 ? float(pos[p].x) * float(side - 1) / float(W - 1) : 0.0f;
        const int y0 = std::min(int(fy), side - 1), x0 = std::min(int(fx), side - 1);
        const int y1 = std::min(y0 + 1, side - 1), x1 = std::min(x0 + 1, side - 1);
        const float wy = fy - float(y0), wx = fx - float(x0);
        for (int e = 0; e < E; e++)
            out[p * E + e] = (src(y0, x0, e) * (1 - wx) + src(y0, x1, e) * wx) * (1 - wy) +
                             (src(y1, x0, e) * (1 - wx) + src(y1, x1, e) * wx) * wy;
    }
    return out;
}

std::vector<float> embed_patches(const Mmproj& tower, const Image& resized, const Plan& plan) {
    const TowerDims& d = tower.dims();
    if (resized.w != plan.px_w || resized.h != plan.px_h) throw std::invalid_argument("image does not match its plan");
    const int E = d.n_embd, P = d.patch;
    const std::vector<float> img = normalize_planar(resized, d);
    // A still image feeds both temporal slices of the patch kernel with the same pixels: one kernel, the sum
    std::vector<float> w = tensor_f32(*tower.patch0);
    const std::vector<float> w1 = tensor_f32(*tower.patch1);
    for (size_t i = 0; i < w.size(); i++) w[i] += w1[i];
    const std::vector<float> bias = tensor_f32(*tower.patch_b), pos = position_rows(tower, plan);
    const auto order = patch_positions(plan);
    const size_t plane = size_t(resized.w) * resized.h;
    const size_t kernel_elems = size_t(3) * P * P;
    std::vector<float> out(order.size() * E);
    cpu::parallel_for(static_cast<int64_t>(order.size()), [&](int64_t p) {
        const PatchPos loc = order[size_t(p)];
        for (int e = 0; e < E; e++) {
            const float acc = patch_dot(&w[size_t(e) * kernel_elems], img, plane, resized.w, P, loc);
            out[size_t(p) * E + e] = acc + bias[size_t(e)] + pos[size_t(p) * E + e];
        }
    });
    return out;
}

std::vector<float> encode_ref(const Mmproj& tower, const Image& resized, const Plan& plan) {
    const TowerDims& d = tower.dims();
    const int n = plan.grid_w * plan.grid_h, E = d.n_embd;
    std::vector<float> x = embed_patches(tower, resized, plan);
    const auto pos = patch_positions(plan);
    for (const TowerLayer& l : tower.layers()) block(x, n, d, load_layer(l), pos);
    layer_norm(x, n, E, tensor_f32(*tower.post_ln_w), tensor_f32(*tower.post_ln_b), d.eps);
    // Merge: 4 neighbouring patches (consecutive rows in merge order) become one row of 4 * E, then the 2-layer MLP
    std::vector<float> h1, y;
    const auto w0 = tensor_f32(*tower.mm0_w), b0 = tensor_f32(*tower.mm0_b);
    const auto w2 = tensor_f32(*tower.mm2_w), b2 = tensor_f32(*tower.mm2_b);
    linear(x, n / 4, {w0, b0, 4 * E, 4 * E}, h1);
    for (float& v : h1) v = gelu(v);
    linear(h1, n / 4, {w2, b2, 4 * E, d.proj_dim}, y);
    return y;
}

}  // namespace tona::vision
