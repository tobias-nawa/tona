// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host unit tests for HIP vision tiled online-softmax attention (#1206):
//   1. Constant static LDS footprint (<= 4096 B << 64 KiB hardware limit) and zero dynamic LDS for any n
//   2. Patch grid and head dimension validation
//   3. Numerical equivalence against exact full-sequence softmax across tile boundaries up to n = 16384
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "backends/hip/vision/attn_tile.h"

namespace {

using namespace tona::vision::dev;

int fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        fails++;
    }
}

uint32_t next_u32(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

float rand_f32(uint32_t& state, float lo, float hi) {
    const float u = float(next_u32(state) & 0xFFFFFFu) / float(0x1000000u);
    return lo + (hi - lo) * u;
}

// Exact full-sequence softmax reference computed in double precision for query i and head h.
std::vector<float> ref_attention_row(const AttnArgs& a, int i, int h) {
    const size_t qkv_stride = size_t(3) * size_t(a.E);
    const float* q = a.qkv + size_t(i) * qkv_stride + size_t(h) * size_t(a.D);
    const float* k_base = a.qkv + size_t(a.E) + size_t(h) * size_t(a.D);
    const float* v_base = a.qkv + size_t(2) * size_t(a.E) + size_t(h) * size_t(a.D);
    const double scale = 1.0 / std::sqrt(double(a.D));

    std::vector<double> scores(size_t(a.n), 0.0);
    double mx = -INFINITY;
    for (int j = 0; j < a.n; j++) {
        const float* k = k_base + size_t(j) * qkv_stride;
        double s = 0.0;
        for (int d = 0; d < a.D; d++) s += double(q[d]) * double(k[d]);
        scores[size_t(j)] = s * scale;
        mx = std::max(mx, scores[size_t(j)]);
    }
    double sum = 0.0;
    for (int j = 0; j < a.n; j++) {
        scores[size_t(j)] = std::exp(scores[size_t(j)] - mx);
        sum += scores[size_t(j)];
    }
    std::vector<float> out(size_t(a.D), 0.0f);
    for (int d = 0; d < a.D; d++) {
        double acc = 0.0;
        for (int j = 0; j < a.n; j++) {
            const float v = v_base[size_t(j) * qkv_stride + size_t(d)];
            acc += (scores[size_t(j)] / sum) * double(v);
        }
        out[size_t(d)] = float(acc);
    }
    return out;
}

void test_lds_and_validation() {
    check(attn_dynamic_lds_bytes() == 0u, "dynamic LDS bytes must be 0");
    check(attn_static_lds_bytes() <= 4096u, "static LDS bytes must stay <= 4096");
    check(attn_static_lds_bytes() + attn_dynamic_lds_bytes() < kHipMaxLdsBytes,
          "total LDS must stay well below 64 KiB hardware limit");
    // Un-tiled full-sequence LDS (640 B static + 4 * 16384 B dynamic) exceeded 64 KiB at 4096 tokens
    const size_t legacy_lds_4096_tok = 640u + size_t(16384) * sizeof(float);
    check(legacy_lds_4096_tok > kHipMaxLdsBytes, "legacy dynamic LDS overflows 64 KiB at n = 16384");

    check(!attn_grid_valid(0, 0), "rejects 0x0 grid");
    check(!attn_grid_valid(-4, 4), "rejects negative grid dimension");
    check(!attn_grid_valid(1, 3), "rejects non-multiple-of-4 patch count");
    check(!attn_grid_valid(65536, 65536), "rejects int32-overflowing grid");
    check(attn_grid_valid(2, 2), "accepts 2x2 grid (1 token)");
    check(attn_grid_valid(128, 128), "accepts 128x128 grid (n = 16384, 4096 tokens)");

    check(!attn_head_valid(0, 4), "rejects zero n_embd");
    check(!attn_head_valid(64, 0), "rejects zero n_head");
    check(!attn_head_valid(30, 3), "rejects head_dim not divisible by 4");
    check(!attn_head_valid(2048, 8), "rejects head_dim > 128");
    check(attn_head_valid(1152, 16), "accepts Qwen-VL D = 72");
    check(attn_head_valid(2048, 16), "accepts max D = 128");
}

void verify_sequence(int n, int heads, int D, const std::vector<int>& queries, uint32_t seed) {
    const int E = heads * D;
    std::vector<float> qkv(size_t(n) * size_t(3) * size_t(E));
    uint32_t rng = seed;
    for (float& v : qkv) v = rand_f32(rng, -1.5f, 1.5f);
    std::vector<float> out(size_t(n) * size_t(E), 0.0f);
    const AttnArgs args{qkv.data(), out.data(), n, heads, D, E};

    float worst = 0.0f;
    for (int i : queries) {
        for (int h = 0; h < heads; h++) {
            tiled_online_attention_row(args, i, h);
            const std::vector<float> ref = ref_attention_row(args, i, h);
            const float* got = out.data() + size_t(i) * size_t(E) + size_t(h) * size_t(D);
            for (int d = 0; d < D; d++) {
                check(std::isfinite(got[d]), "tiled output must be finite");
                worst = std::max(worst, std::fabs(got[d] - ref[size_t(d)]));
            }
        }
    }
    check(worst < 1e-5f, "tiled online softmax matches exact full-sequence reference within 1e-5");
}

void test_extreme_tile_rescaling() {
    const int n = 600, heads = 1, D = 16, E = 16;
    std::vector<float> qkv(size_t(n) * size_t(3) * size_t(E), 0.0f);
    uint32_t rng = 0xCAFEBABEu;
    for (int j = 0; j < n; j++) {
        for (int d = 0; d < D; d++) {
            qkv[size_t(j) * 3 * E + size_t(E) + size_t(d)] = rand_f32(rng, -0.5f, 0.5f);
            qkv[size_t(j) * 3 * E + 2 * size_t(E) + size_t(d)] = rand_f32(rng, -2.0f, 2.0f);
        }
    }
    // Query 0 sees a peak in the last tile (tests alpha -> 0 rescaling); query 1 sees a peak in tile 0.
    for (int d = 0; d < D; d++) {
        qkv[size_t(0) * 3 * E + size_t(d)] = 1.0f;
        qkv[size_t(1) * 3 * E + size_t(d)] = -1.0f;
        qkv[size_t(550) * 3 * E + size_t(E) + size_t(d)] = 12.0f;
        qkv[size_t(10) * 3 * E + size_t(E) + size_t(d)] = -12.0f;
    }
    std::vector<float> out(size_t(n) * size_t(E), 0.0f);
    const AttnArgs args{qkv.data(), out.data(), n, heads, D, E};
    for (int i : {0, 1}) {
        tiled_online_attention_row(args, i, 0);
        const std::vector<float> ref = ref_attention_row(args, i, 0);
        for (int d = 0; d < D; d++) {
            const float got = out[size_t(i) * size_t(E) + size_t(d)];
            check(std::isfinite(got) && std::fabs(got - ref[size_t(d)]) < 1e-5f,
                  "extreme logit shift across tiles matches reference");
        }
    }
}

void test_empty_sequence_noop() {
    float sentinel = 42.0f;
    const AttnArgs args{nullptr, &sentinel, 0, 1, 16, 16};
    tiled_online_attention_row(args, 0, 0);
    check(sentinel == 42.0f, "n == 0 leaves output untouched");
}

}  // namespace

int main() {
    test_lds_and_validation();
    verify_sequence(1, 2, 16, {0}, 101u);
    verify_sequence(7, 2, 32, {0, 3, 6}, 202u);
    verify_sequence(255, 2, 72, {0, 127, 254}, 303u);
    verify_sequence(256, 2, 72, {0, 128, 255}, 404u);
    verify_sequence(257, 2, 72, {0, 255, 256}, 505u);
    verify_sequence(1024, 2, 128, {0, 255, 256, 512, 1023}, 606u);
    // 4096 vision tokens -> n = 16384 patches (64 tiles of 256)
    verify_sequence(16384, 2, 72, {0, 255, 256, 8192, 16383}, 707u);
    test_extreme_tile_rescaling();
    test_empty_sequence_noop();

    if (fails > 0) {
        std::fprintf(stderr, "test_hip_vision_attn_tile: %d failure(s)\n", fails);
        return 1;
    }
    std::printf("test_hip_vision_attn_tile: ok\n");
    return 0;
}
