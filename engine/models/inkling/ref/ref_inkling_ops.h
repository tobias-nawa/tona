// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Operations of the CPU reference that only the Inkling loop uses: L2 clipping, depth attention over the block states,
// the short convolution, the loop controller, the SITU activation, the sigmoid router with its own eps and the
// relative-bias attention with sink. Pure functions on vectors, F32 with double dot products. Structure and order
// follow llama.cpp b12828 src/models/inkling2.cpp (the unfused graph).
#pragma once

#include <cstdint>
#include <vector>

#include "models/ref/ref_ops.h"

namespace tona::ref {

// x <- x * scale (optional, per element), then rescaled to an L2 norm of at most t: t * x / max(|x|, t)
void clip_row(float* x, int64_t n, const float* scale, float t);

// Attention over the depth: the RMS-normed (no weight) block states and cur are scored against each query
// (dot * 1/sqrt(d)), softmaxed, and mix the normed states. Returns one vector [d] per query.
std::vector<std::vector<float>> depth_mix(const std::vector<std::vector<float>>& blocks, const std::vector<float>& cur,
                                          const std::vector<float>& queries, int64_t n_queries);

// Causal short convolution with a residual. hist holds the last taps-1 inputs [taps-1][channels], oldest first, and
// takes x. w[c * taps + i] weighs the input i steps after the oldest. dynamic (null for none): [heads][taps] taps per
// head, tap lag weighs the input lag steps back. Result (x + conv) / sqrt(taps_factor * taps + 1).
std::vector<float> short_conv(std::vector<float>& hist, int64_t taps, const std::vector<float>& x, const float* w,
                              const float* dynamic, int64_t n_heads);

// Loop controller: cur - tanh(forget) * cur + tanh(gain) * message; the gates come from down(rms_norm([cur; message]))
struct Controller {
    const TensorInfo *down, *gain, *forget;
};
std::vector<float> controller(const Controller& c, const std::vector<float>& cur, const std::vector<float>& message);

// beta tanh(g / beta) sigmoid(g) * lb tanh(u / lb)
float situ(float g, float u, float beta, float lb);

// Sigmoid scores, the top n_used of score + bias (ties to the lower index), weights score / (sum + eps) * scale
Routing route_sigmoid_eps(const std::vector<float>& logits, const float* bias, int64_t n_used, float eps, float scale);
// The weights of route_sigmoid_eps for a given set of experts (in that order)
Routing route_forced(const std::vector<float>& logits, const std::vector<int>& experts, float eps, float scale);

// One query token over the cached K and V [pos][n_head_kv x head_dim] for the positions first..last (inclusive).
// The logit of head h at a distance dist is scale * q.k + bias[dist][h] - sink[h]; a zero logit joins the softmax
// (the sink has no value). bias: [extent][n_head], rows beyond extent are zero.
struct RelAttend {
    int64_t n_head, n_head_kv, head_dim, extent;
    int64_t first, last;    // the cached positions the query sees; the query is at last
    bool f16_mask = false;  // the mask (bias - sink) rounded to F16 as llama.cpp's flash attention takes it
};
std::vector<float> attend_rel(const RelAttend& s, const float* q, const std::vector<float>& K,
                              const std::vector<float>& V, const float* bias, const float* sink);

}  // namespace tona::ref
