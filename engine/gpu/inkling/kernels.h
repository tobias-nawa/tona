// Small GPU operations of the Inkling-2-Mini forward pass (gpu/inkling/forward.h): one kernel per step, activations in
// F32, same arithmetic as the CPU oracle's primitives (cpu/ref_inkling_ops.h). Operations with many parameters take
// them as a struct; the stream is always the last argument.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace tona::gpu::inkling {

// out[r][i] = x[r][i] / sqrt(mean(x[r]^2) + eps) * w[i]   (w shared by the rows, may be null; out may be x)
struct RmsRows {
    const float *x, *w;
    float* out;
    int rows, n;
    float eps;
};
void rms_rows(const RmsRows& a, hipStream_t s);

// Per row r: x[i] *= scale[r][i] (scale [rows][n], may be null), then x *= t / max(|x|, t)
struct ClipRows {
    float* x;
    const float* scale;  // [rows][n]
    int rows, n;
    float t;
};
void clip_rows(const ClipRows& a, hipStream_t s);

// Depth attention (ref::depth_mix): blocks [nb][d] and cur are RMS-normed (no weight), scored against each query
// (dot / sqrt(d)), softmaxed, and mix the normed states. States run newest block first, cur last. out [nq][d].
struct DepthMix {
    const float *blocks, *cur, *queries;  // queries [nq][d]
    float* out;
    int nb, nq, d;
};
void depth_mix(const DepthMix& a, hipStream_t s);

// Causal short convolution (ref::short_conv) over hist [taps-1][ch] (oldest first, takes x afterwards).
// w[c * taps + i]; dyn (null for none): [heads][taps], the tap of lag weighs the input lag steps back.
struct ShortConv {
    float* hist;
    const float *x, *w, *dyn;
    float* out;
    int ch, taps, per_head;  // per_head: channels per head of dyn
};
void short_conv(const ShortConv& a, hipStream_t s);

// out = (cur - tanh(forget) cur) + tanh(gain) msg
struct ControllerMix {
    const float *cur, *msg, *gain, *forget;
    float* out;
    int d;
};
void controller_mix(const ControllerMix& a, hipStream_t s);

// x[i] *= sigmoid(g[i])
void mul_sigmoid(float* x, const float* g, int n, hipStream_t s);
// x[i] *= f
void scale(float* x, float f, int n, hipStream_t s);
// act[j] = beta tanh(g/beta) sigmoid(g) * lb tanh(u/lb), g = gu[j], u = gu[ff + j]
void situ(const float* gu, float* act, int ff, float beta, float lb, hipStream_t s);
void to_f16(const float* x, _Float16* out, int n, hipStream_t s);

// Sigmoid router (ref::route_sigmoid_eps): top n_used of sigmoid(logit) + bias, ties to the lower index, weights
// score / (sum + eps) * scale; idx[n_used], w[n_used] on the device. One block, n_expert <= 256.
struct Route {
    const float *logits, *bias;
    int32_t* idx;
    float* w;
    int n_expert, n_used;
    float eps, scale;
};
void route(const Route& a, hipStream_t s);

// out[i] = cap tanh(x[i] / cap) for i < n_real, -inf up to n
void softcap(float* x, int n_real, int n, float cap, hipStream_t s);

// One query token over a cache of K and V [slots][n_head_kv x head_dim] (ref::attend_rel). The query sits at pos; it
// sees the positions first..pos; the cache slot of a position is pos % ring (ring 0: the position itself).
// Logit of head h at distance dist: scale q.k + (dist < extent ? rel_bias[dist] . r[h] : 0) - sink[h]; a zero logit
// joins the softmax without a value.
struct AttendRel {
    const float *q, *r, *sink, *rel_bias;  // q [nh][hd], r [nh][rel], rel_bias [extent][rel]
    const float *K, *V;
    float* scratch;  // [nh][n + 1] logits
    float* out;      // [nh][hd]
    int nh, nkv, hd, rel, extent;
    int64_t pos, first, ring;
};
void attend_rel(const AttendRel& a, hipStream_t s);

}  // namespace tona::gpu::inkling
