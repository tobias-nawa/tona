// Small GPU operations of the Inkling-2-Mini forward pass (runtime/inkling/forward.h): one kernel per step, activations
// in F32, same arithmetic as the CPU oracle's primitives (cpu/ref_inkling_ops.h). Every operation works on `tokens`
// consecutive tokens (decode: 1; prefill: a chunk), laid out [token][...]. Operations with many parameters take them as
// a struct; the stream is always the last argument.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "backends/hip/kernels/matvec/matvec.h"

namespace tona::gpu::inkling {

// out[r][i] = x[r][i] / sqrt(mean(x[r]^2) + eps) * w[i]   (w shared by the rows, may be null; out may be x)
struct RmsRows {
    const float *x, *w;
    float* out;
    int rows, n;
    float eps;
};
void rms_rows(const RmsRows& a, hipStream_t s);

// Per row r: x[i] *= scale[r % period][i] (scale [period][n], may be null), then x *= t / max(|x|, t)
struct ClipRows {
    float* x;
    const float* scale;
    int rows, n;
    float t;
    int period;  // rows of scale; rows when the rows are one token's heads
};
void clip_rows(const ClipRows& a, hipStream_t s);
// The four row operations on Q, K, R and V of one visit in one launch: clips of q, k and r, RMS norm of v
struct QkvrRows {
    ClipRows q, k, r;
    RmsRows v;
};
void qkvr_rows(const QkvrRows& a, hipStream_t s);

// Depth attention (ref::depth_mix) per token: blocks [nb][d] (token t at blocks + t * block_stride) and cur (token t at
// cur + t * d) are RMS-normed (no weight), scored against each query (dot / sqrt(d)), softmaxed, and mix the normed
// states. States run newest block first, cur last. out [tokens][nq][d]; queries [nq][d] are shared.
struct DepthMix {
    const float *blocks, *cur, *queries;
    float* out;
    int nb, nq, d, tokens;
    int64_t block_stride;
    const float* norm[3] = {nullptr, nullptr, nullptr};  // per query: the RMS norm weight applied to the mix, or null
    float norm_eps = 0;
};
void depth_mix(const DepthMix& a, hipStream_t s);  // TONA_INKLING_MIX=2: the batched kernel
// One pass over the states, all reductions batched; supports the norm weights; at most 15 states
void depth_mix_batched(const DepthMix& a, hipStream_t s);

// Causal short convolution (ref::short_conv) over hist [taps-1][ch] (oldest first, takes the tokens afterwards), the
// tokens in order. x, out [tokens][ch]; w[c * taps + i]; dyn (null for none): [tokens][heads][taps], the tap of lag
// weighs the input lag steps back.
struct ShortConv {
    float* hist;
    const float *x, *w, *dyn;
    float* out;
    int ch, taps, per_head, tokens;  // per_head: channels per head of dyn
};
void short_conv(const ShortConv& a, hipStream_t s);
struct ShortConvPair {
    ShortConv a, b;
};
void short_conv(const ShortConv& a, const ShortConv& b, hipStream_t s);  // both in one launch

// The input of a controller's RMS norms for one token: out = [rmsnorm(a); rmsnorm(b)] (2 d floats, no weight), as
// concat_rows followed by rms_rows over its 2 rows
struct CtlNorm {
    const float *a, *b;
    float* out;
    int d;
    float eps;
};
void ctl_norm(const CtlNorm& a, hipStream_t s);

// One token's controller in two launches (ctl_fused.hip): cur = mix(cur, msg) with the BF16 matrices down [rank][2 d],
// gain and forget [d][rank]; gate [rank] is scratch
struct CtlFused {
    float *cur, *gate;
    const float* msg;
    const uint16_t *down, *gain, *forget;
    int d, rank;
    float eps;
};
void ctl_fused(const CtlFused& a, hipStream_t s);
bool ctl_fused_supported(int rank);

// out = (cur - tanh(forget) cur) + tanh(gain) msg, per token t: cur, gain, forget, out at t * d, msg at t * msg_stride
struct ControllerMix {
    const float *cur, *msg, *gain, *forget;
    float* out;
    int d, tokens;
    int64_t msg_stride;
};
void controller_mix(const ControllerMix& a, hipStream_t s);
// out[t] = [a[t]; b[t * b_stride]] (2 d floats), the input of a controller's RMS norms
struct ConcatRows {
    const float *a, *b;
    int64_t b_stride;
    float* out;
    int d, tokens;
};
void concat_rows(const ConcatRows& a, hipStream_t s);

// x[i] *= sigmoid(g[i])
void mul_sigmoid(float* x, const float* g, int n, hipStream_t s);
// Row t of x ([tokens][per_token]) *= tau(pos0 + t), tau = 1 + alpha ln(max(1, (pos + 1) / floor))
struct TauScale {
    float* x;
    int per_token, tokens;
    int64_t pos0;
    float alpha, floor_pos;
    const int64_t* pos_dev = nullptr;  // set: the position is read from the device (graph replay), pos0 unused
};
void tau_scale(const TauScale& a, hipStream_t s);
struct TauPair {
    TauScale a, b;
};
void tau_scale(const TauScale& a, const TauScale& b, hipStream_t s);  // both in one launch
void to_f16(const float* x, _Float16* out, int n, hipStream_t s);
// Positions pos0 + t of K and V rows [tokens][n] into the cache cell (pos % ring, ring 0: the position itself)
struct KvWrite {
    float* cache;
    const float* rows;
    int n, tokens;
    int64_t pos0, ring;
    const int64_t* pos_dev = nullptr;  // as TauScale
};
struct KvWritePair {
    KvWrite k, v;
};
void kv_write(const KvWrite& k, const KvWrite& v, hipStream_t s);  // both in one launch

// act[r][j] = beta tanh(g/beta) sigmoid(g) * lb tanh(u/lb), g = gu[r][j], u = gu[r][ff + j]
struct Situ {
    const float* gu;
    float* act;
    int ff, rows;
    float beta, lb;
};
void situ(const Situ& a, hipStream_t s);

// Sigmoid router (ref::route_sigmoid_eps) per token: top n_used of sigmoid(logit) + bias, ties to the lower index,
// weights score / (sum + eps) * scale; idx[t][n_used], w[t][n_used] on the device. One block per token, n_expert <=
// 256.
struct Route {
    const float *logits, *bias;
    int32_t* idx;
    float* w;
    int n_expert, n_used, tokens;
    float eps, scale;
};
void route(const Route& a, hipStream_t s);
// out[r] = x[tok[r]] as F16 [rows][d]
void gather_f16(const float* x, const int32_t* tok, _Float16* out, int rows, int d, hipStream_t s);
// acc[t] = sum over i < n_used of w[p] * y[p] with p = pair[t * n_used + i] (the rows of token t in the order of its
// router picks, summed in that order as the oracle does)
struct CombineRows {
    float* acc;
    const float* y;
    const int32_t* pair;
    const float* w;
    int tokens, n_used, d;
};
void combine_rows(const CombineRows& a, hipStream_t s);

// y[t][r] = sum_k x[t][k] w[r][k] in F32 for F32 (type 0) or BF16 (type 30) weights: the small matrices (router, loop
// controllers, relative bias, sink, dynamic taps) keep the oracle's precision in the batched path
struct SmallGemm {
    const void* w;
    uint32_t type;
    const float* x;
    float* y;
    int in, rows, tokens, ldx, ldy;
    float* scratch =
        nullptr;  // optional [kSplitK][tokens][rows] floats: a long input of few rows is split over the k range
};
constexpr int kSplitK = 16;
void small_gemm(const SmallGemm& a, hipStream_t s);

// out[i] = cap tanh(x[i] / cap) for i < n_real, -inf up to n
void softcap(float* x, int n_real, int n, float cap, hipStream_t s);

// Queries of `tokens` consecutive positions pos0 + t over a cache of K and V [cells][n_head_kv x head_dim]
// (ref::attend_rel); the cache holds every position the queries see (the new ones written first). A query sees the
// positions first..pos, first = max(0, pos - window + 1) (window 0: from 0); the cell of a position is pos % ring (ring
// 0: the position itself). Logit of head h at a distance dist: scale q.k + (dist < extent ? rel_bias[dist] . r[h] : 0)
// - sink[h]; a zero logit joins the softmax without a value. q [t][nh][hd], r [t][nh][rel], sink [t][nh], out
// [t][nh][hd].
struct AttendRel {
    const float *q, *r, *sink, *rel_bias;  // rel_bias [extent][rel]
    const float *K, *V;
    float* out;
    int nh, nkv, hd, rel, extent, tokens;
    int64_t pos0, window, ring;
    const int64_t* pos_dev = nullptr;  // as TauScale
};
void attend_rel(const AttendRel& a, hipStream_t s);
// The query-tiled kernel for several tokens (attend_tile.hip), when the shapes are those of Inkling-2-Mini
bool attend_tile_supported(const AttendRel& a);
void attend_tile(const AttendRel& a, hipStream_t s);

// Rows of x: dst[r][0..width) = src[r][0..width) with the row strides in floats (a copy that a graph captures as a
// kernel)
struct StridedCopy {
    float* dst;
    const float* src;
    int64_t dst_pitch, src_pitch, width;
    int rows;
};
void strided_copy(const StridedCopy& a, hipStream_t s);

// Decode MoE: slot s of the grid (n_slots <= 8) multiplies the expert idx[s] of one expert tensor [in, rows] (expert e
// at base + e * expert_bytes) with its int8 input (int8 path of the matvec): xq of slot s at xq + s * x_stride values
// (0: one input for all slots), the result to y + s * y_stride. The experts are chosen on the device.
struct ExpertMv {
    uint32_t type;
    const uint8_t* base;
    size_t expert_bytes;
    const int32_t* idx;
    int n_slots;
    int64_t in, rows;
    const int8_t* xq;
    const tona::gpu::Q8Meta* meta;
    int64_t x_stride;
    float* y;
    int64_t y_stride;
};
void expert_mv(const ExpertMv& a, hipStream_t s);

}  // namespace tona::gpu::inkling
