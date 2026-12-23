// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Small GPU operations of the Inkling-2-Mini forward pass (runtime/inkling/forward.h): one kernel per step, activations
// in F32, same arithmetic as the CPU oracle's primitives (cpu/ref_inkling_ops.h). Every operation works on `tokens`
// consecutive tokens (decode: 1; prefill: a chunk), laid out [token][...]. Operations with many parameters take them as
// a struct; the stream is always the last argument.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "backends/hip/kernels/kv8_store.h"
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
    const float* norm[4] = {nullptr, nullptr, nullptr, nullptr};  // per query: RMS norm weight, or null
    float norm_eps = 0;
    int8_t* q8_q[4] = {nullptr, nullptr, nullptr, nullptr};  // optional per-query Q8 output (decode: tokens == 1)
    tona::gpu::Q8Meta* q8_m[4] = {nullptr, nullptr, nullptr, nullptr};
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
    float* hist_steps = nullptr;     // optional [tokens][step_stride]: per-step hist snapshots for fast rollback
    int64_t step_stride = 0;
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

// Batched controller concat+RMS norm for T tokens: out[t] = [rmsnorm(a[t]); rmsnorm(b[t * b_stride])]
struct CtlNormRows {
    const float *a, *b;
    int64_t b_stride;
    float* out;
    int d, tokens;
    float eps;
};
void ctl_norm_rows(const CtlNormRows& a, hipStream_t s);

// Fused decode/verify small matvecs (rel, sink, and optional k_conv_proj, v_conv_proj) in one launch (F32 or BF16)
struct SmallMvBatch {
    const void* w[4];
    uint32_t type[4];
    const float* x[4];
    float* y[4];
    int rows[4];
    int n_mats, in;
    int tokens = 1;
};
void small_mv_batch(const SmallMvBatch& a, hipStream_t s);

// One token's controller in two launches (ctl_fused.hip): cur = mix(cur, msg) with the BF16 matrices down [rank][2 d],
// gain and forget [d][rank]; gate [rank] is scratch
struct CtlFused {
    float *cur, *gate;
    const float* msg;
    const uint16_t *down, *gain, *forget;
    int d, rank;
    float eps;
    int tokens = 1;
    int msg_stride = 0;
};
void ctl_fused(const CtlFused& a, hipStream_t s);
bool ctl_fused_supported(int rank);

// Batched decode/verify controllers (n_ctl in 1..3, tokens in 1..8): reads cur[j] + t*cur_stride, msg[j] + t*msg_stride
struct CtlBatch {
    const float *cur[3], *msg[3];
    float *out[3], *gate;  // gate: [n_ctl][tokens][rank]
    const uint16_t *down[3], *gain[3], *forget[3];
    int n_ctl, d, rank;
    float eps;
    int tokens = 1;
    int64_t cur_stride = 0, msg_stride = 0;
};
void ctl_fused_batch(const CtlBatch& a, hipStream_t s);

// Batched RMS norm + optional Q8 quantization for 1..3 matrices x tokens rows in one launch
struct RmsQ8Batch {
    float* x[3];
    const float* w[3];
    int8_t* q8_q[3];
    tona::gpu::Q8Meta* q8_m[3];
    int n_rows, d;
    float eps;
    int tokens = 1;
};
void rms_q8_batch(const RmsQ8Batch& a, hipStream_t s);

// Fused decode/verify QKVR prep: K/V short conv + Q/K/R clip + V RMS norm + Q/R tau scale + K/V cache write
struct QkvrFused {
    float *q, *r, *hist_k, *hist_v;
    _Float16 *K_cache, *V_cache;
    const float *k_in, *v_in, *k_conv, *v_conv, *k_dyn, *v_dyn, *q_clip, *rel_clip;
    const int64_t* pos_dev;
    int64_t pos0, ring;
    int nh, nkv, hd, rel, taps;
    float qk_clip, rel_t, rms_eps, log_alpha, log_floor;
    bool local;
    int tokens = 1;
    float *hist_k_steps = nullptr, *hist_v_steps = nullptr;
    int64_t step_stride = 0;
    uint8_t* kv8_cache = nullptr;  // int8 cache of a global visit (kv_int8.h): K_cache and V_cache are not written
    Kv8Levels kv8_lv;              // 127 as shipped; the 4-bit probe sets it per layer (kv8_probe.h)
    tona::kv8::RowFormat kv8_fmt = tona::kv8::kInt8;  // bits of K and V in the cache rows
};
void qkvr_fused(const QkvrFused& a, hipStream_t s);

// Decode/verify mul_sigmoid + optional Q8 quantization in one launch
void mulsig_q8(float* x, const float* g, int n, int8_t* q, tona::gpu::Q8Meta* m, hipStream_t s);

// Decode/verify post-attention short conv + residual/block-push into ffn_inp in one launch
struct ConvResid1 {
    float *hist_o, *blocks, *ffn_inp;
    const float *oproj, *post_conv, *cur;
    int d, taps, nb;
    bool push_block;
    int tokens = 1;
    int64_t block_stride = 0;
    float* hist_steps = nullptr;
    int64_t step_stride = 0;
};
void conv_resid1(const ConvResid1& a, hipStream_t s);

// Decode/verify expert combine + post-FFN short conv + residual add into cur in one launch
struct CombineConvResid2 {
    float *hist_f, *cur;
    const float *eout, *w, *post_conv, *ffn_inp;
    int n_used, d, taps;
    int tokens = 1;
    float* hist_steps = nullptr;
    int64_t step_stride = 0;
};
void combine_conv_resid2(const CombineConvResid2& a, hipStream_t s);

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
    _Float16* cache;
    const float* rows;
    int n, tokens;
    int64_t pos0, ring;
    const int64_t* pos_dev = nullptr;  // as TauScale
};
struct KvWritePair {
    KvWrite k, v;
};
void kv_write(const KvWrite& k, const KvWrite& v, hipStream_t s);  // both in one launch

// The same write into the int8 cache of a global visit (models/kv_int8.h): rows of kv_heads * head_dim values, the cell
// of position pos0 + t is cell pos0 + t of cache (a row of kv8::row_bytes bytes). n_heads * head_dim a multiple of 32.
struct Kv8Write {
    uint8_t* cache;
    const float *k_rows, *v_rows;
    int n_heads, head_dim, tokens;
    int64_t pos0;
    const int64_t* pos_dev = nullptr;                 // as TauScale
    Kv8Levels kv8_lv;                                 // 127 as shipped; the 4-bit probe sets it per layer (kv8_probe.h)
    tona::kv8::RowFormat kv8_fmt = tona::kv8::kInt8;  // bits of K and V in the cache rows
};
void kv8_write(const Kv8Write& a, hipStream_t s);

// act[r][j] = beta tanh(g/beta) sigmoid(g) * lb tanh(u/lb), g = gu[r][j], u = gu[r][ff + j]
struct Situ {
    const float* gu;
    float* act;
    int ff, rows;
    float beta, lb;
};
void situ(const Situ& a, hipStream_t s);
void situ_f16(const Situ& a, _Float16* out, hipStream_t s);
void situ_q8(const Situ& a, int8_t* q, tona::gpu::Q8Meta* m, hipStream_t s);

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
// Device-side MoE pair counting, exclusive prefix sum (off[0..n_expert]), and scatter into expert-sorted rows
struct MoeScatter {
    const int32_t* idx;
    const float* w;
    int32_t *off, *fill, *tok, *pair;
    float* wt;
    int tokens, n_used, n_expert;
};
void moe_scatter(const MoeScatter& a, hipStream_t s);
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

// out[r][i] = cap tanh(x[r][i] / cap) for i < n_real, -inf up to n
void softcap(float* x, int n_real, int n, float cap, hipStream_t s, int rows = 1);

// Queries of `tokens` consecutive positions pos0 + t over a cache of K and V [cells][n_head_kv x head_dim]
// (ref::attend_rel); the cache holds every position the queries see (the new ones written first). A query sees the
// positions first..pos, first = max(0, pos - window + 1) (window 0: from 0); the cell of a position is pos % ring (ring
// 0: the position itself). Logit of head h at a distance dist: scale q.k + (dist < extent ? rel_bias[dist] . r[h] : 0)
// - sink[h]; a zero logit joins the softmax without a value. q [t][nh][hd], r [t][nh][rel], sink [t][nh], out
// [t][nh][hd].
struct AttendRel {
    const float *q, *r, *sink, *rel_bias;  // rel_bias [extent][rel]
    const _Float16 *K, *V;
    float* out;
    int nh, nkv, hd, rel, extent, tokens;
    int64_t pos0, window, ring;
    const int64_t* pos_dev = nullptr;  // as TauScale
    float* scratch = nullptr;          // optional split-K scratch for decode GQA [nh * splits * (hd + 2)]
    int splits = 16;                   // decode GQA split-K count (defaults to kAttnSplits)
    const uint8_t* kv8 = nullptr;      // the int8 cache of a global visit in place of K and V (kv_int8.h), no ring
    tona::kv8::RowFormat kv8_fmt = tona::kv8::kInt8;  // bits of K and V in those rows
};
constexpr int kAttnSplits = 16;
void attend_rel(const AttendRel& a, hipStream_t s);
// The query-tiled kernel for several tokens (attend_tile.hip), when the shapes are those of Inkling-2-Mini
bool attend_tile_supported(const AttendRel& a);
void attend_tile(const AttendRel& a, hipStream_t s);
bool attend_verify_wmma_supported(const AttendRel& a);
void attend_verify_wmma_split(const AttendRel& a, int splits, hipStream_t s);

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
    int x_div = 1;
    const uint8_t* const* ptrs = nullptr;  // optional per-expert device pointers (VRAM + mapped host RAM)
};
void expert_mv(const ExpertMv& a, hipStream_t s);

// Device-side expert deduplication for verify (T = 2..8): groups (token, expert) pairs by unique expert so each
// expert's gate_up and down weights are read once via row_q8<T, NB> with zero host synchronization.
struct ExpertGroup {
    int32_t n_uniq;
    int32_t uniq_e[128];
    uint32_t uniq_mask[128];
    int32_t uniq_off[128];
    int32_t uniq_cnt[128];
    int32_t packed_slot[128 * 8];
};
void group_experts(const int32_t* idx, int tokens, int n_used, int n_expert, ExpertGroup* grp, hipStream_t s);

struct ExpertMvUniq {
    uint32_t type;
    const uint8_t* base;
    size_t expert_bytes;
    const ExpertGroup* grp;
    int max_slots;
    int64_t in, rows;
    const int8_t* xq;
    const tona::gpu::Q8Meta* meta;
    float* y;
    int64_t y_stride;
    int nb;
    bool is_down;
    const uint8_t* const* ptrs = nullptr;  // optional per-expert device pointers (VRAM + mapped host RAM)
};
void expert_mv_uniq(const ExpertMvUniq& a, hipStream_t s);

// Multi-token int8 matvec (2..8 tokens in one pass over the weights): y[b * rows + r] = W[r] . x[b]
struct BatchMv {
    uint32_t type;
    int64_t in, rows;
    const void* w;
    const int8_t* xq;
    const tona::gpu::Q8Meta* meta;
    float* y;
    int nb;
};
void matvec_q8_batch(const BatchMv& a, hipStream_t s);

}  // namespace tona::gpu::inkling
