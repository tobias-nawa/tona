// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <cstring>
#include <format>
#include <stdexcept>

#include "backends/cuda/kernels/dequant_elem.h"
#include "backends/cuda/kernels/lc_topk.h"
#include "backends/cuda/models/nemotron_h/lilicorr.h"
#include "base/nan_guard.h"
#include "models/ref/ref_ops.h"

namespace tona::cuda {

namespace {

constexpr int64_t kMaxTopK = 16;
constexpr int64_t kPartFloats = 1 << 20;  // split-K partials of the scorer's linear layers (4 MiB)

void check_lilicorr_dims(const ref::LiLiCorrParams& p) {
    if (p.n_embd <= 0 || p.hidden <= 0 || p.factor_dim <= 0 || p.mlp_hidden <= 0 || p.layers < 0)
        throw std::runtime_error("CUDA LiLiCorr: non-positive model dimension");
    if (p.block_size < 2 || p.top_k <= 0 || p.top_k > kMaxTopK || p.heads <= 0 || p.hidden % p.heads != 0 ||
        p.nodes() > 64)
        throw std::runtime_error("CUDA LiLiCorr: unsupported dimensions");
}

ref::LiLiCorrParams read_params(const Gguf& g) {
    ref::LiLiCorrParams p;
    p.n_embd = (int64_t)g.get_uint("dflash.embedding_length");
    p.n_layer_base = (int64_t)g.get_uint("dflash.block_count");
    p.block_size = g.has("dflash.block_size") ? (int64_t)g.get_uint("dflash.block_size") : 8;
    p.hidden = (int64_t)g.get_uint("lilicorr.hidden_size");
    p.top_k = (int64_t)g.get_uint("lilicorr.candidate_topk");
    p.heads = (int64_t)g.get_uint("lilicorr.num_heads");
    p.layers = (int64_t)g.get_uint("lilicorr.num_layers");
    p.factor_dim = (int64_t)g.get_uint("lilicorr.factor_dim");
    p.mlp_hidden = (int64_t)g.get_uint("lilicorr.mlp_hidden_size");
    p.rms_eps = (float)g.get_float("dflash.attention.layer_norm_rms_epsilon");
    p.vector_eps = g.has("lilicorr.vector_eps") ? (float)g.get_float("lilicorr.vector_eps") : 1.0e-4f;
    p.logit_scale = g.has("lilicorr.logit_scale") ? (float)g.get_float("lilicorr.logit_scale") : 8.0f;
    check_lilicorr_dims(p);
    return p;
}

// Embedding rows of the candidates: out[n][i] = dequant(table[cands[n]])[i]
static __global__ void k_lc_gather(LcEmbed e, const int32_t* cands, int d, float* out) {
    const int n = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    out[(int64_t)n * d + i] = kern::dequant_elem(e.type, e.ptr + (int64_t)cands[n] * e.row_bytes, i);
}

}  // namespace

float* LilicorrCuda::alloc_f(size_t n) {
    bufs_.emplace_back(n * sizeof(float) + 64);
    bufs_.back().zero();
    bytes_ += n * sizeof(float);
    return bufs_.back().as<float>();
}

const float* LilicorrCuda::upload_vec(const std::vector<float>& v) {
    float* p = alloc_f(v.size());
    cuda_check(cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice), "lc upload");
    return p;
}

kern::lc::Linear LilicorrCuda::upload_linear(Binder& b, const std::string& prefix, int64_t in_dim, int64_t out_dim) {
    kern::lc::Linear L;
    const T w = b.need(prefix + ".weight", {(uint64_t)in_dim, (uint64_t)out_dim});
    L.in = in_dim, L.out = out_dim;
    L.bias = upload_vec(ref::dequant_all(*b.need(prefix + ".bias", {(uint64_t)out_dim})));
    if (const T s = b.optional(prefix + ".scale", {1})) L.scale = ref::dequant_all(*s)[0];
    if (w->type == 0 || (w->type == 40 && in_dim % 64 == 0)) {
        L.type = w->type;
        bufs_.emplace_back(w->bytes);
        cuda_check(cudaMemcpy(bufs_.back().raw(), w->data, w->bytes, cudaMemcpyHostToDevice), "lc upload w");
        bytes_ += w->bytes;
        L.w = bufs_.back().raw();
    } else {
        L.type = 0;
        L.w = upload_vec(ref::dequant_all(*w));
    }
    return L;
}

void LilicorrCuda::bind_weights(const Gguf& g) {
    Binder b(g, "LilicorrCuda");
    const int64_t S = p_.slots(), K = p_.top_k, N = p_.nodes(), H = p_.hidden, D = p_.n_embd;
    auto vec = [&](const std::string& n, std::vector<uint64_t> d) {
        return upload_vec(ref::dequant_all(*b.need(n, d)));
    };
    if (H != D) token_proj_ = upload_linear(b, "lilicorr.token_proj", D, H);
    pass_proj_ = upload_linear(b, "lilicorr.pass_hidden_proj", D, H);
    context_proj_ = upload_linear(b, "lilicorr.context_proj", D, H);
    const std::string fp = std::format("blk.{}.", p_.n_layer_base + p_.layers);
    feat_norm_w_ = vec(fp + "ffn_norm.weight", {5});
    feat_norm_b_ = vec(fp + "ffn_norm.bias", {5});
    feat_up_ = upload_linear(b, fp + "ffn_up", 5, H);
    feat_down_ = upload_linear(b, fp + "ffn_down", H, H);
    slot_emb_ = vec("lilicorr.slot_embedding.weight", {(uint64_t)H, (uint64_t)S});
    rank_emb_ = vec("lilicorr.rank_embedding.weight", {(uint64_t)H, (uint64_t)K});
    attn_bias_ = vec("lilicorr.attention_bias.bias", {(uint64_t)N, (uint64_t)N, (uint64_t)p_.heads});
    layers_.resize((size_t)p_.layers);
    for (int64_t i = 0; i < p_.layers; i++) {
        Layer& L = layers_[(size_t)i];
        const std::string bp = std::format("blk.{}.", p_.n_layer_base + i);
        L.attn_norm = vec(bp + "attn_norm.weight", {(uint64_t)H});
        L.ffn_norm = vec(bp + "ffn_norm.weight", {(uint64_t)H});
        L.in_proj = upload_linear(b, std::format("lilicorr.layers.{}.attn.in_proj", i), H, 3 * H);
        L.out_proj = upload_linear(b, bp + "attn_output", H, H);
        L.ffn_up = upload_linear(b, bp + "ffn_up", H, p_.mlp_hidden);
        L.ffn_down = upload_linear(b, bp + "ffn_down", p_.mlp_hidden, H);
    }
    out_norm_ = vec("lilicorr.output_norm.weight", {(uint64_t)H});
    anchor_norm_ = vec("lilicorr.anchor_norm.weight", {(uint64_t)H});
    factor_in_ = upload_linear(b, "lilicorr.factor_input_proj", 3 * H, H);
    out_head_ = upload_linear(b, "lilicorr.out_head", H, p_.factor_dim);
    in_head_ = upload_linear(b, "lilicorr.in_head", H, p_.factor_dim);
    anchor_head_ = upload_linear(b, "lilicorr.anchor_out_head", H, p_.factor_dim);
}

void LilicorrCuda::alloc_scratch() {
    const size_t S = p_.slots(), K = p_.top_k, N = p_.nodes(), H = p_.hidden, D = p_.n_embd, F = p_.factor_dim;
    cands_ = reinterpret_cast<int32_t*>(alloc_f(N));
    nan_ = reinterpret_cast<uint32_t*>(alloc_f(1));
    part_val_ = alloc_f(S * kern::lc::kTopkSplits * K);
    part_id_ = reinterpret_cast<int32_t*>(alloc_f(S * kern::lc::kTopkSplits * K));
    part_mx_ = reinterpret_cast<double*>(alloc_f(S * kern::lc::kTopkSplits * 2));
    part_z_ = reinterpret_cast<double*>(alloc_f(S * kern::lc::kTopkSplits * 2));
    feats_ = alloc_f(N * 5), tok_emb_ = alloc_f(N * D), x_ = alloc_f(N * H), pass_ = alloc_f(S * H);
    fh_ = alloc_f(N * H), fout_ = alloc_f(N * H), anchor_h_ = alloc_f(H), norm_ = alloc_f(N * H);
    qkv_ = alloc_f(N * 3 * H), ctx_ = alloc_f(N * H), mlp_ = alloc_f(N * p_.mlp_hidden), xhat_ = alloc_f(N * H);
    ahat_ = alloc_f(H), fac_in_ = alloc_f(N * 3 * H), fac_ = alloc_f(N * H);
    out_v_ = alloc_f(N * F), in_v_ = alloc_f(N * F), anc_v_ = alloc_f(F);
    part_ = alloc_f(kPartFloats);
    n_scores_ = K + (S - 1) * K * K;
    scores_ = alloc_f(n_scores_);
    h_scores_.alloc(n_scores_ * sizeof(float));
    h_cands_.alloc(N * sizeof(int32_t));
    h_nan_.alloc(sizeof(uint32_t));
}

LilicorrCuda::LilicorrCuda(const Gguf& draft, const LcEmbed& emb) : emb_(emb), p_(read_params(draft)) {
    bufs_.reserve(256);
    bind_weights(draft);
    alloc_scratch();
}

void LilicorrCuda::linear(kern::lc::LinearArgs a, cudaStream_t st) {
    a.part = part_, a.part_cap = kPartFloats;
    kern::lc::launch_linear(a, st);
}

void LilicorrCuda::run_layer(const Layer& L, cudaStream_t st) {
    const int N = (int)p_.nodes(), H = (int)p_.hidden;
    kern::lc::launch_rmsnorm({x_, L.attn_norm, norm_, N, H, p_.rms_eps}, st);
    linear({L.in_proj, norm_, qkv_, N}, st);
    kern::lc::launch_attn({qkv_, attn_bias_, ctx_, N, H, (int)p_.heads}, st);
    linear({L.out_proj, ctx_, x_, N, false, true}, st);
    kern::lc::launch_rmsnorm({x_, L.ffn_norm, norm_, N, H, p_.rms_eps}, st);
    linear({L.ffn_up, norm_, mlp_, N, true, false}, st);
    linear({L.ffn_down, mlp_, x_, N, false, true}, st);
}

void LilicorrCuda::score(cudaStream_t st) {
    const int S = (int)p_.slots(), K = (int)p_.top_k, N = (int)p_.nodes(), H = (int)p_.hidden, F = (int)p_.factor_dim;
    kern::lc::launch_rmsnorm({x_, out_norm_, xhat_, N, H, p_.rms_eps}, st);
    kern::lc::launch_rmsnorm({anchor_h_, anchor_norm_, ahat_, 1, H, p_.rms_eps}, st);
    kern::lc::launch_factor_in({xhat_, ahat_, fac_in_, N, H}, st);
    linear({factor_in_, fac_in_, fac_, N, true, false}, st);
    linear({out_head_, fac_, out_v_, N}, st);
    linear({in_head_, fac_, in_v_, N}, st);
    linear({anchor_head_, ahat_, anc_v_, 1}, st);
    kern::lc::launch_l2norm({out_v_, N, F, p_.vector_eps}, st);
    kern::lc::launch_l2norm({in_v_, N, F, p_.vector_eps}, st);
    kern::lc::launch_l2norm({anc_v_, 1, F, p_.vector_eps}, st);
    kern::lc::launch_cosine({anc_v_, out_v_, in_v_, scores_, scores_ + K, S, K, F, p_.logit_scale}, st);
}

void LilicorrCuda::enqueue(const float* logits, const float* hidden, const float* anchor, cudaStream_t st,
                           const std::function<void()>& mark) {
    auto mk = [&] {
        if (mark) mark();
    };
    const int S = (int)p_.slots(), K = (int)p_.top_k, N = (int)p_.nodes(), H = (int)p_.hidden;
    cuda_check(cudaMemsetAsync(nan_, 0, sizeof(uint32_t), st), "lc nan clear");
    kern::lc::launch_topk_feat({logits, feat_norm_w_, feat_norm_b_, cands_, feats_, nan_, part_val_, part_id_, part_mx_,
                                part_z_, emb_.vocab, S, K},
                               st);
    mk();
    linear({pass_proj_, hidden, pass_, S}, st);
    linear({context_proj_, anchor, anchor_h_, 1}, st);
    linear({feat_up_, feats_, fh_, N, true, false}, st);
    linear({feat_down_, fh_, fout_, N}, st);
    float* gathered = token_proj_.w ? tok_emb_ : x_;
    k_lc_gather<<<dim3((unsigned)((p_.n_embd + 255) / 256), (unsigned)N), 256, 0, st>>>(emb_, cands_, (int)p_.n_embd,
                                                                                        gathered);
    if (token_proj_.w) linear({token_proj_, tok_emb_, x_, N}, st);
    kern::lc::launch_combine({x_, pass_, fout_, slot_emb_, rank_emb_, S, K, H}, st);
    mk();
    for (const Layer& L : layers_) run_layer(L, st);
    mk();
    score(st);
    mk();
    cuda_check(cudaMemcpyAsync(h_scores_.as<float>(), scores_, n_scores_ * sizeof(float), cudaMemcpyDeviceToHost, st),
               "lc scores d2h");
    cuda_check(cudaMemcpyAsync(h_cands_.as<int32_t>(), cands_, (size_t)N * sizeof(int32_t), cudaMemcpyDeviceToHost, st),
               "lc cands d2h");
    cuda_check(cudaMemcpyAsync(h_nan_.as<uint32_t>(), nan_, sizeof(uint32_t), cudaMemcpyDeviceToHost, st),
               "lc nan d2h");
}

void LilicorrCuda::fetch(ref::LiLiCorrLattice& out) const {
    const int S = (int)p_.slots(), K = (int)p_.top_k, N = (int)p_.nodes();
    if (*h_nan_.as<uint32_t>() > 0) tona::nan::report("LiLiCorr CUDA logits", *h_nan_.as<uint32_t>());
    const float* sc = h_scores_.as<float>();
    out.slots = S, out.top_k = K;
    out.candidates.assign(h_cands_.as<int32_t>(), h_cands_.as<int32_t>() + N);
    out.first_scores.assign(sc, sc + K);
    out.trans_scores.assign(sc + K, sc + n_scores_);
    ref::LiLiCorr::greedy_walk(out);
}

}  // namespace tona::cuda
