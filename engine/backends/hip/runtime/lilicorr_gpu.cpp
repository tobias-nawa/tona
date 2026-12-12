// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host orchestration for the standalone GPU LiLiCorr scorer (gpu/lilicorr_gpu.h) and Mega::fetch_draft dispatch.
#include "backends/hip/runtime/lilicorr_gpu.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <format>
#include <stdexcept>

#include "backends/hip/runtime/alloc_trace.h"
#include "backends/hip/runtime/mega.h"
#include "backends/hip/runtime/mega_util.h"
#include "base/env.h"
#include "base/nan_guard.h"
#include "base/progress.h"
#include "gguf/quant.h"

namespace tona::gpu {

MegaDraftData::MegaDraftData() = default;
MegaDraftData::~MegaDraftData() = default;

namespace {

constexpr int64_t kMaxGpuTopK = 16;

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
    if (p.block_size < 2 || p.top_k <= 0 || p.top_k > kMaxGpuTopK || p.heads <= 0 || p.hidden % p.heads != 0)
        throw std::runtime_error("gpu::LiLiCorrGpu: unsupported LiLiCorr dimensions");
    return p;
}

}  // namespace

void* LiLiCorrGpu::dev_alloc(size_t bytes, size_t& vram_bytes) {
    void* p = nullptr;
    HIPCHECK(trace::dev_malloc(&p, bytes + 64));
    dev_allocs_.push_back(p);
    HIPCHECK(hipMemset(p, 0, bytes + 64));
    vram_bytes += bytes;
    return p;
}

float* LiLiCorrGpu::upload_f32_vec(const std::vector<float>& v, size_t& vram_bytes) {
    const size_t bytes = v.size() * sizeof(float);
    auto* p = static_cast<float*>(dev_alloc(bytes, vram_bytes));
    HIPCHECK(hipMemcpy(p, v.data(), bytes, hipMemcpyHostToDevice));
    return p;
}

lc::Linear LiLiCorrGpu::upload_linear(Binder& b, const std::string& prefix, int64_t in_dim, int64_t out_dim,
                                      size_t& vram_bytes) {
    lc::Linear L;
    const T w = b.need(prefix + ".weight", {(uint64_t)in_dim, (uint64_t)out_dim});
    const T bias = b.need(prefix + ".bias", {(uint64_t)out_dim});
    progress::add((double)w->bytes + (double)bias->bytes);
    L.in = in_dim, L.out = out_dim;
    L.bias = upload_f32_vec(dequant_host(*bias), vram_bytes);
    if (const T s = b.optional(prefix + ".scale", {1})) L.scale = dequant_host(*s)[0];
    if (w->type == 40 && in_dim % 64 == 0) {
        L.type = w->type;
        void* p = dev_alloc(w->bytes, vram_bytes);
        HIPCHECK(hipMemcpy(p, w->data, w->bytes, hipMemcpyHostToDevice));
        L.w = p;
    } else {
        // Store dense F32/other linear weights as FP16 in VRAM (halves bandwidth and matches WMMA FP16 input)
        L.type = 1;
        const std::vector<float> f32 = dequant_host(*w);
        std::vector<uint16_t> f16(f32.size());
        for (size_t i = 0; i < f32.size(); i++) f16[i] = fp32_to_fp16(f32[i]);
        void* p = dev_alloc(f16.size() * sizeof(uint16_t), vram_bytes);
        HIPCHECK(hipMemcpy(p, f16.data(), f16.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        L.w = p;
    }
    return L;
}

void LiLiCorrGpu::alloc_scratch(size_t& vram_bytes) {
    const int64_t S = p_.slots(), K = p_.top_k, N = p_.nodes(), H = p_.hidden, D = p_.n_embd, F = p_.factor_dim;
    auto df = [&](size_t n) { return static_cast<float*>(dev_alloc(n * sizeof(float), vram_bytes)); };
    d_cands_ = static_cast<int32_t*>(dev_alloc((size_t)N * sizeof(int32_t), vram_bytes));
    d_nan_ = static_cast<uint32_t*>(dev_alloc(sizeof(uint32_t), vram_bytes));
    const size_t part_k = (size_t)S * lc::kTopkSplits * (size_t)K;
    const size_t part_s = (size_t)S * lc::kTopkSplits;
    d_part_val_ = df(part_k);
    d_part_id_ = static_cast<int32_t*>(dev_alloc(part_k * sizeof(int32_t), vram_bytes));
    d_part_mx_ = static_cast<double*>(dev_alloc(part_s * sizeof(double), vram_bytes));
    d_part_z_ = static_cast<double*>(dev_alloc(part_s * sizeof(double), vram_bytes));
    d_feats_ = df((size_t)N * 5);
    d_tok_emb_ = df((size_t)N * D);
    d_x_ = df((size_t)N * H);
    d_pass_ = df((size_t)S * H);
    d_fh_ = df((size_t)N * H);
    d_fout_ = df((size_t)N * H);
    d_anchor_ = df((size_t)H);
    d_norm_ = df((size_t)N * H);
    d_qkv_ = df((size_t)N * 3 * H);
    d_ctx_ = df((size_t)N * H);
    d_mlp_ = df((size_t)N * p_.mlp_hidden);
    d_xhat_ = df((size_t)N * H);
    d_ahat_ = df((size_t)H);
    d_fac_in_ = df((size_t)N * 3 * H);
    d_fac_ = df((size_t)N * H);
    d_out_v_ = df((size_t)N * F);
    d_in_v_ = df((size_t)N * F);
    d_anc_v_ = df((size_t)F);
    const size_t n_scores = (size_t)(K + (S - 1) * K * K);
    d_first_ = df(n_scores);
    d_trans_ = d_first_ + K;

    auto halloc = [&](size_t bytes) {
        void* p = nullptr;
        HIPCHECK(trace::host_malloc(&p, bytes + 64, hipHostMallocDefault));
        host_allocs_.push_back(p);
        return p;
    };
    h_cands_ = static_cast<int32_t*>(halloc((size_t)N * sizeof(int32_t)));
    h_nan_ = static_cast<uint32_t*>(halloc(sizeof(uint32_t)));
    h_tok_emb_ = static_cast<float*>(halloc((size_t)N * (size_t)D * sizeof(float)));
    h_scores_ = static_cast<float*>(halloc(n_scores * sizeof(float)));
}

LiLiCorrGpu::LiLiCorrGpu(const Gguf& draft, const ModelBase& target, size_t& vram_bytes)
    : target_(target), p_(read_params(draft)) {
    try {
        Binder b(draft, "LiLiCorrGpu");
        const int64_t S = p_.slots(), K = p_.top_k, N = p_.nodes(), H = p_.hidden, D = p_.n_embd;
        if (H != D) token_proj_ = upload_linear(b, "lilicorr.token_proj", D, H, vram_bytes);
        pass_hidden_proj_ = upload_linear(b, "lilicorr.pass_hidden_proj", D, H, vram_bytes);
        context_proj_ = upload_linear(b, "lilicorr.context_proj", D, H, vram_bytes);

        const std::string fp = std::format("blk.{}.", p_.n_layer_base + p_.layers);
        feat_norm_w_ = upload_f32_vec(dequant_host(*b.need(fp + "ffn_norm.weight", {5})), vram_bytes);
        feat_norm_b_ = upload_f32_vec(dequant_host(*b.need(fp + "ffn_norm.bias", {5})), vram_bytes);
        feat_up_ = upload_linear(b, fp + "ffn_up", 5, H, vram_bytes);
        feat_down_ = upload_linear(b, fp + "ffn_down", H, H, vram_bytes);

        slot_emb_ = upload_f32_vec(dequant_host(*b.need("lilicorr.slot_embedding.weight", {(uint64_t)H, (uint64_t)S})),
                                   vram_bytes);
        rank_emb_ = upload_f32_vec(dequant_host(*b.need("lilicorr.rank_embedding.weight", {(uint64_t)H, (uint64_t)K})),
                                   vram_bytes);
        attn_bias_ = upload_f32_vec(
            dequant_host(*b.need("lilicorr.attention_bias.bias", {(uint64_t)N, (uint64_t)N, (uint64_t)p_.heads})),
            vram_bytes);

        layers_.resize((size_t)p_.layers);
        for (int64_t i = 0; i < p_.layers; i++) {
            Layer& L = layers_[(size_t)i];
            const std::string bp = std::format("blk.{}.", p_.n_layer_base + i);
            L.attn_norm = upload_f32_vec(dequant_host(*b.need(bp + "attn_norm.weight", {(uint64_t)H})), vram_bytes);
            L.ffn_norm = upload_f32_vec(dequant_host(*b.need(bp + "ffn_norm.weight", {(uint64_t)H})), vram_bytes);
            L.in_proj = upload_linear(b, std::format("lilicorr.layers.{}.attn.in_proj", i), H, 3 * H, vram_bytes);
            L.out_proj = upload_linear(b, bp + "attn_output", H, H, vram_bytes);
            L.ffn_up = upload_linear(b, bp + "ffn_up", H, p_.mlp_hidden, vram_bytes);
            L.ffn_down = upload_linear(b, bp + "ffn_down", p_.mlp_hidden, H, vram_bytes);
        }

        out_norm_ = upload_f32_vec(dequant_host(*b.need("lilicorr.output_norm.weight", {(uint64_t)H})), vram_bytes);
        anchor_norm_ = upload_f32_vec(dequant_host(*b.need("lilicorr.anchor_norm.weight", {(uint64_t)H})), vram_bytes);
        factor_in_ = upload_linear(b, "lilicorr.factor_input_proj", 3 * H, H, vram_bytes);
        out_head_ = upload_linear(b, "lilicorr.out_head", H, p_.factor_dim, vram_bytes);
        in_head_ = upload_linear(b, "lilicorr.in_head", H, p_.factor_dim, vram_bytes);
        anchor_out_head_ = upload_linear(b, "lilicorr.anchor_out_head", H, p_.factor_dim, vram_bytes);
        alloc_scratch(vram_bytes);
        HIPCHECK(hipEventCreateWithFlags(&ev_cands_, hipEventDisableTiming));
    } catch (...) {
        release();
        throw;
    }
}

LiLiCorrGpu::~LiLiCorrGpu() { release(); }

void LiLiCorrGpu::release() noexcept {
    if (ev_cands_) (void)hipEventDestroy(ev_cands_), ev_cands_ = nullptr;
    for (void* p : dev_allocs_) (void)trace::dev_free(p);
    dev_allocs_.clear();
    for (void* p : host_allocs_) (void)trace::host_free(p);
    host_allocs_.clear();
}

void LiLiCorrGpu::lookup_token_embeddings(int64_t n) const {
    const TensorInfo& emb = *target_.embedding_table();
    const int64_t D = p_.n_embd;
    const int64_t rb = type_row_bytes(emb.type, D);
#pragma omp parallel for schedule(static) if (n >= 8)
    for (int64_t i = 0; i < n; i++)
        dequantize_row(emb.type, emb.data + (int64_t)h_cands_[i] * rb, h_tok_emb_ + i * D, D);
}

void LiLiCorrGpu::run_layer(const Layer& L, hipStream_t st) {
    const int N = (int)p_.nodes(), H = (int)p_.hidden;
    lc::launch_rmsnorm({d_x_, L.attn_norm, d_norm_, N, H, p_.rms_eps}, st);
    lc::launch_linear({L.in_proj, d_norm_, d_qkv_, N}, st);
    lc::launch_attn({d_qkv_, attn_bias_, d_ctx_, N, H, (int)p_.heads}, st);
    lc::launch_linear({L.out_proj, d_ctx_, d_x_, N, false, true}, st);

    lc::launch_rmsnorm({d_x_, L.ffn_norm, d_norm_, N, H, p_.rms_eps}, st);
    lc::launch_linear({L.ffn_up, d_norm_, d_mlp_, N, true, false}, st);
    lc::launch_linear({L.ffn_down, d_mlp_, d_x_, N, false, true}, st);
}

void LiLiCorrGpu::emit_post_emb(hipStream_t st) {
    const int S = (int)p_.slots(), K = (int)p_.top_k, N = (int)p_.nodes(), H = (int)p_.hidden, F = (int)p_.factor_dim;
    const size_t emb_bytes = (size_t)N * (size_t)p_.n_embd * sizeof(float);
    float* tok_dst = token_proj_.w ? d_tok_emb_ : d_x_;
    HIPCHECK(hipMemcpyAsync(tok_dst, h_tok_emb_, emb_bytes, hipMemcpyHostToDevice, st));
    if (token_proj_.w) lc::launch_linear({token_proj_, d_tok_emb_, d_x_, N}, st);
    lc::launch_combine({d_x_, d_pass_, d_fout_, slot_emb_, rank_emb_, S, K, H}, st);
    for (const Layer& L : layers_) run_layer(L, st);

    lc::launch_rmsnorm({d_x_, out_norm_, d_xhat_, N, H, p_.rms_eps}, st);
    lc::launch_rmsnorm({d_anchor_, anchor_norm_, d_ahat_, 1, H, p_.rms_eps}, st);
    lc::launch_factor_in({d_xhat_, d_ahat_, d_fac_in_, N, H}, st);
    lc::launch_linear({factor_in_, d_fac_in_, d_fac_, N, true, false}, st);
    lc::launch_linear({out_head_, d_fac_, d_out_v_, N}, st);
    lc::launch_linear({in_head_, d_fac_, d_in_v_, N}, st);
    lc::launch_linear({anchor_out_head_, d_ahat_, d_anc_v_, 1}, st);
    lc::launch_l2norm({d_out_v_, N, F, p_.vector_eps}, st);
    lc::launch_l2norm({d_in_v_, N, F, p_.vector_eps}, st);
    lc::launch_l2norm({d_anc_v_, 1, F, p_.vector_eps}, st);
    lc::launch_cosine({d_anc_v_, d_out_v_, d_in_v_, d_first_, d_trans_, S, K, F, p_.logit_scale}, st);
    const size_t n_scores = (size_t)K + (size_t)(S - 1) * (size_t)K * (size_t)K;
    HIPCHECK(hipMemcpyAsync(h_scores_, d_first_, n_scores * sizeof(float), hipMemcpyDeviceToHost, st));
}

void LiLiCorrGpu::fetch_scores(ref::LiLiCorrLattice& out, hipStream_t st) {
    const int S = (int)p_.slots(), K = (int)p_.top_k, N = (int)p_.nodes();
    const size_t n_scores = (size_t)K + (size_t)(S - 1) * (size_t)K * (size_t)K;
    HIPCHECK(hipStreamSynchronize(st));
    out.slots = S, out.top_k = K;
    out.candidates.assign(h_cands_, h_cands_ + N);
    out.first_scores.assign(h_scores_, h_scores_ + K);
    out.trans_scores.assign(h_scores_ + K, h_scores_ + n_scores);
    ref::LiLiCorr::greedy_walk(out);
}

void LiLiCorrGpu::run(const float* d_logits, const float* d_pass_hidden, const float* d_anchor_ctx, int64_t vocab,
                      ref::LiLiCorrLattice& out, hipStream_t st) {
    const int S = (int)p_.slots(), K = (int)p_.top_k, N = (int)p_.nodes();
    if (vocab < K) throw std::runtime_error("gpu::LiLiCorrGpu: vocabulary smaller than candidate_topk");
    HIPCHECK(hipMemsetAsync(d_nan_, 0, sizeof(uint32_t), st));
    lc::launch_topk_feat({d_logits, feat_norm_w_, feat_norm_b_, d_cands_, d_feats_, d_nan_, d_part_val_, d_part_id_,
                          d_part_mx_, d_part_z_, vocab, S, K},
                         st);
    HIPCHECK(hipMemcpyAsync(h_cands_, d_cands_, (size_t)N * sizeof(int32_t), hipMemcpyDeviceToHost, st));
    HIPCHECK(hipMemcpyAsync(h_nan_, d_nan_, sizeof(uint32_t), hipMemcpyDeviceToHost, st));
    HIPCHECK(hipEventRecord(ev_cands_, st));
    // Run pass_hidden, context, and feature MLP on GPU while CPU wakes on ev_cands_ to gather token embeddings
    lc::launch_linear({pass_hidden_proj_, d_pass_hidden, d_pass_, S}, st);
    lc::launch_linear({context_proj_, d_anchor_ctx, d_anchor_, 1}, st);
    lc::launch_linear({feat_up_, d_feats_, d_fh_, N, true, false}, st);
    lc::launch_linear({feat_down_, d_fh_, d_fout_, N}, st);
    HIPCHECK(hipEventSynchronize(ev_cands_));
    if (*h_nan_ > 0) tona::nan::report("LiLiCorr GPU logits", *h_nan_);

    lookup_token_embeddings(N);
    emit_post_emb(st);
    fetch_scores(out, st);
}

namespace {

void copy_if_present(float* dst, const float* src, size_t elems) {
    if (dst && src && elems > 0)
        HIPCHECK(hipMemcpyAsync(dst, src, elems * sizeof(float), hipMemcpyDeviceToHost, nullptr));
}

}  // namespace

// Logits and drafter head outputs of positions 1 ... nb - 1 of the block
void Mega::fetch_draft(int nb) {
    const bool use_gpu_lc = lilicorr_gpu_ && !lilicorr_cpu_;
    if (use_gpu_lc) {
        if (nb - 1 != (int)lilicorr_gpu_->params().slots())
            throw std::runtime_error(std::format("gpu::Mega: LiLiCorr expects block size {}, got {}",
                                                 lilicorr_gpu_->params().block_size, nb));
        const float* anchor_dev = danchor_ring_ + ((pos_ - 1) % danchor_ring_rows_) * h_.d;
        lilicorr_gpu_->run(dlog_ + h_.vocab, dhidden_ + h_.d, anchor_dev, h_.vocab, lilicorr_lat_, nullptr);
    }
    if (use_gpu_lc && !lilicorr_check_) return;
    const size_t n = (size_t)(nb - 1);
    copy_if_present(dlog_host_.data(), dlog_ + h_.vocab, n * h_.vocab);
    if (dgate_ && drank_ > 0) copy_if_present(dgate_host_.data(), dgate_ + drank_, n * (size_t)drank_);
    if (!dhidden_host_.empty()) copy_if_present(dhidden_host_.data(), dhidden_ + h_.d, n * h_.d);
    if (danchor_ring_ && !danchor_host_.empty())
        copy_if_present(danchor_host_.data(), danchor_ring_ + ((pos_ - 1) % danchor_ring_rows_) * h_.d, (size_t)h_.d);
}

bool Mega::draft_lilicorr_result(std::vector<int32_t>& tokens, std::vector<float>& probs) const {
    if (!lilicorr_gpu_ || lilicorr_cpu_ || lilicorr_lat_.tokens.empty()) return false;
    tokens = lilicorr_lat_.tokens;
    probs = lilicorr_lat_.probs;
    return true;
}

namespace lc {

void record_draft_prof(double backbone_ms, double scorer_ms) {
    static double sum_bb = 0.0, sum_sc = 0.0;
    static int64_t n = 0;
    sum_bb += backbone_ms;
    sum_sc += scorer_ms;
    const int64_t every = std::max<int64_t>(1, env::integer("TONA_MEGA_PROF_EVERY", 16));
    if (++n < every) return;
    std::fprintf(stderr, "DRAFT_PROF %lld drafts: dflash_backbone %.2f ms, lilicorr_scorer %.2f ms, total %.2f ms\n",
                 (long long)n, sum_bb / (double)n, sum_sc / (double)n, (sum_bb + sum_sc) / (double)n);
    sum_bb = 0.0, sum_sc = 0.0, n = 0;
}

}  // namespace lc

const ref::LiLiCorrLattice* Mega::draft_lilicorr_lattice() const {
    return (lilicorr_gpu_ && !lilicorr_cpu_ && !lilicorr_lat_.tokens.empty()) ? &lilicorr_lat_ : nullptr;
}

}  // namespace tona::gpu
