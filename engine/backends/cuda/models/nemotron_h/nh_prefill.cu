// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <stdexcept>
#include <string>

#include "backends/cuda/gemm/dense_gemm.h"
#include "backends/cuda/kernels/draft_ops.h"
#include "backends/cuda/kernels/nh_ops.h"
#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/kernels/prefill_ops.h"
#include "backends/cuda/kernels/scan/mamba_ssd.h"
#include "backends/cuda/models/nemotron_h/nh_draft_plan.h"
#include "backends/cuda/models/nemotron_h/nh_prefill.h"
#include "backends/cuda/token_check.h"
#include "base/env.h"

namespace tona::cuda {

namespace {

constexpr int kNhStageBatch = 8;

struct NhPoolCarver {
    uint8_t* base = nullptr;
    size_t cap = 0;
    size_t off = 0;
    template <typename T>
    T* take(size_t count) {
        off = (off + 255) & ~size_t{255};
        const size_t bytes = count * sizeof(T);
        if (off + bytes > cap) throw std::runtime_error("CUDA nemotron_h_moe prefill: workspace pool overflow");
        T* p = reinterpret_cast<T*>(base + off);
        off += bytes;
        return p;
    }
};

void validate_prefill_taps(const NhPrefillTaps* taps, uint32_t n_layer) {
    if (!taps) return;
    if (!taps->feat || !taps->layers) throw std::runtime_error("CUDA nemotron_h prefill: invalid feature taps");
    nh_check_target_layers(*taps->layers, n_layer);
}

}  // namespace

void NhPrefillEngine::bind_workspace(uint8_t* base, size_t cap) {
    const size_t T = static_cast<size_t>(chunk_size_);
    const size_t d = h_.d;
    const size_t lat = h_.latent ? h_.latent : d;
    const Mamba2Dims md = h_.mamba2();
    const size_t in_dim = md.in_proj_dim();
    const size_t conv_dim = md.conv_dim();
    const size_t aq = static_cast<size_t>(h_.n_head) * h_.head_dim;
    const size_t akv = static_cast<size_t>(max_nkv_) * h_.head_dim;
    const size_t max_eff = w_.plan().max_expert_ff;
    const size_t max_in =
        std::max({d, static_cast<size_t>(md.inner), aq, static_cast<size_t>(h_.shexp_ff), max_eff, lat});
    const size_t max_w = nh_prefill_max_w_elems(h_, w_.plan().max_expert_ff, max_nkv_);
    NhPoolCarver c{base, cap, 0};
    m_.toks = c.take<int32_t>(T);
    m_.step = c.take<uint8_t>(64);
    m_.nan = c.take<int>(1);
    m_.R = c.take<float>(T * d);
    m_.xn = c.take<float>(T * d);
    m_.xn16 = c.take<__half>(T * d);
    w_f16_elems_ = max_w;
    a_f16_elems_ = T * max_in;
    m_.w_f16 = c.take<__half>(max_w);
    m_.a_f16 = c.take<__half>(T * max_in);
    if (stage_.configured()) {
        // The cold KV cells of the layer being run live from before the layer to after it: outside the phases
        uint8_t* k = c.take<uint8_t>(stage_.spec().k_bytes());
        stage_.place(k, c.take<uint8_t>(stage_.spec().v_bytes()));
    }
    const size_t ph_off = c.off;

    // Phase A (Mamba-2)
    c.off = ph_off;
    m_.zxbcdt = c.take<float>(T * in_dim);
    m_.conv_out = c.take<float>(T * conv_dim);
    m_.ssm_y = c.take<float>(T * md.inner);

    // Phase B (Attention)
    c.off = ph_off;
    m_.at_q = c.take<float>(T * aq);
    m_.at_out = c.take<float>(T * aq);
    m_.at_k = c.take<float>(T * akv);
    m_.at_v = c.take<float>(T * akv);

    // Phase C (Latent MoE)
    c.off = ph_off;
    const size_t moe_out = std::max({d, lat, max_eff, static_cast<size_t>(h_.shexp_ff)});
    const size_t max_nu = w_.plan().max_n_used;
    m_.sh_down = c.take<float>(T * d);
    m_.xl = c.take<float>(T * lat);
    m_.xl16 = c.take<__half>(T * lat);
    m_.moe_acc = c.take<int64_t>(T * lat);
    m_.y_lat = c.take<float>(T * lat);
    y0_elems_ = std::max(T * moe_out, size_t{32} * 4096);
    m_.y0 = c.take<float>(y0_elems_);
    m_.router = c.take<float>(T * h_.n_expert_max);
    m_.exp_ids = c.take<int>(T * max_nu);
    m_.exp_w = c.take<float>(T * max_nu);
    m_.all_idx = c.take<int32_t>(T * max_nu);
    m_.all_w = c.take<float>(T * max_nu);
    uint8_t* stg = c.take<uint8_t>(2 * kNhStageBatch * stage_exp_stride_);
    m_.stage_raw[0] = stg;
    m_.stage_raw[1] = stg + kNhStageBatch * stage_exp_stride_;
}

NhPrefillEngine::NhPrefillEngine(const NemotronHMoeModel& m, const NhWeights& w, int chunk_size, int64_t max_ctx,
                                 cudaStream_t st, const ColdStageSpec& stage)
    : w_(w), h_(m.hp()), chunk_size_(chunk_size), max_ctx_(max_ctx) {
    stage_.set(stage);
    nh_check_shapes(h_, w_.plan(), compute_nh_seq_layout(h_, m.layers()));
    if (chunk_size_ <= 0) return;
    tap_.open(static_cast<int>(h_.n_layer), static_cast<int>(h_.d));
    mamba_idx_map_.assign(h_.n_layer, 0);
    attn_idx_map_.assign(h_.n_layer, 0);
    uint32_t mi = 0, ai = 0;
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        if (m.layers()[l].kind == BoltBlockKind::Mamba2) {
            mamba_idx_map_[l] = mi++;
        } else if (m.layers()[l].kind == BoltBlockKind::Attention) {
            attn_idx_map_[l] = ai++;
            max_nkv_ = std::max(max_nkv_, m.layers()[l].n_kv);
        }
    }
    size_t max_up_eb = 0;
    size_t max_down_eb = 0;
    for (uint32_t blk : w_.moe_blocks()) {
        const NhDevMoe& dm = w_.layers()[blk].moe;
        max_up_eb = std::max(max_up_eb, static_cast<size_t>(dm.up_exps.exp_bytes));
        max_down_eb = std::max(max_down_eb, static_cast<size_t>(dm.down_exps.exp_bytes));
    }
    stage_down_off_ = nh_align256(max_up_eb);
    stage_exp_stride_ = nh_align256(stage_down_off_ + max_down_eb);

    size_t need_pool = estimate_nh_prefill_pool_bytes(h_, chunk_size_, w_.plan().max_exp_bytes, w_.plan().max_expert_ff,
                                                      w_.plan().max_n_used, max_nkv_);
    if (stage_.configured()) {
        // The scratch is the loan's: never a separate allocation the plan did not count
        const size_t with_stage = need_pool + stage_.spec().bytes() + 512;
        if (w_.borrow_ptr() && w_.borrow_bytes() >= with_stage) {
            need_pool = with_stage;
            stage_.log_choice();
        } else {
            std::fprintf(stderr,
                         "CUDA nemotron_h_moe: cold KV staging for the prefill is off: the pool with it (%.0f MiB) "
                         "does not fit the loan\n",
                         static_cast<double>(with_stage) / 1048576.0);
            stage_.drop();
        }
    }
    if (w_.borrow_ptr() && w_.borrow_bytes() >= need_pool) {
        borrow_ = true;
        bind_workspace(static_cast<uint8_t*>(w_.borrow_ptr()), w_.borrow_bytes());
        alloc_bytes_ = 0;
    } else {
        pool_.alloc(need_pool);
        bind_workspace(pool_.as<uint8_t>(), pool_.bytes());
        alloc_bytes_ = pool_.bytes();
    }
    const size_t max_nu = static_cast<size_t>(chunk_size_) * std::max<uint32_t>(1, w_.plan().max_n_used);
    h_exp_ids_.alloc(max_nu * sizeof(int));
    h_exp_w_.alloc(max_nu * sizeof(float));
    h_all_idx_.alloc(max_nu * sizeof(int32_t));
    h_all_w_.alloc(max_nu * sizeof(float));
    buckets_.resize(h_.n_expert_max);
    own_moe_ = env::integer("TONA_CUDA_OWN_MOE", 1) != 0;
    if (own_moe_) gx_.init(max_nu, w_.plan().max_expert_ff, h_.n_expert_max);
    cuda_check(cudaEventCreateWithFlags(&ev_moe_start_, cudaEventDisableTiming), "nh pf ev_moe_start");
    for (int i = 0; i < kExpertStreams; ++i) {
        cuda_check(cudaEventCreateWithFlags(&ev_moe_done_[i], cudaEventDisableTiming), "nh pf ev_moe_done");
    }
    for (int i = 0; i < 2; ++i) {
        cuda_check(cudaEventCreateWithFlags(&ev_stage_[i], cudaEventDisableTiming), "nh pf ev_stage");
        cuda_check(cudaEventCreateWithFlags(&ev_free_[i], cudaEventDisableTiming), "nh pf ev_free");
    }
    (void)st;
}

NhPrefillEngine::~NhPrefillEngine() {
    (void)cudaStreamSynchronize(copy_stream_.get());
    for (int i = 0; i < kExpertStreams; ++i) {
        (void)cudaStreamSynchronize(moe_streams_[i].get());
        if (ev_moe_done_[i]) cudaEventDestroy(ev_moe_done_[i]);
    }
    if (ev_moe_start_) cudaEventDestroy(ev_moe_start_);
    for (int i = 0; i < 2; ++i) {
        if (ev_stage_[i]) cudaEventDestroy(ev_stage_[i]);
        if (ev_free_[i]) cudaEventDestroy(ev_free_[i]);
    }
}

void NhPrefillEngine::gemm_raw(const RawMat& rm, const __half* x_f16, float* y_f32, int m_tok, cudaStream_t st) {
    dense_gemm_fp8({rm.type, rm.ptr, rm.row_bytes, rm.out_rows, rm.k}, x_f16, y_f32, m_tok, st,
                   {m_.w_f16, w_f16_elems_ * sizeof(__half), chunk_size_});
}

void NhPrefillEngine::gemm_mat(const DevMat& mat, const __half* x_f16, float* y_f32, int m_tok, cudaStream_t st) {
    gemm_raw({mat.type, mat.ptr(), mat.row_bytes, static_cast<int>(mat.out_rows), static_cast<int>(mat.k)}, x_f16,
             y_f32, m_tok, st);
}

void NhPrefillEngine::run_mamba_layer(NhSeqState& seq, uint32_t l, uint32_t m_idx, int n_tok, cudaStream_t st) {
    const NhDevMamba& sm = w_.layers()[l].ssm;
    const Mamba2Dims md = h_.mamba2();
    const int d = static_cast<int>(h_.d);
    const int inner = static_cast<int>(md.inner);
    const int conv_dim = static_cast<int>(md.conv_dim());
    const int in_dim = static_cast<int>(md.in_proj_dim());
    const int heads = static_cast<int>(md.heads);

    gemm_mat(sm.in_proj, m_.xn16, m_.zxbcdt, n_tok, st);
    prof_.mark(st, "mb_gemm_in");
    kern::MambaConvArgs ca{m_.zxbcdt,
                           sm.conv1d.as<float>(),
                           sm.conv1d_bias.as<float>(),
                           seq.live.conv[m_idx],
                           m_.conv_out,
                           inner,
                           conv_dim,
                           in_dim,
                           static_cast<int>(md.conv),
                           n_tok,
                           sm.in_scale};
    if (n_tok >= 32) {
        kern::k_mamba_conv_silu_batch<<<dim3((conv_dim + 255) / 256, n_tok), 256, 0, st>>>(ca);
        kern::k_mamba_conv_save_state<<<(conv_dim + 255) / 256, 256, 0, st>>>(ca);
    } else {
        kern::k_mamba_conv_silu<<<(conv_dim + 255) / 256, 256, 0, st>>>(ca);
    }
    prof_.mark(st, "mb_conv");

    kern::MambaScanArgs sa{m_.conv_out,
                           m_.zxbcdt,
                           sm.dt_bias.as<float>(),
                           sm.a.as<float>(),
                           sm.dskip.as<float>(),
                           seq.live.ssm[m_idx],
                           m_.ssm_y,
                           inner,
                           heads,
                           static_cast<int>(h_.ssm_head_dim()),
                           static_cast<int>(md.state),
                           static_cast<int>(md.groups),
                           conv_dim,
                           in_dim,
                           inner + conv_dim,
                           n_tok,
                           sm.in_scale};
    kern::launch_mamba_prefill_scan(sa, st);
    prof_.mark(st, "mb_scan");

    kern::MambaGateNormArgs ga{m_.ssm_y, m_.zxbcdt,  sm.norm.as<float>(), m_.a_f16, inner, static_cast<int>(md.groups),
                               in_dim,   h_.rms_eps, sm.in_scale};
    kern::k_mamba_gate_gnorm<<<dim3(md.groups, n_tok), 256, 0, st>>>(ga);
    prof_.mark(st, "mb_gate");
    gemm_mat(sm.out_proj, m_.a_f16, m_.xn, n_tok, st);
    kern::k_add_scaled<<<(n_tok * d + 255) / 256, 256, 0, st>>>(m_.R, m_.xn, sm.out_scale, n_tok * d);
    prof_.mark(st, "mb_gemm_out");
}

void NhPrefillEngine::run_attn_layer(NhSeqState& seq, uint32_t l, uint32_t a_idx, int n_tok, int64_t pos0,
                                     cudaStream_t st) {
    const NhDevAttn& at = w_.layers()[l].attn;
    const int d = static_cast<int>(h_.d);
    const int nh = static_cast<int>(h_.n_head);
    const int nkv = static_cast<int>(at.n_kv);
    const int hd = static_cast<int>(h_.head_dim);
    const int aq = nh * hd;

    gemm_mat(at.q, m_.xn16, m_.at_q, n_tok, st);
    gemm_mat(at.k, m_.xn16, m_.at_k, n_tok, st);
    gemm_mat(at.v, m_.xn16, m_.at_v, n_tok, st);
    tap_fault_queries(m_.at_q, n_tok * aq, st);

    kern::StepParams sp{};
    sp.pos = static_cast<int32_t>(pos0);
    sp.nb = n_tok;
    cuda_check(cudaMemcpyAsync(m_.step, &sp, sizeof(sp), cudaMemcpyHostToDevice, st), "nh pf step");
    kern::KvStorePlainArgs ka{m_.at_k,
                              m_.at_v,
                              seq.kv_k[a_idx].as<__half>(),
                              seq.kv_v[a_idx].as<__half>(),
                              static_cast<const kern::StepParams*>(m_.step),
                              nkv,
                              hd};
    bind_cold(seq, a_idx, ka);
    kern::k_kv_store_plain<<<dim3(nkv, n_tok), 128, 0, st>>>(ka);

    if (hd == 128) {
        kern::AttnPrefillArgs pa{m_.at_q,
                                 seq.kv_k[a_idx].as<__half>(),
                                 seq.kv_v[a_idx].as<__half>(),
                                 m_.at_out,
                                 nh,
                                 nkv,
                                 hd,
                                 static_cast<int>(pos0),
                                 n_tok};
        bind_cold(seq, a_idx, pa);
        kern::launch_gqa_prefill_tc_128(pa, st);
    } else {
        kern::AttnDecodeArgs da{m_.at_q,
                                seq.kv_k[a_idx].as<__half>(),
                                seq.kv_v[a_idx].as<__half>(),
                                static_cast<const kern::StepParams*>(m_.step),
                                nullptr,
                                nullptr,
                                m_.at_out,
                                nh,
                                nkv,
                                hd,
                                n_tok};
        bind_cold(seq, a_idx, da);
        kern::k_gqa_plain_gen<<<dim3(nh, n_tok), 32, 0, st>>>(da);
    }
    const int total_aq = n_tok * aq;
    kern::k_f32_to_f16<<<(total_aq + 255) / 256, 256, 0, st>>>(m_.at_out, m_.a_f16, total_aq);
    gemm_mat(at.o, m_.a_f16, m_.xn, n_tok, st);
    kern::k_add_scaled<<<(n_tok * d + 255) / 256, 256, 0, st>>>(m_.R, m_.xn, 1.0f, n_tok * d);
}

void NhPrefillEngine::tap_features(const NhPrefillTaps& t, uint32_t l, int nt, int64_t pos0, cudaStream_t st) {
    const int d = static_cast<int>(h_.d);
    const int first = static_cast<int>(std::max<int64_t>(0, t.base - pos0));
    if (first >= nt) return;
    for (size_t k = 0; k < t.layers->size(); ++k) {
        if ((*t.layers)[k] != static_cast<int64_t>(l)) continue;
        kern::FeatTapArgs a{
            m_.R, t.feat, nt, d, static_cast<int>(k), static_cast<int>(t.layers->size()), first, pos0 + first - t.base};
        kern::k_feat_tap<<<dim3((d + 255) / 256, nt - first), 256, 0, st>>>(a);
    }
}

// A virtual id is a row of the image encoder, never an index into the table (core/image_rows.h)
void NhPrefillEngine::check_prompt_ids(const NhPrefillRunReq& req) const {
    for (int i = 0; i < req.n; ++i) {
        if (!(req.rows && backend::is_virtual_token(req.tokens[i])))
            check_token_ids(req.tokens + i, 1, h_.vocab, "CUDA nemotron_h prefill");
    }
}

void NhPrefillEngine::embed_chunk(const NhPrefillRunReq& req, int off, int nt, cudaStream_t st) {
    const int d = static_cast<int>(h_.d);
    const DevMat& emb = w_.tok_embd();
    const int32_t* chunk = req.tokens + off;
    if (req.rows) {  // the table lookup of a virtual id reads row 0; the row of the image replaces it
        host_toks_.assign(chunk, chunk + nt);
        for (int32_t& t : host_toks_) t = backend::is_virtual_token(t) ? 0 : t;
        chunk = host_toks_.data();
    }
    cuda_check(cudaMemcpyAsync(m_.toks, chunk, static_cast<size_t>(nt) * sizeof(int32_t), cudaMemcpyHostToDevice, st),
               "nh pf toks");
    kern::k_embed_batch<<<dim3((d + 255) / 256, nt), 256, 0, st>>>(
        {emb.ptr(), emb.type, emb.row_bytes, d, m_.toks, nt, m_.R});
    if (!req.rows) return;
    for (int i = 0; i < nt; ++i) {
        if (!backend::is_virtual_token(req.tokens[off + i])) continue;
        // Pageable source: the copy is staged before the call returns, so the row may be replaced afterwards
        cuda_check(cudaMemcpyAsync(m_.R + static_cast<size_t>(i) * d, backend::image_row(req.rows, req.tokens[off + i]),
                                   static_cast<size_t>(d) * sizeof(float), cudaMemcpyHostToDevice, st),
                   "nh pf image row");
    }
}

// Block l over a chunk of nt tokens at pos0: the norm, then the Mamba-2, attention or MoE block
void NhPrefillEngine::run_block(const NhPrefillRunReq& req, uint32_t l, int nt, int64_t pos0, cudaStream_t st) {
    const int d = static_cast<int>(h_.d);
    const NhDevLayer& dl = w_.layers()[l];
    if (req.taps) tap_features(*req.taps, l, nt, pos0, st);
    kern::k_rmsnorm_to_f16<<<nt, 256, 0, st>>>(m_.R, dl.attn_norm.as<float>(), m_.xn16, m_.xn, d, h_.rms_eps);
    prof_.mark(st, "norm");
    if (dl.kind == BoltBlockKind::Mamba2) {
        run_mamba_layer(*req.seq, l, mamba_idx_map_[l], nt, st);
    } else if (dl.kind == BoltBlockKind::Attention) {
        stage_.begin(*req.seq, attn_idx_map_[l], pos0, nt, st);
        run_attn_layer(*req.seq, l, attn_idx_map_[l], nt, pos0, st);
        stage_.end(*req.seq, attn_idx_map_[l], st);
        prof_.mark(st, "attention");
    } else {
        run_moe_layer(l, nt, req.offload, st);
        prof_.mark(st, "moe");
    }
    tap_layer_rows(tap_, static_cast<int>(l), {pos0, nt, d, m_.R}, st);
}

void NhPrefillEngine::run(const NhPrefillRunReq& req, cudaStream_t st) {
    if (req.n <= 0) return;
    if (req.seq->pending_nb != 0) throw std::logic_error("CUDA nemotron_h_moe: prefill with uncommitted pass");
    check_prompt_ids(req);
    validate_prefill_taps(req.taps, h_.n_layer);
    if (borrow_ && req.offload && w_.borrow_layers() > 0) req.offload->evict_tail_layers(w_.borrow_layers());
    if (req.nll) req.nll->assign(req.n > 1 ? req.n - 1 : 0, 0.0f);
    backend::PrefillYieldState ys = req.yield ? backend::make_yield_state(*req.yield) : backend::PrefillYieldState{};
    stage_.reset(st);
    for (int off = 0; off < req.n; off += chunk_size_) {
        stop_prefill_if_asked(req.stop, st, "nh pf abort sync");
        const int nt = std::min(chunk_size_, req.n - off);
        const int64_t pos0 = req.seq->pos;
        embed_chunk(req, off, nt, st);
        prof_.begin_pass(st);
        for (uint32_t l = 0; l < h_.n_layer; ++l) {
            run_block(req, l, nt, pos0, st);
            yield_after_layer(req, ys, l, nt, st);
        }
        prof_.end_pass(st, nt);
        if (req.nll) compute_chunk_nll(nt, off, req.n, req.tokens, *req.nll, st);
        stage_.barrier(st);  // every cold cell of the chunk is in the host buffer before the position moves on
        for (int i = 0; i < nt; ++i) req.seq->tokens.push_back(req.tokens[off + i]);
        req.seq->pos += nt;
        yield_after_chunk(req, ys, off + nt < req.n, st);
    }
    cuda_check(cudaStreamSynchronize(st), "nh pf sync");
    tap_.done();
    prof_.report(("bolt n=" + std::to_string(req.n)).c_str());
}

}  // namespace tona::cuda
