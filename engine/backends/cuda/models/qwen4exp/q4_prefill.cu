// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "backends/cuda/gemm/dense_gemm.h"
#include "backends/cuda/kernels/attn.h"
#include "backends/cuda/kernels/flash_attn_tc.h"
#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/kernels/prefill_ops.h"
#include "backends/cuda/kernels/q4_ops.h"
#include "backends/cuda/kernels/q4_qsa_score.h"
#include "backends/cuda/kernels/scan/dn_prefill.h"
#include "backends/cuda/models/qwen4exp/q4_prefill.h"
#include "base/env.h"
#include "core/host_logits.h"

namespace tona::cuda {

namespace {

const int kQ4StageBatch = q4_stage_batch();

size_t q4_pf_align(size_t v) { return (v + 255) & ~size_t{255}; }

// The queries and keys of a chunk; the queries carry the test fault of the attention scale (prefill_tap.h)
void launch_attn_prep(const kern::AttnPrepArgs& pa, int n_tok, cudaStream_t st) {
    kern::k_attn_prep_q<<<dim3(pa.n_head, n_tok), 256, 0, st>>>(pa);
    kern::k_attn_prep_kv<<<dim3(pa.n_kv, n_tok), 256, 0, st>>>(pa);
    tap_fault_queries(pa.q_out, n_tok * pa.n_head * pa.head_dim, st);
}

template <typename T>
T* q4_bump(uint8_t* base, size_t& off, size_t bytes) {
    T* p = base ? reinterpret_cast<T*>(base + off) : nullptr;
    off += q4_pf_align(bytes);
    return p;
}

}  // namespace

Q4PrefillEngine::Q4PrefillEngine(const Qwen4ExpModel& model, const Q4Weights& w, int chunk_size, int64_t max_ctx,
                                 cudaStream_t st, Q4PfPlan ring_plan)
    : model_(model), w_(w), h_(model.hp()), chunk_size_(chunk_size), ring_plan_(ring_plan) {
    stage_.set({ring_plan_.stage_cells, ring_plan_.stage_k_one, ring_plan_.stage_v_one, "qwen4exp"});
    (void)st;
    const uint32_t mtp_exp = w_.has_mtp_weights() ? w_.mtp().n_expert : 0u;
    const uint32_t mtp_used = w_.has_mtp_weights() ? w_.mtp().n_used : 0u;
    q4_check_runner_shapes(h_, w_.has_mtp_weights(), mtp_exp, mtp_used);
    tap_.open(static_cast<int>(h_.n_layer), static_cast<int>(h_.n_hc * h_.d));
    kern::upload_quant_tables();
    flash_tc_ = (env::integer("TONA_CUDA_FLASH_TC", 1) != 0);
    score_stride_ = static_cast<int>(std::max<int64_t>(1, max_ctx) / std::max<uint32_t>(1, h_.idx_block) + 1);
    max_cells_ = static_cast<int>(static_cast<uint64_t>(h_.idx_top_k) + h_.idx_block);
    dn_idx_map_.assign(h_.n_layer, 0);
    qsa_idx_map_.assign(h_.n_layer, 0);
    uint32_t dn_i = 0, qs_i = 0;
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        if (w_.layers()[l].is_qsa) {
            qsa_idx_map_[l] = qs_i++;
        } else {
            dn_idx_map_[l] = dn_i++;
        }
    }
    if (!available()) return;
    pipelined_ = ring_plan_.sweep > 1 && !w_.resident() && !env::integer("TONA_CUDA_PF_NOPIPE", 0);
    lane_.resize(pipelined_ ? static_cast<size_t>(std::max(2, ring_plan_.sweep)) : 1);
    alloc_buffers();
    buckets_.resize(h_.n_expert);
    ring_configure();
    own_moe_ = env::integer("TONA_CUDA_OWN_MOE", 1) != 0;
    gx_.set_mapped(pf_mapped_);
    // The activations of the grouped experts live in y0 and y1 (consecutive in the workspace, up to the router): the
    // per-expert path that uses them is not taken when the grouped one is
    if (own_moe_) {
        const bool alias = env::integer("TONA_CUDA_MOE_ALIAS", 1) != 0;
        gx_.init(static_cast<size_t>(chunk_size_) * h_.n_expert_used, h_.expert_ff, h_.n_expert,
                 alias ? m_.y0 : nullptr,
                 static_cast<size_t>(reinterpret_cast<uint8_t*>(m_.router) - reinterpret_cast<uint8_t*>(m_.y0)));
    }
}

Q4PrefillEngine::~Q4PrefillEngine() { (void)cudaStreamSynchronize(copy_stream_.get()); }

// The cold KV cells of the layer being run (kv_cold_stage.h) live from the start of a layer's pass over the sweep to
// its end, so they sit outside the phases
size_t Q4PrefillEngine::bump_stage(uint8_t* base, size_t off) {
    if (!stage_.configured()) return off;
    uint8_t* k = q4_bump<uint8_t>(base, off, stage_.spec().k_bytes());
    uint8_t* v = stage_.spec().v_one > 0 ? q4_bump<uint8_t>(base, off, stage_.spec().v_bytes()) : nullptr;
    stage_.place(k, v);
    return off;
}

size_t Q4PrefillEngine::bind_workspace(uint8_t* base) {
    const size_t T = static_cast<size_t>(chunk_size_);
    const size_t d = h_.d;
    const size_t hcd = static_cast<size_t>(h_.n_hc) * d;
    const size_t kd = h_.dn_k_dim();
    const size_t vd = h_.dn_v_dim();
    const size_t ch = 2 * kd + vd;
    const size_t aq = static_cast<size_t>(h_.n_head) * h_.head_dim;
    const size_t akv = static_cast<size_t>(h_.n_head_kv) * h_.head_dim;
    const size_t moe_out = std::max({d, static_cast<size_t>(h_.expert_ff), static_cast<size_t>(h_.shexp_ff)});
    const size_t max_in = q4_prefill_max_in_cols(h_);
    const size_t max_w = q4_prefill_max_w_elems(h_);

    size_t off = 0;
    m_.toks = q4_bump<int32_t>(base, off, T * sizeof(int32_t));
    m_.step = q4_bump<void>(base, off, sizeof(kern::StepParams));
    m_.nan = q4_bump<int>(base, off, sizeof(int));
    m_.R0 = q4_bump<float>(base, off, T * hcd * sizeof(float) * static_cast<size_t>(sweep_chunks()));
    m_.R = m_.R0;
    m_.xn = q4_bump<float>(base, off, T * hcd * sizeof(float));
    m_.mixed = q4_bump<float>(base, off, T * d * sizeof(float));
    m_.mixed16 = q4_bump<__half>(base, off, T * d * sizeof(__half));
    m_.w_f16 = q4_bump<__half>(base, off, max_w * sizeof(__half));
    m_.a_f16 = q4_bump<__half>(base, off, T * max_in * sizeof(__half));
    m_.inject = q4_bump<float>(base, off, T * h_.n_hc * sizeof(float));
    for (PfLane& ln : lane_) {
        if (!pipelined_) break;
        ln.mixed = q4_bump<float>(base, off, T * d * sizeof(float));
        ln.mixed16 = q4_bump<__half>(base, off, T * d * sizeof(__half));
        ln.inject = q4_bump<float>(base, off, T * h_.n_hc * sizeof(float));
        ln.sh_down = q4_bump<float>(base, off, T * d * sizeof(float));
        ln.moe_acc = q4_bump<int64_t>(base, off, T * d * sizeof(int64_t));
    }
    // Outside the phases: the next chunk's attention runs over them while these hold the staged experts of this one
    const bool stage_apart = pipelined_ && stage_exp_stride_ > 0;
    if (stage_apart) {
        for (auto& sr : m_.stage_raw) sr = q4_bump<uint8_t>(base, off, kQ4StageBatch * stage_exp_stride_);
    }

    off = bump_stage(base, off);

    const size_t ph0 = off;
    size_t dn_off = ph0;
    m_.dn_qkv = q4_bump<float>(base, dn_off, T * q4_prefill_dn_qkv_cols(h_) * sizeof(float));
    m_.dn_conv = q4_bump<float>(base, dn_off, std::max(T * ch, T * hcd) * sizeof(float));
    m_.dn_gate = q4_bump<float>(base, dn_off, std::max(T * vd, T * hcd) * sizeof(float));
    m_.dn_ba = q4_bump<float>(base, dn_off, T * 2 * h_.dn_v_heads * sizeof(float));

    size_t at_off = ph0;
    m_.at_qfull = q4_bump<float>(base, at_off, T * 2 * aq * sizeof(float));
    m_.at_q = q4_bump<float>(base, at_off, T * aq * sizeof(float));
    m_.at_gate = q4_bump<float>(base, at_off, T * aq * sizeof(float));
    m_.at_k = q4_bump<float>(base, at_off, T * akv * sizeof(float));
    m_.at_v = q4_bump<float>(base, at_off, T * akv * sizeof(float));
    m_.idx_k_raw = q4_bump<float>(base, at_off, T * h_.idx_dim * sizeof(float));
    m_.idx_q = q4_bump<float>(base, at_off, T * h_.idx_heads * h_.idx_dim * sizeof(float));
    m_.idx_scores = q4_bump<float>(base, at_off, T * static_cast<size_t>(score_stride_) * sizeof(float));
    m_.idx_cells = q4_bump<int32_t>(base, at_off, T * static_cast<size_t>(max_cells_) * sizeof(int32_t));
    m_.idx_ncells = q4_bump<int32_t>(base, at_off, T * sizeof(int32_t));

    size_t moe_off = ph0;
    const size_t max_nu = T * h_.n_expert_used;
    m_.sh_down = q4_bump<float>(base, moe_off, T * d * sizeof(float));
    m_.moe_acc = q4_bump<int64_t>(
        base, moe_off, std::max({T * d * sizeof(int64_t), 2 * T * akv * sizeof(float), T * hcd * sizeof(float)}));
    m_.y0 = q4_bump<float>(
        base, moe_off,
        std::max({T * moe_out * sizeof(float), T * hcd * sizeof(float), size_t{32} * 4096 * sizeof(float)}));
    m_.y1 = q4_bump<float>(base, moe_off, std::max(T * moe_out * sizeof(float), T * h_.idx_dim * sizeof(float)));
    m_.router = q4_bump<float>(base, moe_off, T * q4_prefill_router_cols(h_) * sizeof(float));
    m_.exp_ids = q4_bump<int>(base, moe_off, max_nu * sizeof(int));
    m_.exp_w = q4_bump<float>(base, moe_off, max_nu * sizeof(float));
    m_.all_idx = q4_bump<int32_t>(base, moe_off, max_nu * sizeof(int32_t));
    m_.all_w = q4_bump<float>(base, moe_off, max_nu * sizeof(float));
    if (stage_exp_stride_ > 0 && !stage_apart) {
        m_.stage_raw[0] = q4_bump<uint8_t>(base, moe_off, kQ4StageBatch * stage_exp_stride_);
        m_.stage_raw[1] = q4_bump<uint8_t>(base, moe_off, kQ4StageBatch * stage_exp_stride_);
    }
    return bind_ring(base, std::max({dn_off, at_off, moe_off}));
}

void Q4PrefillEngine::alloc_buffers() {
    if (!w_.resident() && !w_.layers().empty()) {
        size_t max_g = 0, max_u = 0, max_d = 0;
        for (const auto& dl : w_.layers()) {
            max_g = std::max(max_g, static_cast<size_t>(dl.host_exps.gate_eb));
            max_u = std::max(max_u, static_cast<size_t>(dl.host_exps.up_eb));
            max_d = std::max(max_d, static_cast<size_t>(dl.host_exps.down_eb));
        }
        stage_up_off_ = q4_pf_align(max_g);
        stage_down_off_ = stage_up_off_ + q4_pf_align(max_u);
        stage_exp_stride_ = stage_down_off_ + q4_pf_align(max_d);
    }
    size_t pool_bytes = bind_workspace(nullptr);
    alloc_bytes_ = 0;
    const bool arena_fits = !w_.resident() && w_.borrow_arena() && w_.borrow_arena_bytes() >= pool_bytes;
    if (stage_.configured() && !arena_fits) {
        // The scratch is the loan's: never a separate allocation the plan did not count
        std::fprintf(stderr,
                     "CUDA qwen4exp: cold KV staging for the prefill is off: the pool with it (%.0f MiB) does not fit "
                     "the loan\n",
                     static_cast<double>(pool_bytes) / 1048576.0);
        stage_.drop();
        pool_bytes = bind_workspace(nullptr);
    }
    if (!w_.resident() && w_.borrow_arena() && w_.borrow_arena_bytes() >= pool_bytes) {
        borrowed_ = true;
        bind_workspace(w_.borrow_arena());
    } else {
        borrowed_ = false;
        pool_buf_.alloc(pool_bytes);
        alloc_bytes_ += pool_bytes;
        bind_workspace(pool_buf_.as<uint8_t>());
    }
    const size_t T = static_cast<size_t>(chunk_size_);
    const size_t max_assign = T * h_.n_expert_used;
    h_ple_.alloc(T * h_.d * sizeof(float));
    alloc_lanes(max_assign);
    m_def_ = m_;
    stage_.log_choice();
}

void Q4PrefillEngine::gemm_raw(const RawMat& mat, const __half* x_f16, float* y_f32, int n_tok, cudaStream_t st) {
    dense_gemm({mat.type, mat.ptr, mat.rb, mat.out_rows, mat.k}, x_f16, y_f32, n_tok, st, m_.w_f16);
}

void Q4PrefillEngine::gemm_mat(const DevMat& mat, const __half* x_f16, float* y_f32, int n_tok, cudaStream_t st) {
    gemm_raw({mat.type, mat.ptr(), mat.row_bytes, static_cast<int>(mat.out_rows), static_cast<int>(mat.k)}, x_f16,
             y_f32, n_tok, st);
}

void Q4PrefillEngine::run_gr(const DevGR& gr, float* R_buf, float* inj_out, int n_tok, cudaStream_t st) {
    const int d = static_cast<int>(h_.d);
    const int hc = static_cast<int>(h_.n_hc);
    const int rank = static_cast<int>(h_.hc_rank);
    kern::k_hc_norm<<<dim3(hc, n_tok), 256, 0, st>>>(R_buf, gr.norm.as<float>(), m_.xn, m_.a_f16, d, h_.rms_eps);
    // Reuse m_.dn_qkv for lo [T, rank] and m_.dn_conv for gate [T, hcd] (all dead at GR boundaries).
    gemm_mat(gr.down, m_.a_f16, m_.dn_qkv, n_tok, st);
    if (inj_out && gr.inject.ptr()) gemm_mat(gr.inject, m_.a_f16, inj_out, n_tok, st);
    kern::k_hc_silu_div<<<(n_tok * rank + 255) / 256, 256, 0, st>>>(m_.dn_qkv, m_.a_f16, n_tok * rank,
                                                                    1.0f / static_cast<float>(hc));
    gemm_mat(gr.up, m_.a_f16, m_.dn_conv, n_tok, st);
    kern::k_hc_mix_gate<<<dim3((d + 255) / 256, n_tok), 256, 0, st>>>(m_.xn, m_.dn_conv, m_.mixed, m_.mixed16, d, hc);
}

void Q4PrefillEngine::run_ple_layer(Q4SeqState& seq, const int32_t* chunk_toks, int n_tok, cudaStream_t st) {
    const int d = static_cast<int>(h_.d);
    const int hc = static_cast<int>(h_.n_hc);
    const int hcd = hc * d;
    fill_ple_host(model_, seq.tokens, chunk_toks, n_tok, h_ple_.as<float>());
    cuda_check(cudaMemcpyAsync(m_.mixed, h_ple_.as<float>(), static_cast<size_t>(n_tok) * d * sizeof(float),
                               cudaMemcpyHostToDevice, st),
               "q4 pf ple");
    kern::k_f32_to_f16<<<(n_tok * d + 255) / 256, 256, 0, st>>>(m_.mixed, m_.mixed16, n_tok * d);
    const DevPle& pl = w_.ple();
    gemm_mat(pl.key, m_.mixed16, m_.dn_qkv, n_tok, st);
    gemm_mat(pl.value, m_.mixed16, m_.mixed, n_tok, st);
    kern::PleGateArgs ga{m_.R,
                         m_.dn_qkv,
                         m_.mixed,
                         pl.norm_key.as<float>(),
                         pl.norm_query.as<float>(),
                         pl.norm_conv.as<float>(),
                         m_.dn_conv,
                         m_.dn_gate,
                         d,
                         hc,
                         h_.rms_eps};
    kern::k_ple_gate_norm<<<dim3(hc, n_tok), 256, 0, st>>>(ga);
    kern::PleConvArgs ca{m_.R,
                         m_.dn_conv,
                         m_.dn_gate,
                         pl.conv1d.as<float>(),
                         seq.live.ple_hist,
                         hcd,
                         static_cast<int>(h_.ple_conv),
                         static_cast<int>(h_.ple_ngram),
                         n_tok};
    kern::k_ple_conv_silu<<<(hcd + 255) / 256, 256, 0, st>>>(ca);
}

void Q4PrefillEngine::run_deltanet_layer(Q4SeqState& seq, uint32_t l, uint32_t dn_idx, int n_tok, cudaStream_t st) {
    const DevDeltaNet& dn = w_.layers()[l].dn;
    const int kd = static_cast<int>(h_.dn_k_dim());
    const int vd = static_cast<int>(h_.dn_v_dim());
    const int ch = 2 * kd + vd;
    const int vh = static_cast<int>(h_.dn_v_heads);

    float* beta = m_.dn_ba;
    float* alpha = beta + static_cast<int64_t>(n_tok) * vh;
    gemm_mat(dn.qkv, m_.mixed16, m_.dn_qkv, n_tok, st);
    gemm_mat(dn.gate, m_.mixed16, m_.dn_gate, n_tok, st);
    gemm_mat(dn.beta, m_.mixed16, beta, n_tok, st);
    gemm_mat(dn.alpha, m_.mixed16, alpha, n_tok, st);

    kern::ConvSiluArgs ca{
        m_.dn_qkv, dn.conv1d.as<float>(), seq.live.dn_conv[dn_idx], m_.dn_conv, ch, static_cast<int>(h_.dn_conv),
        n_tok};
    if (n_tok >= 32) {
        kern::k_dn_conv_silu_batch<<<dim3((ch + 255) / 256, (n_tok + 15) / 16), 256, 0, st>>>(ca);
        kern::k_dn_conv_save_state<<<(ch + 255) / 256, 256, 0, st>>>(ca);
    } else {
        kern::k_dn_conv_silu<<<(ch + 255) / 256, 256, 0, st>>>(ca);
    }

    float* dn_q = m_.dn_qkv;
    float* dn_k = dn_q + static_cast<int64_t>(n_tok) * kd;
    float* dn_v = dn_k + static_cast<int64_t>(n_tok) * kd;
    kern::DnL2Args la{
        m_.dn_conv, dn_q, dn_k, dn_v, kd, vd, static_cast<int>(h_.dn_k_heads), static_cast<int>(h_.dn_head_dim),
        h_.rms_eps};
    const int split_blks = 2 * static_cast<int>(h_.dn_k_heads) + (vd + 127) / 128;
    kern::k_dn_split_l2norm<<<dim3(split_blks, n_tok), 128, 0, st>>>(la);

    float* dn_out = m_.dn_conv;
    kern::DeltaNetArgs dna{dn_q,
                           dn_k,
                           dn_v,
                           m_.dn_gate,
                           beta,
                           alpha,
                           dn.dt_bias.as<float>(),
                           dn.a_log.as<float>(),
                           dn.ssm_norm.as<float>(),
                           seq.live.dn_state[dn_idx],
                           dn_out,
                           static_cast<int>(h_.dn_k_heads),
                           vh,
                           static_cast<int>(h_.dn_head_dim),
                           n_tok,
                           h_.rms_eps,
                           true};
    if (h_.dn_head_dim == 128) {
        kern::launch_dn_prefill(dna, dn_out, static_cast<size_t>(n_tok) * (ch - vd), st);
        kern::k_dn_norm_gate_batch<<<dim3(vh, n_tok), 128, 0, st>>>(
            {dn_out, m_.dn_gate, dn.ssm_norm.as<float>(), vh, 128, h_.rms_eps, true});
    } else {
        kern::k_deltanet_gen<<<vh, 32, 0, st>>>(dna);
    }
    const int dn_n = n_tok * vd;
    kern::k_f32_to_f16<<<(dn_n + 255) / 256, 256, 0, st>>>(dn_out, m_.a_f16, dn_n);
    gemm_mat(dn.ssm_out, m_.a_f16, m_.dn_qkv, n_tok, st);
    kern::launch_hc_combine({m_.R, m_.dn_qkv, m_.inject, static_cast<int>(h_.d), static_cast<int>(h_.n_hc), n_tok}, st);
}

void Q4PrefillEngine::run_qsa_sparse_attn(Q4SeqState& seq, const DevQsa& qsa, uint32_t qsa_idx, int n_tok, int64_t pos0,
                                          cudaStream_t st) {
    const int nh = static_cast<int>(h_.n_head);
    const int nkv = static_cast<int>(h_.n_head_kv);
    const int hd = static_cast<int>(h_.head_dim);
    const bool need_sparse = ((pos0 + n_tok) / h_.idx_block) > (h_.idx_top_k / h_.idx_block);
    if (need_sparse) {
        kern::QsaIdxQArgs iqa{m_.idx_q,
                              qsa.idx_q_norm.as<float>(),
                              w_.rope_inv_freq(),
                              static_cast<const kern::StepParams*>(m_.step),
                              static_cast<int>(h_.idx_heads),
                              static_cast<int>(h_.idx_dim),
                              static_cast<int>(h_.rope_dims),
                              w_.rope_mscale(),
                              h_.rms_eps,
                              cur_axes_};
        kern::k_qsa_idx_q_prep<<<dim3(h_.idx_heads, n_tok), kern::q4_qsa_idx_threads(static_cast<int>(h_.idx_dim)), 0,
                                 st>>>(iqa);
        const int n_pool_max = static_cast<int>((pos0 + n_tok) / h_.idx_block);
        kern::QsaScoreArgs sa{m_.idx_q,
                              seq.idx_pool[qsa_idx].as<float>(),
                              static_cast<const kern::StepParams*>(m_.step),
                              m_.idx_scores,
                              m_.idx_cells,
                              m_.idx_ncells,
                              static_cast<int>(h_.idx_heads),
                              static_cast<int>(h_.idx_dim),
                              static_cast<int>(h_.idx_block),
                              static_cast<int>(h_.idx_top_k),
                              score_stride_,
                              max_cells_};
        qsa_score_topk(sa, n_tok, n_pool_max, st);
    }
    kern::QsaSparseAttnArgs da{m_.at_q,
                               seq.kv_k[qsa_idx].as<__half>(),
                               seq.kv_v[qsa_idx].as<__half>(),
                               m_.idx_cells,
                               m_.idx_ncells,
                               static_cast<const kern::StepParams*>(m_.step),
                               nullptr,
                               nullptr,
                               m_.at_qfull,
                               nh,
                               nkv,
                               hd,
                               max_cells_,
                               static_cast<int>(h_.idx_block),
                               static_cast<int>(h_.idx_top_k)};
    bind_kv_cold(seq, qsa_idx, da);
    stage_.bind_args(da);
    if (hd == 256 && (nh / nkv) <= 32) {
        kern::k_qsa_sparse_prefill_256<256, 16><<<dim3(n_tok, nkv), (nh / nkv) * 32, 0, st>>>(da);
    } else {
        kern::k_qsa_sparse_gen<<<dim3(nh, n_tok), 32, 0, st>>>(da);
    }
}

void Q4PrefillEngine::run_qsa_layer(Q4SeqState& seq, uint32_t l, uint32_t qsa_idx, int n_tok, int64_t pos0,
                                    cudaStream_t st) {
    const DevQsa& qsa = w_.layers()[l].qsa;
    const int nh = static_cast<int>(h_.n_head);
    const int nkv = static_cast<int>(h_.n_head_kv);
    const int hd = static_cast<int>(h_.head_dim);
    const int aq = nh * hd;
    gemm_mat(qsa.idx_k, m_.mixed16, m_.idx_k_raw, n_tok, st);
    gemm_mat(qsa.q, m_.mixed16, m_.at_qfull, n_tok, st);
    gemm_mat(qsa.k, m_.mixed16, m_.at_k, n_tok, st);
    gemm_mat(qsa.v, m_.mixed16, m_.at_v, n_tok, st);
    gemm_mat(qsa.idx_q, m_.mixed16, m_.idx_q, n_tok, st);

    kern::StepParams sp{{}, static_cast<int32_t>(pos0), n_tok, static_cast<int32_t>(seq.rope_delta)};
    cuda_check(cudaMemcpyAsync(m_.step, &sp, sizeof(sp), cudaMemcpyHostToDevice, st), "q4 pf step");

    kern::QsaIdxUpdateArgs ua{m_.idx_k_raw,
                              qsa.idx_k_norm.as<float>(),
                              w_.rope_inv_freq(),
                              static_cast<const kern::StepParams*>(m_.step),
                              seq.live.idx_raw[qsa_idx],
                              seq.idx_pool[qsa_idx].as<float>(),
                              static_cast<int>(h_.idx_dim),
                              static_cast<int>(h_.idx_block),
                              static_cast<int>(h_.rope_dims),
                              w_.rope_mscale(),
                              h_.rms_eps};
    ua.pool_axes = cur_pool_axes_;
    kern::launch_qsa_idx_update_batch(ua, pos0, n_tok, st);

    kern::AttnPrepArgs pa{m_.at_qfull,
                          m_.at_k,
                          m_.at_v,
                          qsa.q_norm.as<float>(),
                          qsa.k_norm.as<float>(),
                          w_.rope_inv_freq(),
                          static_cast<const kern::StepParams*>(m_.step),
                          m_.at_q,
                          m_.at_gate,
                          seq.kv_k[qsa_idx].as<__half>(),
                          seq.kv_v[qsa_idx].as<__half>(),
                          nh,
                          nkv,
                          hd,
                          static_cast<int>(h_.rope_dims),
                          w_.rope_mscale(),
                          h_.rms_eps};
    pa.axes = cur_axes_;
    bind_kv_cold(seq, qsa_idx, pa);
    stage_.bind_args(pa);
    launch_attn_prep(pa, n_tok, st);

    const bool need_sparse = ((pos0 + n_tok) / h_.idx_block) > (h_.idx_top_k / h_.idx_block);
    float* attn_out = m_.at_qfull;
    if (!need_sparse && hd == 256 && (nh / nkv) <= 32) {
        kern::AttnPrefillArgs afa{m_.at_q,
                                  seq.kv_k[qsa_idx].as<__half>(),
                                  seq.kv_v[qsa_idx].as<__half>(),
                                  attn_out,
                                  nh,
                                  nkv,
                                  hd,
                                  static_cast<int>(pos0),
                                  n_tok};
        bind_kv_cold(seq, qsa_idx, afa);
        stage_.bind_args(afa);
        if (flash_tc_) {
            kern::launch_gqa_prefill_tc_256(afa, st);
        } else {
            kern::k_gqa_prefill_256<16><<<dim3(n_tok, nkv), (nh / nkv) * 32, 0, st>>>(afa);
        }
    } else {
        run_qsa_sparse_attn(seq, qsa, qsa_idx, n_tok, pos0, st);
    }
    const int an = n_tok * aq;
    kern::k_attn_gate<<<(an + 255) / 256, 256, 0, st>>>(attn_out, m_.at_gate, an);
    kern::k_f32_to_f16<<<(an + 255) / 256, 256, 0, st>>>(attn_out, m_.a_f16, an);
    gemm_mat(qsa.o, m_.a_f16, m_.at_q, n_tok, st);
    kern::launch_hc_combine({m_.R, m_.at_q, m_.inject, static_cast<int>(h_.d), static_cast<int>(h_.n_hc), n_tok}, st);
}

}  // namespace tona::cuda
