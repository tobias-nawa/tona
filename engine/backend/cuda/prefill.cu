#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "backend/cuda/kernels/attn.h"
#include "backend/cuda/kernels/dequant_elem.h"
#include "backend/cuda/kernels/ops.h"
#include "backend/cuda/kernels/prefill_ops.h"
#include "backend/cuda/prefill.h"
#include "backend/env.h"
#include "backend/host_logits.h"

namespace tona::cuda {

namespace {

constexpr int kStageBatch = 8;

size_t align256(size_t v) { return (v + 255) & ~size_t{255}; }

DevBuf pf_alloc(size_t bytes, size_t& total) {
    DevBuf b(bytes);
    total += bytes;
    return b;
}

}  // namespace

PrefillEngine::PrefillEngine(const Weights& w, const Qwen35Hparams& h, int chunk_size, cudaStream_t st)
    : w_(w), h_(h), chunk_size_(chunk_size) {
    (void)st;
    kern::upload_quant_tables();
    fp16_acc_ = (env::integer("TONA_CUDA_PREFILL_FP16_ACC", 0) != 0);
    dn_idx_map_.assign(h_.n_layer, 0);
    attn_idx_map_.assign(h_.n_layer, 0);
    uint32_t dn_i = 0, at_i = 0;
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        if (w_.layers()[l].kind == Qwen35LayerKind::DeltaNet) {
            dn_idx_map_[l] = dn_i++;
        } else {
            attn_idx_map_[l] = at_i++;
        }
    }
    if (!available()) return;
    for (int i = 0; i < 2; ++i) {
        cuda_check(cudaEventCreateWithFlags(&ev_stage_[i], cudaEventDisableTiming), "pf ev_stage");
        cuda_check(cudaEventCreateWithFlags(&ev_free_[i], cudaEventDisableTiming), "pf ev_free");
    }
    alloc_buffers();
    buckets_.resize(h_.n_expert);
}

PrefillEngine::~PrefillEngine() {
    (void)cudaStreamSynchronize(copy_stream_.get());
    for (int i = 0; i < 2; ++i) {
        if (ev_stage_[i]) cudaEventDestroy(ev_stage_[i]);
        if (ev_free_[i]) cudaEventDestroy(ev_free_[i]);
    }
}

void PrefillEngine::alloc_buffers() {
    const size_t T = static_cast<size_t>(chunk_size_);
    const size_t d = h_.d;
    const size_t kd = static_cast<size_t>(h_.dn_k_heads) * h_.dn_head_dim;
    const size_t vd = static_cast<size_t>(h_.dn_v_heads) * h_.dn_head_dim;
    const size_t ch = 2 * kd + vd;
    const size_t aq = static_cast<size_t>(h_.n_head) * h_.head_dim;
    const size_t akv = static_cast<size_t>(h_.n_head_kv) * h_.head_dim;
    const size_t max_out =
        std::max({ch, 2 * aq, d, static_cast<size_t>(h_.expert_ff), static_cast<size_t>(h_.shexp_ff)});
    const size_t max_in =
        std::max({2 * d, vd, aq, static_cast<size_t>(h_.expert_ff), static_cast<size_t>(h_.shexp_ff)});
    const size_t max_w = std::max({ch * d, 2 * aq * d, aq * d, vd * d, size_t{4096} * d});

    size_t& tot = alloc_bytes_;
    tot += lt_.workspace_bytes();
    d_toks_ = pf_alloc(T * sizeof(int32_t), tot);
    d_step_ = pf_alloc(sizeof(kern::StepParams), tot);
    d_H_ = pf_alloc(T * d * sizeof(float), tot);
    d_xn_f16_ = pf_alloc(T * d * sizeof(__half), tot);
    d_xn_f32_ = pf_alloc(T * d * sizeof(float), tot);
    d_w_f16_ = pf_alloc(max_w * sizeof(__half), tot);
    d_a_f16_ = pf_alloc(T * max_in * sizeof(__half), tot);
    d_y0_ = pf_alloc(T * max_out * sizeof(float), tot);
    d_y1_ = pf_alloc(T * max_out * sizeof(float), tot);
    if (fp16_acc_) d_c_f16_ = pf_alloc(T * max_out * sizeof(__half), tot);
    d_moe_acc_ = pf_alloc(T * d * sizeof(int64_t), tot);
    d_q_ = pf_alloc(T * std::max(aq, vd) * sizeof(float), tot);
    d_gate_ = pf_alloc(T * std::max(aq, vd) * sizeof(float), tot);
    d_k_ = pf_alloc(T * std::max(akv, kd) * sizeof(float), tot);
    d_v_ = pf_alloc(T * std::max(akv, kd) * sizeof(float), tot);
    d_dn_ba_ = pf_alloc(T * 2 * h_.dn_v_heads * sizeof(float), tot);
    d_router_ = pf_alloc(T * h_.n_expert * sizeof(float), tot);
    const size_t max_assign = T * h_.n_expert_used;
    d_exp_ids_ = pf_alloc(max_assign * sizeof(int), tot);
    d_exp_w_ = pf_alloc(max_assign * sizeof(float), tot);
    d_nan_ = pf_alloc(sizeof(int), tot);
    d_all_idx_ = pf_alloc(max_assign * sizeof(int32_t), tot);
    d_all_w_ = pf_alloc(max_assign * sizeof(float), tot);

    h_exp_ids_.alloc(max_assign * sizeof(int));
    h_exp_w_.alloc(max_assign * sizeof(float));
    h_all_idx_.alloc(max_assign * sizeof(int32_t));
    h_all_w_.alloc(max_assign * sizeof(float));

    if (!w_.resident() && !w_.layers().empty()) {
        const HostLayerExps& he = w_.layers()[0].host_exps;
        stage_up_off_ = align256(static_cast<size_t>(he.gate_eb));
        stage_down_off_ = stage_up_off_ + align256(static_cast<size_t>(he.up_eb));
        stage_exp_stride_ = stage_down_off_ + align256(static_cast<size_t>(he.down_eb));
        for (int i = 0; i < 2; ++i) stage_raw_[i] = pf_alloc(kStageBatch * stage_exp_stride_, tot);
    }
}

void PrefillEngine::gemm_raw(const RawMat& mat, const __half* x_f16, float* y_f32, int n_tok, cudaStream_t st) {
    kern::launch_dequant_to_f16({mat.type, mat.ptr, d_w_f16_.as<__half>(), mat.rb, mat.out_rows, mat.k}, st);
    if (fp16_acc_) {
        lt_.gemm_nt(x_f16, d_w_f16_.as<__half>(), d_c_f16_.as<__half>(), {n_tok, mat.out_rows, mat.k, true}, st);
        const int n = n_tok * mat.out_rows;
        kern::k_f16_to_f32<<<(n + 255) / 256, 256, 0, st>>>(d_c_f16_.as<__half>(), y_f32, n);
    } else {
        lt_.gemm_nt(x_f16, d_w_f16_.as<__half>(), y_f32, {n_tok, mat.out_rows, mat.k, false}, st);
    }
}

void PrefillEngine::gemm_mat(const DevMat& mat, const __half* x_f16, float* y_f32, int n_tok, cudaStream_t st) {
    gemm_raw({mat.type, mat.ptr(), mat.row_bytes, static_cast<int>(mat.out_rows), static_cast<int>(mat.k)}, x_f16,
             y_f32, n_tok, st);
}

void PrefillEngine::run_deltanet_layer(SeqState& seq, uint32_t l, uint32_t dn_idx, int n_tok, cudaStream_t st) {
    const DevDeltaNet& dn = w_.layers()[l].dn;
    const int kd = static_cast<int>(h_.dn_k_heads * h_.dn_head_dim);
    const int vd = static_cast<int>(h_.dn_v_heads * h_.dn_head_dim);
    const int ch = 2 * kd + vd;
    const int vh = static_cast<int>(h_.dn_v_heads);

    float* beta = d_dn_ba_.as<float>();
    float* alpha = beta + static_cast<int64_t>(n_tok) * vh;
    gemm_mat(dn.qkv, d_xn_f16_.as<__half>(), d_y0_.as<float>(), n_tok, st);
    gemm_mat(dn.gate, d_xn_f16_.as<__half>(), d_gate_.as<float>(), n_tok, st);
    gemm_mat(dn.beta, d_xn_f16_.as<__half>(), beta, n_tok, st);
    gemm_mat(dn.alpha, d_xn_f16_.as<__half>(), alpha, n_tok, st);

    kern::ConvSiluArgs ca{d_y0_.as<float>(),
                          dn.conv1d.as<float>(),
                          seq.live.dn_conv[dn_idx],
                          d_y1_.as<float>(),
                          ch,
                          static_cast<int>(h_.dn_conv),
                          n_tok};
    kern::k_dn_conv_silu<<<(ch + 255) / 256, 256, 0, st>>>(ca);

    kern::DnL2Args la{d_y1_.as<float>(),
                      d_k_.as<float>(),
                      d_v_.as<float>(),
                      d_q_.as<float>(),
                      kd,
                      vd,
                      static_cast<int>(h_.dn_k_heads),
                      static_cast<int>(h_.dn_head_dim),
                      h_.rms_eps};
    const int split_blks = 2 * static_cast<int>(h_.dn_k_heads) + (vd + 127) / 128;
    kern::k_dn_split_l2norm<<<dim3(split_blks, n_tok), 128, 0, st>>>(la);

    kern::DeltaNetArgs dna{d_k_.as<float>(),
                           d_v_.as<float>(),
                           d_q_.as<float>(),
                           d_gate_.as<float>(),
                           beta,
                           alpha,
                           dn.dt_bias.as<float>(),
                           dn.a_log.as<float>(),
                           dn.ssm_norm.as<float>(),
                           seq.live.dn_state[dn_idx],
                           d_y0_.as<float>(),
                           static_cast<int>(h_.dn_k_heads),
                           vh,
                           static_cast<int>(h_.dn_head_dim),
                           n_tok,
                           h_.rms_eps};
    if (h_.dn_head_dim == 128) {
        kern::k_deltanet_prefill_128<<<dim3(vh, 4), 128, 0, st>>>(dna);
        kern::k_dn_norm_gate_batch<<<dim3(vh, n_tok), 128, 0, st>>>(d_y0_.as<float>(), d_gate_.as<float>(),
                                                                    dn.ssm_norm.as<float>(), vh, 128, h_.rms_eps);
    } else {
        kern::k_deltanet_gen<<<vh, 32, 0, st>>>(dna);
    }

    const int dn_n = n_tok * vd;
    kern::k_f32_to_f16<<<(dn_n + 255) / 256, 256, 0, st>>>(d_y0_.as<float>(), d_a_f16_.as<__half>(), dn_n);
    gemm_mat(dn.ssm_out, d_a_f16_.as<__half>(), d_y1_.as<float>(), n_tok, st);
    const int rn = n_tok * static_cast<int>(h_.d);
    kern::k_add_residual<<<(rn + 255) / 256, 256, 0, st>>>(d_H_.as<float>(), d_y1_.as<float>(), rn);
}

void PrefillEngine::run_attn_layer(SeqState& seq, uint32_t l, uint32_t attn_idx, int n_tok, int64_t pos0,
                                   cudaStream_t st) {
    const DevAttn& at = w_.layers()[l].attn;
    const int nh = static_cast<int>(h_.n_head);
    const int nkv = static_cast<int>(h_.n_head_kv);
    const int hd = static_cast<int>(h_.head_dim);
    const int aq = nh * hd;

    gemm_mat(at.q, d_xn_f16_.as<__half>(), d_y0_.as<float>(), n_tok, st);
    gemm_mat(at.k, d_xn_f16_.as<__half>(), d_k_.as<float>(), n_tok, st);
    gemm_mat(at.v, d_xn_f16_.as<__half>(), d_v_.as<float>(), n_tok, st);

    kern::StepParams sp{};
    sp.pos = static_cast<int32_t>(pos0);
    sp.nb = n_tok;
    cuda_check(cudaMemcpyAsync(d_step_.raw(), &sp, sizeof(sp), cudaMemcpyHostToDevice, st), "pf attn step");

    kern::AttnPrepArgs pa{d_y0_.as<float>(),
                          d_k_.as<float>(),
                          d_v_.as<float>(),
                          at.q_norm.as<float>(),
                          at.k_norm.as<float>(),
                          w_.rope_inv_freq(),
                          d_step_.as<kern::StepParams>(),
                          d_q_.as<float>(),
                          d_gate_.as<float>(),
                          seq.kv_k[attn_idx].as<__half>(),
                          seq.kv_v[attn_idx].as<__half>(),
                          nh,
                          nkv,
                          hd,
                          static_cast<int>(h_.rope_dims),
                          w_.rope_mscale(),
                          h_.rms_eps};
    kern::k_attn_prep_q<<<dim3(nh, n_tok), 256, 0, st>>>(pa);
    kern::k_attn_prep_kv<<<dim3(nkv, n_tok), 256, 0, st>>>(pa);

    if (hd == 256 && (nh / nkv) <= 32) {
        kern::AttnPrefillArgs afa{d_q_.as<float>(),
                                  seq.kv_k[attn_idx].as<__half>(),
                                  seq.kv_v[attn_idx].as<__half>(),
                                  d_y1_.as<float>(),
                                  nh,
                                  nkv,
                                  hd,
                                  static_cast<int>(pos0),
                                  n_tok};
        kern::k_gqa_prefill_256<16><<<dim3(n_tok, nkv), (nh / nkv) * 32, 0, st>>>(afa);
    } else {
        kern::AttnDecodeArgs da{d_q_.as<float>(),
                                seq.kv_k[attn_idx].as<__half>(),
                                seq.kv_v[attn_idx].as<__half>(),
                                d_step_.as<kern::StepParams>(),
                                nullptr,
                                nullptr,
                                d_y1_.as<float>(),
                                nh,
                                nkv,
                                hd,
                                n_tok};
        kern::k_gqa_gen<<<dim3(nh, n_tok), 32, 0, st>>>(da);
    }

    const int an = n_tok * aq;
    kern::k_attn_gate<<<(an + 255) / 256, 256, 0, st>>>(d_y1_.as<float>(), d_gate_.as<float>(), an);
    kern::k_f32_to_f16<<<(an + 255) / 256, 256, 0, st>>>(d_y1_.as<float>(), d_a_f16_.as<__half>(), an);
    gemm_mat(at.o, d_a_f16_.as<__half>(), d_y0_.as<float>(), n_tok, st);
    const int rn = n_tok * static_cast<int>(h_.d);
    kern::k_add_residual<<<(rn + 255) / 256, 256, 0, st>>>(d_H_.as<float>(), d_y0_.as<float>(), rn);
}

void PrefillEngine::run_mtp_kv_batch(int slot, int n_tok, int64_t pos0, MtpEngine& mtp, cudaStream_t st) {
    const DevMtp& dm = w_.mtp();
    const DevAttn& at = dm.layer.attn;
    const int d = static_cast<int>(h_.d);
    const int nh = static_cast<int>(h_.n_head);
    const int nkv = static_cast<int>(h_.n_head_kv);
    const int hd = static_cast<int>(h_.head_dim);

    kern::MtpInBatchArgs ia{w_.tok_embd().ptr(),
                            w_.tok_embd().type,
                            w_.tok_embd().row_bytes,
                            dm.enorm.as<float>(),
                            dm.hnorm.as<float>(),
                            d_H_.as<float>(),
                            mtp.prefill_h0(slot, pos0),
                            d_toks_.as<int32_t>(),
                            d_xn_f32_.as<float>(),
                            d_a_f16_.as<__half>(),
                            d,
                            n_tok,
                            h_.rms_eps};
    kern::k_mtp_in_batch<<<dim3(2, n_tok), 256, 0, st>>>(ia);
    gemm_mat(dm.eh_proj, d_a_f16_.as<__half>(), d_y0_.as<float>(), n_tok, st);
    kern::k_rmsnorm_to_f16<<<n_tok, 256, 0, st>>>(d_y0_.as<float>(), dm.layer.attn_norm.as<float>(),
                                                  d_xn_f16_.as<__half>(), nullptr, d, h_.rms_eps);
    gemm_mat(at.k, d_xn_f16_.as<__half>(), d_k_.as<float>(), n_tok, st);
    gemm_mat(at.v, d_xn_f16_.as<__half>(), d_v_.as<float>(), n_tok, st);

    kern::StepParams sp{};
    sp.pos = static_cast<int32_t>(pos0);
    sp.nb = n_tok;
    cuda_check(cudaMemcpyAsync(d_step_.raw(), &sp, sizeof(sp), cudaMemcpyHostToDevice, st), "pf mtp step");
    kern::AttnPrepArgs pa{nullptr,
                          d_k_.as<float>(),
                          d_v_.as<float>(),
                          nullptr,
                          at.k_norm.as<float>(),
                          w_.rope_inv_freq(),
                          d_step_.as<kern::StepParams>(),
                          nullptr,
                          nullptr,
                          mtp.slot_kv_k(slot),
                          mtp.slot_kv_v(slot),
                          nh,
                          nkv,
                          hd,
                          static_cast<int>(h_.rope_dims),
                          w_.rope_mscale(),
                          h_.rms_eps};
    kern::k_attn_prep_kv<<<dim3(nkv, n_tok), 256, 0, st>>>(pa);
    mtp.finish_prefill_kv(slot, pos0 + n_tok, d_H_.as<float>() + static_cast<int64_t>(n_tok - 1) * d, st);
}

void PrefillEngine::compute_chunk_nll(int n_tok, int global_off, int total_n, const int32_t* all_toks,
                                      std::vector<float>& nll, cudaStream_t st) {
    const int d = static_cast<int>(h_.d);
    const int vocab = static_cast<int>(h_.vocab);
    kern::k_rmsnorm_to_f16<<<n_tok, 256, 0, st>>>(d_H_.as<float>(), w_.output_norm().as<float>(),
                                                  d_xn_f16_.as<__half>(), nullptr, d, h_.rms_eps);
    const int sub_t = std::min(n_tok, 32);
    DevBuf sub_logits(static_cast<size_t>(sub_t) * vocab * sizeof(float));
    std::vector<float> h_lg(static_cast<size_t>(sub_t) * vocab);
    const int row_tile = 4096;
    for (int t0 = 0; t0 < n_tok; t0 += sub_t) {
        const int nt = std::min(sub_t, n_tok - t0);
        if (global_off + t0 + 1 >= total_n) break;
        for (int r0 = 0; r0 < vocab; r0 += row_tile) {
            const int nr = std::min(row_tile, vocab - r0);
            const RawMat rm{w_.output().type, w_.output().ptr() + static_cast<int64_t>(r0) * w_.output().row_bytes,
                            w_.output().row_bytes, nr, d};
            gemm_raw(rm, d_xn_f16_.as<__half>() + static_cast<int64_t>(t0) * d, d_y0_.as<float>(), nt, st);
            for (int b = 0; b < nt; ++b) {
                cuda_check(cudaMemcpyAsync(sub_logits.as<float>() + static_cast<int64_t>(b) * vocab + r0,
                                           d_y0_.as<float>() + static_cast<int64_t>(b) * nr, nr * sizeof(float),
                                           cudaMemcpyDeviceToDevice, st),
                           "pf nll tile");
            }
        }
        cuda_check(cudaMemcpyAsync(h_lg.data(), sub_logits.raw(), static_cast<size_t>(nt) * vocab * sizeof(float),
                                   cudaMemcpyDeviceToHost, st),
                   "pf d2h nll");
        cuda_check(cudaStreamSynchronize(st), "pf sync nll");
        for (int b = 0; b < nt && global_off + t0 + b + 1 < total_n; ++b) {
            nll[global_off + t0 + b] = static_cast<float>(backend::neg_log_p(
                h_lg.data() + static_cast<size_t>(b) * vocab, vocab, all_toks[global_off + t0 + b + 1]));
        }
    }
}

void PrefillEngine::run(const PrefillReq& req, cudaStream_t st) {
    if (req.n <= 0) return;
    SeqState& seq = *req.seq;
    if (seq.pending_nb != 0) throw std::logic_error("CUDA prefill: uncommitted pass");
    if (req.offload) req.offload->sync_copies();
    const int d = static_cast<int>(h_.d);
    if (req.nll) req.nll->assign(req.n > 1 ? req.n - 1 : 0, 0.0f);

    for (int off = 0; off < req.n; off += chunk_size_) {
        const int nt = std::min(chunk_size_, req.n - off);
        const int64_t pos0 = seq.pos;
        cuda_check(cudaMemcpyAsync(d_toks_.raw(), req.tokens + off, static_cast<size_t>(nt) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, st),
                   "pf toks");
        kern::k_embed_batch<<<dim3((d + 255) / 256, nt), 256, 0, st>>>({w_.tok_embd().ptr(), w_.tok_embd().type,
                                                                        w_.tok_embd().row_bytes, d,
                                                                        d_toks_.as<int32_t>(), nt, d_H_.as<float>()});
        for (uint32_t l = 0; l < h_.n_layer; ++l) {
            kern::k_rmsnorm_to_f16<<<nt, 256, 0, st>>>(d_H_.as<float>(), w_.layers()[l].attn_norm.as<float>(),
                                                       d_xn_f16_.as<__half>(), nullptr, d, h_.rms_eps);
            if (w_.layers()[l].kind == Qwen35LayerKind::DeltaNet) {
                run_deltanet_layer(seq, l, dn_idx_map_[l], nt, st);
            } else {
                run_attn_layer(seq, l, attn_idx_map_[l], nt, pos0, st);
            }
            kern::k_rmsnorm_to_f16<<<nt, 256, 0, st>>>(d_H_.as<float>(), w_.layers()[l].post_attn_norm.as<float>(),
                                                       d_xn_f16_.as<__half>(), d_xn_f32_.as<float>(), d, h_.rms_eps);
            run_moe_layer(l, nt, req.offload, st);
        }
        if (req.mtp) run_mtp_kv_batch(req.slot, nt, pos0, *req.mtp, st);
        if (req.nll) compute_chunk_nll(nt, off, req.n, req.tokens, *req.nll, st);
        for (int i = 0; i < nt; ++i) seq.tokens.push_back(req.tokens[off + i]);
        seq.pos += nt;
    }
    cuda_check(cudaStreamSynchronize(st), "pf finish");
}

}  // namespace tona::cuda
