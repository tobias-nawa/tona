// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string_view>

#include "backends/cuda/kernels/attn.h"
#include "backends/cuda/kernels/decode_fast.h"
#include "backends/cuda/kernels/matvec.h"
#include "backends/cuda/kernels/moe_ops.h"
#include "backends/cuda/kernels/mtp_ops.h"
#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/kernels/q4_ops.h"
#include "backends/cuda/kernels/q4_qsa_score.h"
#include "backends/cuda/models/qwen4exp/q4_dense_mv.h"
#include "backends/cuda/models/qwen4exp/q4_mtp.h"
#include "backends/cuda/token_check.h"
#include "base/env.h"
#include "core/image_rows.h"
#include "core/memory/kv_rows.h"

namespace tona::cuda {

namespace {

constexpr int kQ4PickBlocks = 64;

template <typename Fn>
void q4_mtp_launch_graph(CudaGraphExec& g, cudaStream_t st, Fn&& fn) {
    if (!g) {
        GraphHandle raw;
        {
            StreamCaptureGuard cap{st, cudaStreamCaptureModeThreadLocal, "q4 mtp gbegin"};
            fn();
            cap.end(raw, "q4 mtp gend");
        }
        cudaGraphExec_t exec = nullptr;
        cuda_check(cudaGraphInstantiate(&exec, raw.get(), 0), "q4 mtp ginst");
        g.set(exec);
    }
    cuda_check(cudaGraphLaunch(g.get(), st), "q4 mtp glaunch");
}

kern::MatvecArgs q4_mtp_mv(const DevMat& m, const Q4Scratch& sc, const float* xf, float* y, int nb) {
    return q4_dense_mv(m, sc, xf, y, nb);
}

}  // namespace

Q4MtpEngine::Q4MtpEngine(const Qwen4ExpModel& m, const Q4Weights& w, Q4Scratch& sc, const MtpConfig& cfg,
                         cudaStream_t st)
    : w_(w),
      sc_(sc),
      h_(m.hp()),
      layout_(compute_q4_seq_layout(h_)),
      max_ctx_(cfg.max_ctx),
      idx_raw_ring_cap_(kern::q4_mtp_idx_raw_ring_cap(static_cast<int>(h_.idx_block), backend::BMAX)),
      use_graphs_(cfg.use_graphs) {
    q4_check_mtp_shapes(h_, w_.mtp().n_expert, w_.mtp().n_used);
    q4_check_qsa_shapes(h_);
    kern::upload_quant_tables();
    init_head(st);
    const size_t B = backend::BMAX;
    const size_t d = h_.d;
    const size_t hcd = static_cast<size_t>(h_.n_hc) * d;
    m_step_.alloc(sizeof(kern::StepParams));
    m_step_last_.alloc(sizeof(kern::StepParams));
    m_toks_.alloc(B * sizeof(int32_t));
    m_hvalid_.alloc(B * sizeof(uint8_t));
    m_hin_.alloc(B * hcd * sizeof(float));
    m_mx_.alloc(B * h_.n_hc * 2 * d * sizeof(float));
    m_mq_.alloc(B * h_.n_hc * 2 * d);
    m_mmeta_.alloc(B * (h_.n_hc * 2 * d / 32) * sizeof(kern::Q8Meta));
    m_mr_.alloc(B * hcd * sizeof(float));
    m_mlog_.alloc(rows() * sizeof(float));
    pick_part_.alloc(kQ4PickBlocks * 3 * sizeof(float));
    pick_out_.alloc(3 * sizeof(float));
    h_pick_.alloc(3 * sizeof(float));
    alloc_bytes_ += m_step_.bytes() + m_step_last_.bytes() + m_toks_.bytes() + m_hvalid_.bytes() + m_hin_.bytes() +
                    m_mx_.bytes() + m_mq_.bytes() + m_mmeta_.bytes() + m_mr_.bytes() + m_mlog_.bytes() +
                    pick_part_.bytes() + pick_out_.bytes();

    slots_.resize(cfg.seqs);
    step_graphs_.resize(cfg.seqs);
    fill_graphs_.resize(static_cast<size_t>(cfg.seqs) * backend::BMAX);
    const size_t kv_bytes = static_cast<size_t>(max_ctx_) * layout_.kv_half_one;
    const size_t raw_bytes = kern::q4_mtp_idx_raw_bytes(static_cast<int>(h_.idx_block), backend::BMAX, h_.idx_dim);
    const size_t pool_bytes = static_cast<size_t>(
        tona::kvrows::indexer_pool_total(max_ctx_, static_cast<int>(h_.idx_block), static_cast<int>(h_.idx_dim)));
    for (int s = 0; s < cfg.seqs; ++s) {
        slots_[s].kv_k.alloc(kv_bytes);
        slots_[s].kv_v.alloc(kv_bytes);
        slots_[s].idx_raw.alloc(raw_bytes);
        slots_[s].idx_raw_saved.alloc(raw_bytes);
        slots_[s].idx_pool.alloc(pool_bytes);
        slots_[s].hlast.alloc(hcd * sizeof(float));
        slots_[s].hlast_saved.alloc(hcd * sizeof(float));
        slots_[s].hout.alloc(hcd * sizeof(float));
        slots_[s].idx_raw.zero(st), slots_[s].idx_raw_saved.zero(st);
        slots_[s].hlast.zero(st), slots_[s].hlast_saved.zero(st), slots_[s].hout.zero(st);
        alloc_bytes_ += 2 * kv_bytes + 2 * raw_bytes + pool_bytes + 3 * hcd * sizeof(float);
    }
}

void Q4MtpEngine::encode_gr(const DevGR& gr, float* R_buf, float* inj_out, int nb, cudaStream_t st) {
    q4_encode_gr({h_, gr, sc_, R_buf, inj_out, nb}, st);
}

void Q4MtpEngine::encode_mtp_in(int nb, cudaStream_t st) {
    const int d = static_cast<int>(h_.d);
    const int hc = static_cast<int>(h_.n_hc);
    const Q4DevMtp& mtp = w_.mtp();
    kern::Q4MtpInArgs ia{w_.tok_embd().ptr(),
                         w_.tok_embd().type,
                         w_.tok_embd().row_bytes,
                         mtp.enorm.as<float>(),
                         mtp.hnorm.as<float>(),
                         m_hin_.as<float>(),
                         m_hvalid_.as<uint8_t>(),
                         m_toks_.as<int32_t>(),
                         m_mx_.as<float>(),
                         nullptr,
                         d,
                         hc,
                         nb,
                         h_.rms_eps};
    kern::k_q4_mtp_in<<<dim3(hc, nb), 256, 0, st>>>(ia);
    kern::launch_quantize_q8(m_mx_.as<float>(), m_mq_.as<int8_t>(), m_mmeta_.as<kern::Q8Meta>(), 2 * d, nb * hc, st);
    // Batch hc-stream eh_proj rows in chunks of BMAX (8) instead of 1 call per token (llama.cpp #33702).
    const int tot_eh = nb * hc;
    for (int r0 = 0; r0 < tot_eh; r0 += backend::BMAX) {
        const int n_ch = std::min(backend::BMAX, tot_eh - r0);
        kern::MatvecArgs eha = q4_mtp_mv(mtp.eh_proj, sc_, m_mx_.as<float>() + static_cast<int64_t>(r0) * 2 * d,
                                         m_mr_.as<float>() + static_cast<int64_t>(r0) * d, n_ch);
        eha.xq = m_mq_.as<int8_t>() + static_cast<int64_t>(r0) * 2 * d;
        eha.meta = m_mmeta_.as<kern::Q8Meta>() + static_cast<int64_t>(r0) * (2 * d / 32);
        kern::launch_matvec(mtp.eh_proj.type, eha, st);
    }
}

void Q4MtpEngine::encode_qsa_proj(int slot, int nb, bool kv_only, cudaStream_t st) {
    const int d = static_cast<int>(h_.d);
    const int nh = static_cast<int>(h_.n_head);
    const int nkv = static_cast<int>(h_.n_head_kv);
    const int hd = static_cast<int>(h_.head_dim);
    const Q4DevMtp& mtp = w_.mtp();
    const DevQsa& qsa = mtp.layer.qsa;
    Q4MtpSlot& sl = slots_[slot];
    encode_mtp_in(nb, st);

    encode_gr(mtp.layer.gr_attn, m_mr_.as<float>(), sc_.inject.as<float>(), nb, st);
    const float* mx = sc_.mixed.as<float>();
    kern::launch_matvec(qsa.idx_k.type, q4_mtp_mv(qsa.idx_k, sc_, mx, sc_.idx_k_raw.as<float>(), nb), st);
    kern::launch_matvec_pair(qsa.k.type, qsa.v.type,
                             {q4_mtp_mv(qsa.k, sc_, mx, sc_.k.as<float>(), nb), qsa.v.ptr(), sc_.v.as<float>(),
                              qsa.v.row_bytes, 0, static_cast<int>(qsa.v.out_rows)},
                             st);
    const kern::StepParams* step_last = (nb > 1) ? m_step_last_.as<kern::StepParams>() : m_step_.as<kern::StepParams>();
    if (!kv_only) {
        // SGLang #55533: intermediate rows 0..nb-2 only populate KV/idx_pool; Q and tail run on row nb-1 only.
        const int64_t last = nb - 1;
        auto mk_last = [&](const DevMat& mat, float* y) {
            kern::MatvecArgs a = q4_mtp_mv(mat, sc_, mx + last * d, y, 1);
            a.xq = sc_.xq.as<int8_t>() + last * d;
            a.meta = sc_.xmeta.as<kern::Q8Meta>() + last * (d / 32);
            return a;
        };
        kern::launch_matvec(qsa.q.type, mk_last(qsa.q, sc_.qfull.as<float>()), st);
        kern::launch_matvec(qsa.idx_q.type, mk_last(qsa.idx_q, sc_.idx_q.as<float>()), st);
    }

    kern::QsaIdxUpdateArgs ua{sc_.idx_k_raw.as<float>(),
                              qsa.idx_k_norm.as<float>(),
                              mtp.rope_inv_freq.as<double>(),
                              m_step_.as<kern::StepParams>(),
                              sl.idx_raw.as<float>(),
                              sl.idx_pool.as<float>(),
                              static_cast<int>(h_.idx_dim),
                              static_cast<int>(h_.idx_block),
                              static_cast<int>(h_.rope_dims),
                              mtp.rope_mscale,
                              h_.rms_eps,
                              idx_raw_ring_cap_};
    kern::k_qsa_idx_update<<<1, kern::q4_qsa_idx_threads(static_cast<int>(h_.idx_dim)), 0, st>>>(ua);

    kern::AttnPrepArgs pa{sc_.qfull.as<float>(),
                          sc_.k.as<float>(),
                          sc_.v.as<float>(),
                          qsa.q_norm.as<float>(),
                          qsa.k_norm.as<float>(),
                          mtp.rope_inv_freq.as<double>(),
                          m_step_.as<kern::StepParams>(),
                          sc_.q.as<float>(),
                          sc_.gate.as<float>(),
                          sl.kv_k.as<__half>(),
                          sl.kv_v.as<__half>(),
                          nh,
                          nkv,
                          hd,
                          static_cast<int>(h_.rope_dims),
                          mtp.rope_mscale,
                          h_.rms_eps};
    kern::k_attn_prep_kv<<<dim3(nkv, nb), 256, 0, st>>>(pa);
    if (!kv_only) {
        pa.step = step_last;
        kern::k_attn_prep_q<<<dim3(nh, 1), 256, 0, st>>>(pa);
    }
}

void Q4MtpEngine::encode_qsa(int slot, int nb, bool kv_only, cudaStream_t st) {
    encode_qsa_proj(slot, nb, kv_only, st);
    if (kv_only) return;
    const int d = static_cast<int>(h_.d), hc = static_cast<int>(h_.n_hc);
    const int nh = static_cast<int>(h_.n_head), nkv = static_cast<int>(h_.n_head_kv),
              hd = static_cast<int>(h_.head_dim);
    const Q4DevMtp& mtp = w_.mtp();
    const DevQsa& qsa = mtp.layer.qsa;
    Q4MtpSlot& sl = slots_[slot];
    const kern::StepParams* step_last = (nb > 1) ? m_step_last_.as<kern::StepParams>() : m_step_.as<kern::StepParams>();

    kern::QsaIdxQArgs iqa{sc_.idx_q.as<float>(),
                          qsa.idx_q_norm.as<float>(),
                          mtp.rope_inv_freq.as<double>(),
                          step_last,
                          static_cast<int>(h_.idx_heads),
                          static_cast<int>(h_.idx_dim),
                          static_cast<int>(h_.rope_dims),
                          mtp.rope_mscale,
                          h_.rms_eps};
    kern::k_qsa_idx_q_prep<<<dim3(h_.idx_heads, 1), kern::q4_qsa_idx_threads(static_cast<int>(h_.idx_dim)), 0, st>>>(
        iqa);

    kern::QsaScoreArgs sa{sc_.idx_q.as<float>(),
                          sl.idx_pool.as<float>(),
                          step_last,
                          sc_.idx_scores.as<float>(),
                          sc_.idx_cells.as<int32_t>(),
                          sc_.idx_ncells.as<int32_t>(),
                          static_cast<int>(h_.idx_heads),
                          static_cast<int>(h_.idx_dim),
                          static_cast<int>(h_.idx_block),
                          static_cast<int>(h_.idx_top_k),
                          sc_.score_stride,
                          sc_.max_cells};
    kern::launch_qsa_score_blocks(sa, sc_.score_stride, 1, st);
    kern::k_qsa_topk_blocks<<<1, 256, 0, st>>>(sa);

    kern::QsaSparseAttnArgs da{sc_.q.as<float>(),
                               sl.kv_k.as<__half>(),
                               sl.kv_v.as<__half>(),
                               sc_.idx_cells.as<int32_t>(),
                               sc_.idx_ncells.as<int32_t>(),
                               step_last,
                               sc_.part_o.as<float>(),
                               sc_.part_ml.as<float>(),
                               sc_.attn_out.as<float>(),
                               nh,
                               nkv,
                               hd,
                               sc_.max_cells,
                               static_cast<int>(h_.idx_block),
                               static_cast<int>(h_.idx_top_k)};
    if (hd == 256 && (nh / nkv) <= 32) {
        kern::k_qsa_sparse_split_256<256, 16><<<dim3(da.splits, nkv, 1), (nh / nkv) * 32, 0, st>>>(da);
        kern::AttnDecodeArgs ca{nullptr,
                                nullptr,
                                nullptr,
                                nullptr,
                                sc_.part_o.as<float>(),
                                sc_.part_ml.as<float>(),
                                sc_.attn_out.as<float>(),
                                nh,
                                nkv,
                                hd,
                                1,
                                da.splits};
        kern::k_gqa_combine_256<<<dim3(nh, 1), 256, 0, st>>>(ca);
    } else {
        kern::k_qsa_sparse_gen<<<dim3(nh, 1), 32, 0, st>>>(da);
    }
    const int aq = nh * hd;
    kern::launch_attn_gate_q8(
        {sc_.attn_out.as<float>(), sc_.gate.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), aq, 1}, st);
    kern::launch_matvec(qsa.o.type, q4_mtp_mv(qsa.o, sc_, sc_.attn_out.as<float>(), sc_.y.as<float>(), 1), st);
    float* last_r = m_mr_.as<float>() + static_cast<int64_t>(nb - 1) * hc * d;
    const float* last_inj = sc_.inject.as<float>() + static_cast<int64_t>(nb - 1) * hc;
    kern::launch_hc_combine({last_r, sc_.y.as<float>(), last_inj, d, hc, 1}, st);
}

void Q4MtpEngine::encode_moe_head(int slot, int nb, bool copy_hout, cudaStream_t st) {
    const int d = static_cast<int>(h_.d);
    const int hc = static_cast<int>(h_.n_hc);
    const Q4DevMtp& mtp = w_.mtp();
    const DevMoe& moe = mtp.layer.moe;
    const int n_used = static_cast<int>(mtp.n_used);
    const int eff = static_cast<int>(h_.expert_ff);
    const int sff = static_cast<int>(h_.shexp_ff);
    float* last_r = m_mr_.as<float>() + static_cast<int64_t>(nb - 1) * hc * d;

    encode_gr(mtp.layer.gr_ffn, last_r, sc_.inject.as<float>(), 1, st);
    const float* mx = sc_.mixed.as<float>();
    kern::launch_matvec(moe.router.type, q4_mtp_mv(moe.router, sc_, mx, sc_.router.as<float>(), 1), st);
    kern::RouterArgs ra{sc_.router.as<float>(), sc_.exp_ids.as<int>(),          sc_.exp_w.as<float>(),
                        sc_.nan_rows.as<int>(), static_cast<int>(mtp.n_expert), n_used};
    kern::k_router_topk<<<1, 32, 0, st>>>(ra);

    auto mk_exp = [&](const DevMat& mat, const float* xf, float* y, int x_div) {
        kern::MatvecArgs a = q4_mtp_mv(mat, sc_, xf, y, 1);
        a.exp_ids = sc_.exp_ids.as<int>();
        a.exp_bytes = mat.exp_bytes;
        a.n_used = n_used;
        a.x_div = x_div;
        return a;
    };
    kern::launch_matvec(moe.gate_exps.type, mk_exp(moe.gate_exps, mx, sc_.exp_g.as<float>(), n_used), st);
    kern::launch_matvec(moe.up_exps.type, mk_exp(moe.up_exps, mx, sc_.exp_u.as<float>(), n_used), st);
    kern::launch_matvec_pair(moe.shexp_gate.type, moe.shexp_up.type,
                             {q4_mtp_mv(moe.shexp_gate, sc_, mx, sc_.sh_g.as<float>(), 1), moe.shexp_up.ptr(),
                              sc_.sh_u.as<float>(), moe.shexp_up.row_bytes, 0, static_cast<int>(moe.shexp_up.out_rows)},
                             st);
    kern::launch_silu_mul_q8(true,
                             {sc_.exp_g.as<float>(), sc_.exp_u.as<float>(), sc_.exp_act.as<float>(),
                              sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), eff, n_used},
                             st);
    kern::launch_matvec(moe.down_exps.type, mk_exp(moe.down_exps, sc_.exp_act.as<float>(), sc_.exp_down.as<float>(), 1),
                        st);
    kern::launch_silu_mul_q8(false,
                             {sc_.sh_g.as<float>(), sc_.sh_u.as<float>(), sc_.sh_act.as<float>(), sc_.xq.as<int8_t>(),
                              sc_.xmeta.as<kern::Q8Meta>(), sff, 1},
                             st);
    kern::launch_matvec(moe.shexp_down.type,
                        q4_mtp_mv(moe.shexp_down, sc_, sc_.sh_act.as<float>(), sc_.sh_down.as<float>(), 1), st);
    kern::MoeCombineArgs mc{sc_.y.as<float>(),
                            sc_.exp_down.as<float>(),
                            sc_.exp_w.as<float>(),
                            nullptr,
                            nullptr,
                            sc_.sh_down.as<float>(),
                            moe.shexp_gate_inp.as<float>(),
                            mx,
                            d,
                            n_used,
                            true};
    kern::k_moe_hc_combine<<<dim3(1, (d + 255) / 256), 256, 0, st>>>({mc, last_r, sc_.inject.as<float>(), hc});

    if (copy_hout) {
        cuda_check(cudaMemcpyAsync(slots_[slot].hout.raw(), last_r, static_cast<size_t>(hc) * d * sizeof(float),
                                   cudaMemcpyDeviceToDevice, st),
                   "q4 mtp hout");
    }
    encode_gr(mtp.gr_head, last_r, nullptr, 1, st);
    kern::MatvecArgs ha = q4_mtp_mv(w_.output(), sc_, sc_.mixed.as<float>(), m_mlog_.as<float>(), 1);
    if (!full_head_) {
        ha.w = trunc_head_.as<uint8_t>();
        ha.out_rows = static_cast<int>(vocab_.size());
    }
    kern::launch_matvec(w_.output().type, ha, st);
    const int32_t* map_p = full_head_ ? nullptr : map_dev_.as<int32_t>();
    kern::k_mtp_pick_p1<<<kQ4PickBlocks, 256, 0, st>>>(m_mlog_.as<float>(), map_p, static_cast<int>(rows()),
                                                       pick_part_.as<float>());
    kern::k_mtp_pick_p2<<<1, 32, 0, st>>>(pick_part_.as<float>(), kQ4PickBlocks, pick_out_.as<float>());
}

void Q4MtpEngine::encode_pass(int slot, int nb, bool kv_only, bool copy_hout, cudaStream_t st) {
    encode_qsa(slot, nb, kv_only, st);
    if (!kv_only) encode_moe_head(slot, nb, copy_hout, st);
}

void Q4MtpEngine::run_pass(const MtpPassReq& req, cudaStream_t st) {
    const int slot = req.slot;
    const int nb = req.nb;
    const int64_t pos0 = req.pos0;
    const bool kv_only = req.kv_only;
    if (nb < 1 || nb > backend::BMAX || pos0 + nb > max_ctx_) throw std::runtime_error("CUDA q4 MTP: out of range");
    int32_t ids[backend::BMAX];
    for (int b = 0; b < nb; ++b) ids[b] = backend::table_id(req.toks[b]);
    check_token_ids(ids, nb, h_.vocab, "CUDA q4 MTP");
    const size_t hcd_bytes = static_cast<size_t>(h_.n_hc) * h_.d * sizeof(float);
    uint8_t hv[backend::BMAX] = {};
    for (int b = 0; b < nb; ++b) {
        hv[b] = (req.hs[b] != nullptr) ? 1 : 0;
        if (req.hs[b]) {
            cuda_check(cudaMemcpyAsync(m_hin_.as<float>() + static_cast<int64_t>(b) * h_.n_hc * h_.d, req.hs[b],
                                       hcd_bytes, cudaMemcpyDeviceToDevice, st),
                       "q4 mtp hin");
        }
    }
    kern::StepParams sp{};
    sp.pos = static_cast<int32_t>(pos0);
    sp.nb = nb;
    cuda_check(cudaMemcpyAsync(m_step_.raw(), &sp, sizeof(sp), cudaMemcpyHostToDevice, st), "q4 mtp step");
    if (nb > 1) {
        kern::StepParams sp_last{};
        sp_last.pos = static_cast<int32_t>(pos0 + nb - 1);
        sp_last.nb = 1;
        cuda_check(cudaMemcpyAsync(m_step_last_.raw(), &sp_last, sizeof(sp_last), cudaMemcpyHostToDevice, st),
                   "q4 mtp step_last");
    }
    cuda_check(
        cudaMemcpyAsync(m_toks_.raw(), ids, static_cast<size_t>(nb) * sizeof(int32_t), cudaMemcpyHostToDevice, st),
        "q4 mtp toks");
    cuda_check(cudaMemcpyAsync(m_hvalid_.raw(), hv, static_cast<size_t>(nb), cudaMemcpyHostToDevice, st), "q4 mtp hv");
    if (use_graphs_ && !kv_only) {
        CudaGraphExec& g = fill_graphs_[static_cast<size_t>(slot) * backend::BMAX + (nb - 1)];
        q4_mtp_launch_graph(g, st, [&] { encode_pass(slot, nb, false, true, st); });
    } else {
        encode_pass(slot, nb, kv_only, !kv_only, st);
    }
    if (!kv_only) {
        cuda_check(cudaMemcpyAsync(h_pick_.as<float>(), pick_out_.raw(), 3 * sizeof(float), cudaMemcpyDeviceToHost, st),
                   "q4 mtp pick");
        if (keep_mlog_) {
            cuda_check(cudaMemcpyAsync(h_mlog_.as<float>() + static_cast<size_t>(slot) * h_.vocab, m_mlog_.raw(),
                                       rows() * sizeof(float), cudaMemcpyDeviceToHost, st),
                       "q4 mtp log");
        }
        slots_[slot].trk.pos = pos0;
        slots_[slot].trk.nb = nb;
    }
    cuda_check(cudaStreamSynchronize(st), "q4 mtp sync");
    stats_.passes += 1;
}

backend::MtpPick Q4MtpEngine::read_pick() const {
    const float* p = h_pick_.as<float>();
    int32_t r = -1;
    std::memcpy(&r, &p[0], sizeof(r));
    if (r < 0 || static_cast<size_t>(r) >= rows()) return {};
    return {token(static_cast<size_t>(r)), (p[2] > 0.0f) ? (1.0 / static_cast<double>(p[2])) : 1.0};
}

backend::MtpPick Q4MtpEngine::fill(const MtpFillReq& req, cudaStream_t st) {
    Q4MtpSlot& sl = slots_[req.slot];
    sync_vocab(sl, *req.tokens, req.next, st);
    const size_t hcd = static_cast<size_t>(h_.n_hc) * h_.d;
    auto h_of = [&](int64_t q, bool& stale) -> const float* {
        const backend::HLoc at = sl.trk.h_of(q, req.fw);
        stale = (at.src == backend::HSource::Unknown);
        if (at.src == backend::HSource::Pass) return req.d_trunk_h + at.row * hcd;
        return (at.src == backend::HSource::Saved) ? sl.hlast.as<float>() : nullptr;
    };
    int32_t toks[backend::BMAX];
    const float* hs[backend::BMAX];
    sl.trk.catch_up(
        {*req.tokens, req.pos, req.next}, {backend::BMAX, toks, hs},
        [&](int64_t q) {
            bool stale = false;
            const float* h = h_of(q, stale);
            if (stale) stats_.stale += 1;
            return h;
        },
        [&](int64_t p, int nb, bool want) { run_pass({req.slot, toks, nb, p, hs, !want}, st); });
    bool stale = false;
    const float* hl = h_of(req.pos - 1, stale);
    if (hl && hl != sl.hlast.as<float>()) {
        cuda_check(cudaMemcpyAsync(sl.hlast.raw(), hl, hcd * sizeof(float), cudaMemcpyDeviceToDevice, st),
                   "q4 mtp hlast");
    }
    sl.trk.after_fill(req.pos, req.next, !stale);
    return (req.next >= 0) ? read_pick() : backend::MtpPick{};
}

backend::MtpPick Q4MtpEngine::step(int slot, int32_t tok, cudaStream_t st) {
    Q4MtpSlot& sl = slots_[slot];
    if (sl.trk.nb == 0) throw std::logic_error("CUDA q4 MTP: step without fill");
    const int64_t pos0 = sl.trk.next_pos();
    if (pos0 >= max_ctx_) throw std::runtime_error("CUDA q4 MTP: context full");
    check_token_id(tok, h_.vocab, "CUDA q4 MTP");
    kern::StepParams sp{};
    sp.pos = static_cast<int32_t>(pos0);
    sp.nb = 1;
    const uint8_t hv = 1;
    cuda_check(cudaMemcpyAsync(m_step_.raw(), &sp, sizeof(sp), cudaMemcpyHostToDevice, st), "q4 mtp st sp");
    cuda_check(cudaMemcpyAsync(m_toks_.raw(), &tok, sizeof(int32_t), cudaMemcpyHostToDevice, st), "q4 mtp st tok");
    cuda_check(cudaMemcpyAsync(m_hvalid_.raw(), &hv, 1, cudaMemcpyHostToDevice, st), "q4 mtp st hv");
    cuda_check(cudaMemcpyAsync(m_hin_.raw(), sl.hout.raw(), sl.hout.bytes(), cudaMemcpyDeviceToDevice, st),
               "q4 mtp st hin");
    if (use_graphs_) {
        q4_mtp_launch_graph(step_graphs_[slot], st, [&] { encode_pass(slot, 1, false, true, st); });
    } else {
        encode_pass(slot, 1, false, true, st);
    }
    cuda_check(cudaMemcpyAsync(h_pick_.as<float>(), pick_out_.raw(), 3 * sizeof(float), cudaMemcpyDeviceToHost, st),
               "q4 mtp st pick");
    if (keep_mlog_) {
        cuda_check(cudaMemcpyAsync(h_mlog_.as<float>() + static_cast<size_t>(slot) * h_.vocab, m_mlog_.raw(),
                                   rows() * sizeof(float), cudaMemcpyDeviceToHost, st),
                   "q4 mtp st log");
    }
    cuda_check(cudaStreamSynchronize(st), "q4 mtp st sync");
    sl.trk.pos = pos0;
    sl.trk.nb = 1;
    stats_.passes += 1;
    return read_pick();
}

}  // namespace tona::cuda
