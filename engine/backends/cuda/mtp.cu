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
#include "backends/cuda/mtp.h"
#include "backends/cuda/q35_shape_check.h"
#include "base/env.h"
#include "core/image_rows.h"
#include "gguf/quant.h"

namespace tona::cuda {
namespace {
constexpr int kPickBlocks = 64;

kern::MatvecArgs mtp_mv(const DevMat& m, const Scratch& sc, const float* xf, float* y, int nb) {
    kern::MatvecArgs a{};
    a.w = m.ptr();
    a.xq = sc.xq.as<int8_t>();
    a.meta = sc.xmeta.as<kern::Q8Meta>();
    a.xf = xf;
    a.y = y;
    a.row_bytes = m.row_bytes;
    a.k = static_cast<int>(m.k);
    a.out_rows = static_cast<int>(m.out_rows);
    a.n_used = 1;
    a.nb = nb;
    a.x_div = 1;
    return a;
}

void mtp_norm_q8(const float* x, const float* w, const Scratch& sc, const Qwen35Hparams& h, int nb, cudaStream_t st) {
    const int d = static_cast<int>(h.d);
    if (d >= 32 && (d % 32) == 0) {
        kern::launch_rmsnorm_q8(
            {x, w, sc.xnorm.as<float>(), sc.xq.as<int8_t>(), sc.xmeta.as<kern::Q8Meta>(), d, h.rms_eps}, nb, st);
        return;
    }
    kern::k_rmsnorm<<<nb, 256, 0, st>>>(x, w, sc.xnorm.as<float>(), d, h.rms_eps);
    kern::launch_quantize_q8(sc.xnorm.as<float>(), sc.xq.as<int8_t>(), sc.xmeta.as<kern::Q8Meta>(), d, nb, st);
}

}  // namespace

MtpEngine::MtpEngine(const Qwen35MoeModel& m, const Weights& w, Scratch& sc, const MtpConfig& cfg, cudaStream_t st)
    : w_(w), sc_(sc), h_(m.hp()), layout_(compute_seq_layout(h_)), max_ctx_(cfg.max_ctx), use_graphs_(cfg.use_graphs) {
    q35_check_shapes(h_);
    kern::upload_quant_tables();
    const int seqs = cfg.seqs;
    init_head(m, st);

    const size_t B = backend::BMAX;
    const size_t d = h_.d;
    m_step_.alloc(sizeof(kern::StepParams));
    m_toks_.alloc(B * sizeof(int32_t));
    m_hvalid_.alloc(B * sizeof(uint8_t));
    m_hin_.alloc(B * d * sizeof(float));
    m_mx_.alloc(B * 2 * d * sizeof(float));
    m_mq_.alloc(B * 2 * d);
    m_mmeta_.alloc(B * (2 * d / 32) * sizeof(kern::Q8Meta));
    m_mr_.alloc(B * d * sizeof(float));
    m_mlog_.alloc(rows() * sizeof(float));
    pick_part_.alloc(kPickBlocks * 3 * sizeof(float));
    pick_out_.alloc(3 * sizeof(float));
    h_pick_.alloc(3 * sizeof(float));
    alloc_bytes_ += m_step_.bytes() + m_toks_.bytes() + m_hvalid_.bytes() + m_hin_.bytes() + m_mx_.bytes() +
                    m_mq_.bytes() + m_mmeta_.bytes() + m_mr_.bytes() + m_mlog_.bytes() + pick_part_.bytes() +
                    pick_out_.bytes();

    slots_.resize(seqs);
    step_graphs_.resize(seqs);
    fill_graphs_.resize(static_cast<size_t>(seqs) * backend::BMAX);
    const size_t kv_bytes = static_cast<size_t>(max_ctx_) * layout_.kv_half_one;
    for (int s = 0; s < seqs; ++s) {
        slots_[s].kv_k.alloc(kv_bytes);
        slots_[s].kv_v.alloc(kv_bytes);
        slots_[s].hlast.alloc(d * sizeof(float));
        slots_[s].hlast_saved.alloc(d * sizeof(float));
        slots_[s].hout.alloc(d * sizeof(float));
        slots_[s].hlast.zero(st);
        slots_[s].hlast_saved.zero(st);
        slots_[s].hout.zero(st);
        alloc_bytes_ += 2 * kv_bytes + 3 * d * sizeof(float);
    }
}

void MtpEngine::init_head(const Qwen35MoeModel& m, cudaStream_t st) {
    head_rb_ = w_.output().row_bytes;
    const char* vf = env::text("TONA_MTP_VOCAB");
    full_head_ = (vf && std::string_view(vf) == "full");
    if (full_head_) return;
    const int64_t dyn = std::max<int64_t>(0, env::integer("TONA_MTP_DYN", 8192));
    vocab_ = backend::MtpVocabMap(backend::mtp_vocab_list(h_.vocab, backend::MtpList::Wide, vf, "cuda"),
                                  static_cast<size_t>(dyn), h_.vocab);
    (void)m;
    const size_t n_rows = vocab_.size();
    trunc_head_.alloc(n_rows * static_cast<size_t>(head_rb_));
    map_dev_.alloc(n_rows * sizeof(int32_t));
    cuda_check(cudaMemcpyAsync(map_dev_.raw(), vocab_.data(), n_rows * sizeof(int32_t), cudaMemcpyHostToDevice, st),
               "mtp map init");
    const int n_stat = static_cast<int>(vocab_.n_static());
    if (n_stat > 0) {
        kern::k_copy_head_rows<<<n_stat, 256, 0, st>>>(w_.output().ptr(), trunc_head_.as<uint8_t>(),
                                                       map_dev_.as<int32_t>(), 0, head_rb_, n_stat);
    }
    alloc_bytes_ += trunc_head_.bytes() + map_dev_.bytes();
}

void MtpEngine::sync_vocab(MtpSlot& s, const std::vector<int32_t>& tokens, int32_t next, cudaStream_t st) {
    if (full_head_) return;
    const size_t nstat = vocab_.n_static();
    const size_t dyn = vocab_.n_ctx();
    const auto [first, n] = vocab_.sync(tokens, next, s.trk.scan, [](size_t, int32_t, int32_t) {});
    for (size_t done = 0; done < n;) {
        const size_t beg = (first + done) % dyn;
        const size_t cnt = std::min(n - done, dyn - beg);
        cuda_check(cudaMemcpyAsync(map_dev_.as<int32_t>() + nstat + beg, vocab_.data() + nstat + beg,
                                   cnt * sizeof(int32_t), cudaMemcpyHostToDevice, st),
                   "mtp map sync");
        kern::k_copy_head_rows<<<static_cast<int>(cnt), 256, 0, st>>>(
            w_.output().ptr(), trunc_head_.as<uint8_t>(), map_dev_.as<int32_t>(), static_cast<int64_t>(nstat + beg),
            head_rb_, static_cast<int>(cnt));
        done += cnt;
    }
    stats_.dyn_rows += static_cast<int64_t>(n);
}

void MtpEngine::encode_mtp_attn(int slot, int nb, bool kv_only, cudaStream_t st) {
    const int d = static_cast<int>(h_.d);
    const int hd = static_cast<int>(h_.head_dim);
    const int nh = static_cast<int>(h_.n_head);
    const int nkv = static_cast<int>(h_.n_head_kv);
    const DevMtp& mtp = w_.mtp();
    const DevAttn& at = mtp.layer.attn;
    MtpSlot& sl = slots_[slot];

    kern::MtpInArgs ia{w_.tok_embd().ptr(),
                       w_.tok_embd().type,
                       w_.tok_embd().row_bytes,
                       mtp.enorm.as<float>(),
                       mtp.hnorm.as<float>(),
                       m_hin_.as<float>(),
                       m_hvalid_.as<uint8_t>(),
                       m_toks_.as<int32_t>(),
                       m_mx_.as<float>(),
                       d,
                       nb,
                       h_.rms_eps};
    kern::k_mtp_in<<<dim3(2, nb), 256, 0, st>>>(ia);
    kern::launch_quantize_q8(m_mx_.as<float>(), m_mq_.as<int8_t>(), m_mmeta_.as<kern::Q8Meta>(), 2 * d, nb, st);
    kern::MatvecArgs eha = mtp_mv(mtp.eh_proj, sc_, m_mx_.as<float>(), m_mr_.as<float>(), nb);
    eha.xq = m_mq_.as<int8_t>();
    eha.meta = m_mmeta_.as<kern::Q8Meta>();
    kern::launch_matvec(mtp.eh_proj.type, eha, st);

    mtp_norm_q8(m_mr_.as<float>(), mtp.layer.attn_norm.as<float>(), sc_, h_, nb, st);
    const float* xn = sc_.xnorm.as<float>();
    kern::launch_matvec_pair(at.k.type, at.v.type,
                             {mtp_mv(at.k, sc_, xn, sc_.k.as<float>(), nb), at.v.ptr(), sc_.v.as<float>(),
                              at.v.row_bytes, at.v.exp_bytes, static_cast<int>(at.v.out_rows)},
                             st);
    if (!kv_only) kern::launch_matvec(at.q.type, mtp_mv(at.q, sc_, xn, sc_.qfull.as<float>(), nb), st);

    kern::AttnPrepArgs pa{sc_.qfull.as<float>(),
                          sc_.k.as<float>(),
                          sc_.v.as<float>(),
                          at.q_norm.as<float>(),
                          at.k_norm.as<float>(),
                          w_.rope_inv_freq(),
                          m_step_.as<kern::StepParams>(),
                          sc_.q.as<float>(),
                          sc_.gate.as<float>(),
                          sl.kv_k.as<__half>(),
                          sl.kv_v.as<__half>(),
                          nh,
                          nkv,
                          hd,
                          static_cast<int>(h_.rope_dims),
                          w_.rope_mscale(),
                          h_.rms_eps};
    kern::k_attn_prep_kv<<<dim3(nkv, nb), 256, 0, st>>>(pa);
    if (kv_only) return;

    kern::k_attn_prep_q<<<dim3(nh, nb), 256, 0, st>>>(pa);
    kern::AttnDecodeArgs da{sc_.q.as<float>(),
                            sl.kv_k.as<__half>(),
                            sl.kv_v.as<__half>(),
                            m_step_.as<kern::StepParams>(),
                            sc_.part_o.as<float>(),
                            sc_.part_ml.as<float>(),
                            sc_.attn_out.as<float>(),
                            nh,
                            nkv,
                            hd,
                            nb};
    kern::launch_gqa_decode(da, st);
    const int aq = nh * hd;
    kern::launch_attn_gate_q8(
        {sc_.attn_out.as<float>(), sc_.gate.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), aq, nb},
        st);
    kern::launch_matvec(at.o.type, mtp_mv(at.o, sc_, sc_.attn_out.as<float>(), sc_.y.as<float>(), nb), st);
}

void MtpEngine::encode_mtp_moe_head(int slot, int nb, bool copy_hout, cudaStream_t st) {
    const int d = static_cast<int>(h_.d);
    const DevMtp& mtp = w_.mtp();
    const DevMoe& moe = mtp.layer.moe;
    const float* xn = sc_.xnorm.as<float>();
    const int n_used = static_cast<int>(h_.n_expert_used);
    const int eff = static_cast<int>(h_.expert_ff);
    const int sff = static_cast<int>(h_.shexp_ff);
    if (d >= 32 && (d % 32) == 0) {
        kern::launch_rmsnorm_q8(
            {m_mr_.as<float>(), mtp.layer.post_attn_norm.as<float>(), sc_.xnorm.as<float>(), sc_.xq.as<int8_t>(),
             sc_.xmeta.as<kern::Q8Meta>(), d, h_.rms_eps, m_mr_.as<float>(), sc_.y.as<float>()},
            nb, st);
    } else {
        kern::k_add_residual<<<(nb * d + 255) / 256, 256, 0, st>>>(m_mr_.as<float>(), sc_.y.as<float>(), nb * d);
        mtp_norm_q8(m_mr_.as<float>(), mtp.layer.post_attn_norm.as<float>(), sc_, h_, nb, st);
    }
    kern::launch_matvec(moe.router.type, mtp_mv(moe.router, sc_, xn, sc_.router.as<float>(), nb), st);
    kern::k_router_topk<<<nb, 32, 0, st>>>({sc_.router.as<float>(), sc_.exp_ids.as<int>(), sc_.exp_w.as<float>(),
                                            sc_.nan_rows.as<int>(), static_cast<int>(h_.n_expert), n_used});
    auto mk_exp = [&](const DevMat& mat, const float* xf, float* y, int x_div) {
        kern::MatvecArgs a = mtp_mv(mat, sc_, xf, y, nb);
        a.exp_ids = sc_.exp_ids.as<int>();
        a.exp_bytes = mat.exp_bytes;
        a.n_used = n_used;
        a.x_div = x_div;
        return a;
    };
    auto pair = [](const kern::MatvecArgs& a0, const DevMat& m1, float* y1) -> kern::MatvecPairArgs {
        return {a0, m1.ptr(), y1, m1.row_bytes, m1.exp_bytes, static_cast<int>(m1.out_rows)};
    };
    kern::launch_matvec_pair(
        moe.gate_exps.type, moe.up_exps.type,
        pair(mk_exp(moe.gate_exps, xn, sc_.exp_g.as<float>(), n_used), moe.up_exps, sc_.exp_u.as<float>()), st);
    kern::launch_matvec_pair(
        moe.shexp_gate.type, moe.shexp_up.type,
        pair(mtp_mv(moe.shexp_gate, sc_, xn, sc_.sh_g.as<float>(), nb), moe.shexp_up, sc_.sh_u.as<float>()), st);
    kern::launch_silu_mul_q8(true,
                             {sc_.exp_g.as<float>(), sc_.exp_u.as<float>(), sc_.exp_act.as<float>(),
                              sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), eff, nb * n_used},
                             st);
    kern::launch_matvec(moe.down_exps.type, mk_exp(moe.down_exps, sc_.exp_act.as<float>(), sc_.exp_down.as<float>(), 1),
                        st);
    kern::launch_silu_mul_q8(false,
                             {sc_.sh_g.as<float>(), sc_.sh_u.as<float>(), sc_.sh_act.as<float>(), sc_.xq.as<int8_t>(),
                              sc_.xmeta.as<kern::Q8Meta>(), sff, nb},
                             st);
    kern::launch_matvec(moe.shexp_down.type,
                        mtp_mv(moe.shexp_down, sc_, sc_.sh_act.as<float>(), sc_.sh_down.as<float>(), nb), st);
    kern::k_moe_combine<<<dim3(nb, (d + 255) / 256), 256, 0, st>>>(
        {m_mr_.as<float>(), sc_.exp_down.as<float>(), sc_.exp_w.as<float>(), nullptr, nullptr, sc_.sh_down.as<float>(),
         moe.shexp_gate_inp.as<float>(), xn, d, n_used});
    encode_mtp_pick(slot, nb, copy_hout, st);
}

void MtpEngine::encode_mtp_pick(int slot, int nb, bool copy_hout, cudaStream_t st) {
    const int d = static_cast<int>(h_.d);
    const DevMtp& mtp = w_.mtp();
    MtpSlot& sl = slots_[slot];
    const float* last_r = m_mr_.as<float>() + static_cast<int64_t>(nb - 1) * d;
    if (copy_hout) {
        cuda_check(cudaMemcpyAsync(sl.hout.raw(), last_r, static_cast<size_t>(d) * sizeof(float),
                                   cudaMemcpyDeviceToDevice, st),
                   "mtp copy hout");
    }
    mtp_norm_q8(last_r, mtp.shared_head_norm.as<float>(), sc_, h_, 1, st);
    kern::MatvecArgs ha = mtp_mv(w_.output(), sc_, sc_.xnorm.as<float>(), m_mlog_.as<float>(), 1);
    if (!full_head_) {
        ha.w = trunc_head_.as<uint8_t>();
        ha.out_rows = static_cast<int>(vocab_.size());
    }
    kern::launch_matvec(w_.output().type, ha, st);
    const int32_t* map_p = full_head_ ? nullptr : map_dev_.as<int32_t>();
    kern::k_mtp_pick_p1<<<kPickBlocks, 256, 0, st>>>(m_mlog_.as<float>(), map_p, static_cast<int>(rows()),
                                                     pick_part_.as<float>());
    kern::k_mtp_pick_p2<<<1, 32, 0, st>>>(pick_part_.as<float>(), kPickBlocks, pick_out_.as<float>());
}

void MtpEngine::encode_mtp_pass(int slot, int nb, bool kv_only, bool copy_hout, cudaStream_t st) {
    encode_mtp_attn(slot, nb, kv_only, st);
    if (!kv_only) encode_mtp_moe_head(slot, nb, copy_hout, st);
}

void MtpEngine::run_pass(const MtpPassReq& req, cudaStream_t st) {
    const int slot = req.slot;
    const int nb = req.nb;
    const int64_t pos0 = req.pos0;
    const bool kv_only = req.kv_only;
    if (nb < 1 || nb > backend::BMAX || pos0 + nb > max_ctx_) throw std::runtime_error("CUDA MTP: pass out of range");
    const size_t d_bytes = static_cast<size_t>(h_.d) * sizeof(float);
    uint8_t hv[backend::BMAX] = {};
    int32_t ids[backend::BMAX];
    for (int b = 0; b < nb; ++b) {
        ids[b] = backend::table_id(req.toks[b]);
        if (ids[b] < 0 || static_cast<uint32_t>(ids[b]) >= h_.vocab) {
            throw std::runtime_error("CUDA MTP: token outside vocabulary");
        }
        hv[b] = (req.hs[b] != nullptr) ? 1 : 0;
        if (req.hs[b]) {
            cuda_check(cudaMemcpyAsync(m_hin_.as<float>() + static_cast<int64_t>(b) * h_.d, req.hs[b], d_bytes,
                                       cudaMemcpyDeviceToDevice, st),
                       "mtp stage h");
        }
    }
    kern::StepParams sp{};
    sp.pos = static_cast<int32_t>(pos0);
    sp.nb = nb;
    cuda_check(cudaMemcpyAsync(m_step_.raw(), &sp, sizeof(sp), cudaMemcpyHostToDevice, st), "mtp step");
    cuda_check(
        cudaMemcpyAsync(m_toks_.raw(), ids, static_cast<size_t>(nb) * sizeof(int32_t), cudaMemcpyHostToDevice, st),
        "mtp toks");
    cuda_check(cudaMemcpyAsync(m_hvalid_.raw(), hv, static_cast<size_t>(nb), cudaMemcpyHostToDevice, st), "mtp hvalid");

    if (use_graphs_ && !kv_only) {
        CudaGraphExec& g = fill_graphs_[static_cast<size_t>(slot) * backend::BMAX + (nb - 1)];
        launch_or_capture_graph(g, st, [&] { encode_mtp_pass(slot, nb, false, true, st); });
    } else {
        encode_mtp_pass(slot, nb, kv_only, !kv_only, st);
    }
    if (!kv_only) {
        cuda_check(cudaMemcpyAsync(h_pick_.as<float>(), pick_out_.raw(), 3 * sizeof(float), cudaMemcpyDeviceToHost, st),
                   "mtp d2h pick");
        if (keep_mlog_) {
            cuda_check(cudaMemcpyAsync(h_mlog_.as<float>() + static_cast<size_t>(slot) * h_.vocab, m_mlog_.raw(),
                                       rows() * sizeof(float), cudaMemcpyDeviceToHost, st),
                       "mtp d2h logits");
        }
        slots_[slot].trk.pos = pos0;
        slots_[slot].trk.nb = nb;
    }
    cuda_check(cudaStreamSynchronize(st), "mtp sync");
    stats_.passes += 1;
}

backend::MtpPick MtpEngine::read_pick() const {
    const float* p = h_pick_.as<float>();
    int32_t r = -1;
    std::memcpy(&r, &p[0], sizeof(r));
    if (r < 0 || static_cast<size_t>(r) >= rows()) return {};
    return {token(static_cast<size_t>(r)), (p[2] > 0.0f) ? (1.0 / static_cast<double>(p[2])) : 1.0};
}

backend::MtpPick MtpEngine::fill(const MtpFillReq& req, cudaStream_t st) {
    MtpSlot& sl = slots_[req.slot];
    sync_vocab(sl, *req.tokens, req.next, st);
    auto h_of = [&](int64_t q, bool& stale) -> const float* {
        const backend::HLoc at = sl.trk.h_of(q, req.fw);
        stale = (at.src == backend::HSource::Unknown);
        if (at.src == backend::HSource::Pass) return req.d_trunk_h + at.row * h_.d;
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
        cuda_check(cudaMemcpyAsync(sl.hlast.raw(), hl, static_cast<size_t>(h_.d) * sizeof(float),
                                   cudaMemcpyDeviceToDevice, st),
                   "mtp save hlast");
    }
    sl.trk.after_fill(req.pos, req.next, !stale);
    return (req.next >= 0) ? read_pick() : backend::MtpPick{};
}

backend::MtpPick MtpEngine::step(int slot, int32_t tok, cudaStream_t st) {
    MtpSlot& sl = slots_[slot];
    if (sl.trk.nb == 0) throw std::logic_error("CUDA MTP: mtp_step without a fill");
    const int64_t pos0 = sl.trk.next_pos();
    if (pos0 >= max_ctx_) throw std::runtime_error("CUDA MTP: context full");
    if (tok < 0 || static_cast<uint32_t>(tok) >= h_.vocab) throw std::runtime_error("CUDA MTP: token outside vocab");

    kern::StepParams sp{};
    sp.pos = static_cast<int32_t>(pos0);
    sp.nb = 1;
    const uint8_t hv = 1;
    cuda_check(cudaMemcpyAsync(m_step_.raw(), &sp, sizeof(sp), cudaMemcpyHostToDevice, st), "mtp step sp");
    cuda_check(cudaMemcpyAsync(m_toks_.raw(), &tok, sizeof(int32_t), cudaMemcpyHostToDevice, st), "mtp step tok");
    cuda_check(cudaMemcpyAsync(m_hvalid_.raw(), &hv, 1, cudaMemcpyHostToDevice, st), "mtp step hv");
    cuda_check(cudaMemcpyAsync(m_hin_.raw(), sl.hout.raw(), static_cast<size_t>(h_.d) * sizeof(float),
                               cudaMemcpyDeviceToDevice, st),
               "mtp step hin");

    if (use_graphs_) {
        launch_or_capture_graph(step_graphs_[slot], st, [&] { encode_mtp_pass(slot, 1, false, true, st); });
    } else {
        encode_mtp_pass(slot, 1, false, true, st);
    }

    cuda_check(cudaMemcpyAsync(h_pick_.as<float>(), pick_out_.raw(), 3 * sizeof(float), cudaMemcpyDeviceToHost, st),
               "mtp step d2h pick");
    if (keep_mlog_) {
        cuda_check(cudaMemcpyAsync(h_mlog_.as<float>() + static_cast<size_t>(slot) * h_.vocab, m_mlog_.raw(),
                                   rows() * sizeof(float), cudaMemcpyDeviceToHost, st),
                   "mtp step d2h logits");
    }
    cuda_check(cudaStreamSynchronize(st), "mtp step sync");
    sl.trk.pos = pos0;
    sl.trk.nb = 1;
    stats_.passes += 1;
    return read_pick();
}

void MtpEngine::step_multi(const int* slots, const int32_t* toks, int k, backend::MtpPick* out, cudaStream_t st) {
    for (int i = 0; i < k; ++i) out[i] = step(slots[i], toks[i], st);
}

void MtpEngine::prefill_kv(int slot, const int32_t* toks, int n, int64_t pos0, const float* d_H, cudaStream_t st) {
    MtpSlot& sl = slots_[slot];
    const float* hs[backend::BMAX];
    for (int i = 0; i < n; i += backend::BMAX) {
        const int nb = std::min(backend::BMAX, n - i);
        for (int b = 0; b < nb; ++b) {
            const int idx = i + b;
            if (idx == 0) {
                hs[b] = (pos0 > 0 && sl.trk.hlast_pos == pos0 - 1) ? sl.hlast.as<float>() : nullptr;
            } else {
                hs[b] = d_H + static_cast<int64_t>(idx - 1) * h_.d;
            }
        }
        run_pass({slot, toks + i, nb, pos0 + i, hs, true}, st);
    }
    if (n > 0) {
        cuda_check(cudaMemcpyAsync(sl.hlast.raw(), d_H + static_cast<int64_t>(n - 1) * h_.d,
                                   static_cast<size_t>(h_.d) * sizeof(float), cudaMemcpyDeviceToDevice, st),
                   "mtp pf hlast");
        sl.trk.after_prefill(pos0 + n);
        sl.trk.nb = 0;
    }
}

void MtpEngine::finish_prefill_kv(int slot, int64_t end_pos, const float* d_last_h, cudaStream_t st) {
    MtpSlot& sl = slots_[slot];
    cuda_check(cudaMemcpyAsync(sl.hlast.raw(), d_last_h, static_cast<size_t>(h_.d) * sizeof(float),
                               cudaMemcpyDeviceToDevice, st),
               "mtp pf hlast");
    sl.trk.after_prefill(end_pos);
    sl.trk.nb = 0;
    stats_.passes += 1;
}

void MtpEngine::on_target_commit(int slot, int64_t old_pos, int32_t tok0) {
    slots_[slot].trk.on_target_pass(old_pos, tok0);
}
void MtpEngine::on_save(int slot, cudaStream_t st) {
    MtpSlot& sl = slots_[slot];
    cuda_check(cudaMemcpyAsync(sl.hlast_saved.raw(), sl.hlast.raw(), sl.hlast.bytes(), cudaMemcpyDeviceToDevice, st),
               "mtp save");
    sl.trk.on_save();
}
void MtpEngine::on_load(int slot, int64_t snap_pos, cudaStream_t st) {
    MtpSlot& sl = slots_[slot];
    cuda_check(cudaMemcpyAsync(sl.hlast.raw(), sl.hlast_saved.raw(), sl.hlast.bytes(), cudaMemcpyDeviceToDevice, st),
               "mtp load");
    sl.trk.on_load(snap_pos);
}
void MtpEngine::on_unstash(int slot, cudaStream_t st) {
    MtpSlot& sl = slots_[slot];
    sl.hlast.zero(st), sl.hlast_saved.zero(st), sl.hout.zero(st);
    sl.trk.on_unstash_reset();
}
void MtpEngine::on_reset(int slot, cudaStream_t st) {
    MtpSlot& sl = slots_[slot];
    sl.hlast.zero(st), sl.hout.zero(st);
    sl.trk.on_reset(), sl.trk.nb = 0;
}
void MtpEngine::on_recover() {
    for (auto& g : step_graphs_) g.reset();
    for (auto& g : fill_graphs_) g.reset();
}
void MtpEngine::keep_logits(bool on) {
    if (on && !h_mlog_.as<float>()) h_mlog_.alloc(static_cast<size_t>(slots_.size()) * h_.vocab * sizeof(float));
    keep_mlog_ = on && (h_mlog_.as<float>() != nullptr);
}
const float* MtpEngine::logits(int slot) const {
    return keep_mlog_ ? (h_mlog_.as<float>() + static_cast<size_t>(slot) * h_.vocab) : nullptr;
}

}  // namespace tona::cuda
