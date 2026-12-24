// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "backends/cuda/kernels/attn.h"
#include "backends/cuda/kernels/decode_fast.h"
#include "backends/cuda/kernels/deltanet.h"
#include "backends/cuda/kernels/matvec.h"
#include "backends/cuda/kernels/moe_ops.h"
#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/models/qwen35moe/runner.h"
#include "backends/cuda/models/qwen35moe/runner_ops.h"
#include "backends/cuda/offload_split.h"
#include "base/env.h"
#include "base/stall.h"

namespace tona::cuda {

namespace {

kern::MatvecArgs dense_mv(const DevMat& m, const Scratch& sc, const float* xf, float* y, int nb) {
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

struct ExpShape {
    int nb;
    int n_used;
    int x_div;
};

kern::MatvecArgs exp_mv(const DevMat& m, const Scratch& sc, const float* xf, float* y, ExpShape s) {
    kern::MatvecArgs a = dense_mv(m, sc, xf, y, s.nb);
    a.exp_ids = sc.exp_ids.as<int>();
    a.exp_bytes = m.exp_bytes;
    a.n_used = s.n_used;
    a.x_div = s.x_div;
    return a;
}

kern::MatvecPairArgs pair_mv(const kern::MatvecArgs& a0, const DevMat& m1, float* y1) {
    return {a0, m1.ptr(), y1, m1.row_bytes, m1.exp_bytes, static_cast<int>(m1.out_rows)};
}

}  // namespace

void Runner::encode_deltanet(int slot_idx, uint32_t l, uint32_t dn_idx, int nb) {
    cudaStream_t st = stream_.get();
    const DevDeltaNet& dn = w_.layers()[l].dn;
    const float* xn = sc_.xnorm.as<float>();
    const int kd = static_cast<int>(h_.dn_k_heads * h_.dn_head_dim);
    const int vd = static_cast<int>(h_.dn_v_heads * h_.dn_head_dim);
    const int ch = 2 * kd + vd;
    const int vh = static_cast<int>(h_.dn_v_heads);
    float* qkv_dst = sc_.qkv.as<float>();
    float* beta_dst = sc_.dn_beta.as<float>();
    float* alpha_dst = sc_.dn_alpha.as<float>();
    if (nb > 1 && pend_dn_qkv_.raw()) {
        const int64_t off = static_cast<int64_t>(slot_idx) * layout_.n_dn + dn_idx;
        qkv_dst = pend_dn_qkv_.as<float>() + off * backend::BMAX * ch;
        beta_dst = pend_dn_ba_.as<float>() + off * 2 * backend::BMAX * vh;
        alpha_dst = beta_dst + static_cast<int64_t>(backend::BMAX) * vh;
    }
    kern::launch_matvec_pair(dn.qkv.type, dn.gate.type,
                             pair_mv(dense_mv(dn.qkv, sc_, xn, qkv_dst, nb), dn.gate, sc_.dn_z.as<float>()), st);
    kern::launch_matvec_pair(dn.beta.type, dn.alpha.type,
                             pair_mv(dense_mv(dn.beta, sc_, xn, beta_dst, nb), dn.alpha, alpha_dst), st);

    kern::ConvSiluArgs ca{qkv_dst,
                          dn.conv1d.as<float>(),
                          slots_[slot_idx].live.dn_conv[dn_idx],
                          sc_.conv.as<float>(),
                          ch,
                          static_cast<int>(h_.dn_conv),
                          nb};
    kern::k_dn_conv_silu<<<(ch + 255) / 256, 256, 0, st>>>(ca);

    kern::DnL2Args la{sc_.conv.as<float>(),
                      sc_.dn_q.as<float>(),
                      sc_.dn_k.as<float>(),
                      sc_.dn_v.as<float>(),
                      kd,
                      vd,
                      static_cast<int>(h_.dn_k_heads),
                      static_cast<int>(h_.dn_head_dim),
                      h_.rms_eps};
    const int v_blks = (vd + 127) / 128;
    kern::k_dn_split_l2norm<<<dim3(2 * static_cast<int>(h_.dn_k_heads) + v_blks, nb), 128, 0, st>>>(la);

    kern::DeltaNetArgs da{sc_.dn_q.as<float>(),
                          sc_.dn_k.as<float>(),
                          sc_.dn_v.as<float>(),
                          sc_.dn_z.as<float>(),
                          beta_dst,
                          alpha_dst,
                          dn.dt_bias.as<float>(),
                          dn.a_log.as<float>(),
                          dn.ssm_norm.as<float>(),
                          slots_[slot_idx].live.dn_state[dn_idx],
                          sc_.dn_out.as<float>(),
                          static_cast<int>(h_.dn_k_heads),
                          vh,
                          static_cast<int>(h_.dn_head_dim),
                          nb,
                          h_.rms_eps,
                          false,
                          sc_.xq.as<int8_t>(),
                          sc_.xmeta.as<kern::Q8Meta>()};
    kern::launch_deltanet(da, st);

    if (h_.dn_head_dim != 128)
        kern::launch_quantize_q8(sc_.dn_out.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), vd, nb, st);
    kern::launch_matvec(dn.ssm_out.type, dense_mv(dn.ssm_out, sc_, sc_.dn_out.as<float>(), sc_.y.as<float>(), nb), st);
}

void Runner::encode_attn(int slot_idx, uint32_t l, uint32_t attn_idx, int nb) {
    cudaStream_t st = stream_.get();
    const DevAttn& at = w_.layers()[l].attn;
    const float* xn = sc_.xnorm.as<float>();
    kern::launch_matvec(at.q.type, dense_mv(at.q, sc_, xn, sc_.qfull.as<float>(), nb), st);
    kern::launch_matvec_pair(at.k.type, at.v.type,
                             pair_mv(dense_mv(at.k, sc_, xn, sc_.k.as<float>(), nb), at.v, sc_.v.as<float>()), st);

    kern::AttnPrepArgs pa{sc_.qfull.as<float>(),
                          sc_.k.as<float>(),
                          sc_.v.as<float>(),
                          at.q_norm.as<float>(),
                          at.k_norm.as<float>(),
                          w_.rope_inv_freq(),
                          sc_.step.as<kern::StepParams>(),
                          sc_.q.as<float>(),
                          sc_.gate.as<float>(),
                          slots_[slot_idx].kv_k[attn_idx].as<__half>(),
                          slots_[slot_idx].kv_v[attn_idx].as<__half>(),
                          static_cast<int>(h_.n_head),
                          static_cast<int>(h_.n_head_kv),
                          static_cast<int>(h_.head_dim),
                          static_cast<int>(h_.rope_dims),
                          w_.rope_mscale(),
                          h_.rms_eps};
    bind_kv_cold(slots_[slot_idx], attn_idx, pa);
    kern::k_attn_prep_q<<<dim3(h_.n_head, nb), 256, 0, st>>>(pa);
    kern::k_attn_prep_kv<<<dim3(h_.n_head_kv, nb), 256, 0, st>>>(pa);

    kern::AttnDecodeArgs da{sc_.q.as<float>(),
                            slots_[slot_idx].kv_k[attn_idx].as<__half>(),
                            slots_[slot_idx].kv_v[attn_idx].as<__half>(),
                            sc_.step.as<kern::StepParams>(),
                            sc_.part_o.as<float>(),
                            sc_.part_ml.as<float>(),
                            sc_.attn_out.as<float>(),
                            static_cast<int>(h_.n_head),
                            static_cast<int>(h_.n_head_kv),
                            static_cast<int>(h_.head_dim),
                            nb};
    bind_kv_cold(slots_[slot_idx], attn_idx, da);
    kern::launch_gqa_decode(da, st);

    const int aq = static_cast<int>(h_.n_head * h_.head_dim);
    kern::launch_attn_gate_q8(
        {sc_.attn_out.as<float>(), sc_.gate.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), aq, nb},
        st);
    kern::launch_matvec(at.o.type, dense_mv(at.o, sc_, sc_.attn_out.as<float>(), sc_.y.as<float>(), nb), st);
}

// resident: the shared expert runs on side_stream_ (joined in encode_moe_resident). It starts after the router matvec,
// so it streams while the top-k runs: DRAM idles there, while router and shared expert together would share it
void Runner::encode_layer_pre(int slot_idx, uint32_t l, int nb, bool resident) {
    cudaStream_t st = stream_.get();
    const DevLayer& dl = w_.layers()[l];
    launch_norm_q8(sc_.r.as<float>(), dl.attn_norm.as<float>(), sc_, h_, nb, st);
    if (dl.kind == Qwen35LayerKind::DeltaNet) {
        encode_deltanet(slot_idx, l, dn_idx_map_[l], nb);
    } else {
        encode_attn(slot_idx, l, attn_idx_map_[l], nb);
    }
    launch_add_norm_q8(dl.post_attn_norm.as<float>(), sc_, h_, nb, st);
    kern::launch_matvec(dl.moe.router.type,
                        dense_mv(dl.moe.router, sc_, sc_.xnorm.as<float>(), sc_.router.as<float>(), nb), st);
    kern::RouterArgs ra{sc_.router.as<float>(), sc_.exp_ids.as<int>(),         sc_.exp_w.as<float>(),
                        sc_.nan_rows.as<int>(), static_cast<int>(h_.n_expert), static_cast<int>(h_.n_expert_used)};
    sh_forked_ = resident && sh_fork_;
    if (sh_forked_) fork_layer_sh(l, nb);
    kern::k_router_topk<<<nb, 32, 0, st>>>(ra);
}

// The router of layer l + 1 on the input of layer l, the top Lookahead::kK experts per token, on the stream of the
// lookahead beside the layer (the logits go into the buffer of the lookahead, not into sc_.router)
void Runner::encode_lookahead(uint32_t l, int nb) {
    Lookahead& la = offload_->lookahead();
    cudaStream_t st = la.begin(offload_->route_event());
    const DevMat& next = w_.layers()[l + 1].moe.router;
    require_float_router(next.type);
    kern::launch_matvec(next.type, dense_mv(next, sc_, sc_.xnorm.as<float>(), la.d_logits(), nb), st);
    kern::RouterArgs ra{la.d_logits(), la.d_ids(), la.d_w(), nullptr, static_cast<int>(h_.n_expert), Lookahead::kK};
    kern::k_router_topk<<<nb, 32, 0, st>>>(ra);
    la.finish(nb);
}

void Runner::fork_layer_sh(uint32_t l, int nb) {
    cudaStream_t st = stream_.get(), side = side_stream_.get();
    cuda_check(cudaEventRecord(ev_fork_.get(), st), "rec fork");
    cuda_check(cudaStreamWaitEvent(side, ev_fork_.get(), 0), "wait fork");
    encode_layer_sh(l, nb, side, ev_sh_in_.get());
    cuda_check(cudaEventRecord(ev_sh_done_.get(), side), "rec sh_done");
}

void Runner::encode_moe_resident(uint32_t l, int nb) {  // sh_forked_: the shared expert runs on side_stream_
    cudaStream_t st = stream_.get();
    const DevMoe& moe = w_.layers()[l].moe;
    const float* xn = sc_.xnorm.as<float>();
    const int n_used = static_cast<int>(h_.n_expert_used);
    const int eff = static_cast<int>(h_.expert_ff);
    const int sff = static_cast<int>(h_.shexp_ff);

    kern::launch_matvec_pair(moe.gate_exps.type, moe.up_exps.type,
                             pair_mv(exp_mv(moe.gate_exps, sc_, xn, sc_.exp_g.as<float>(), {nb, n_used, n_used}),
                                     moe.up_exps, sc_.exp_u.as<float>()),
                             st);
    if (!sh_forked_)
        kern::launch_matvec_pair(
            moe.shexp_gate.type, moe.shexp_up.type,
            pair_mv(dense_mv(moe.shexp_gate, sc_, xn, sc_.sh_g.as<float>(), nb), moe.shexp_up, sc_.sh_u.as<float>()),
            st);
    // the shared pair reads sc_.xq, which the routed activation overwrites
    if (sh_forked_) cuda_check(cudaStreamWaitEvent(st, ev_sh_in_.get(), 0), "wait sh_in");

    kern::launch_silu_mul_q8(true,
                             {sc_.exp_g.as<float>(), sc_.exp_u.as<float>(), sc_.exp_act.as<float>(),
                              sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), eff, nb * n_used},
                             st);
    kern::launch_matvec(moe.down_exps.type,
                        exp_mv(moe.down_exps, sc_, sc_.exp_act.as<float>(), sc_.exp_down.as<float>(), {nb, n_used, 1}),
                        st);

    if (!sh_forked_) {
        kern::launch_silu_mul_q8(false,
                                 {sc_.sh_g.as<float>(), sc_.sh_u.as<float>(), sc_.sh_act.as<float>(),
                                  sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), sff, nb},
                                 st);
        kern::launch_matvec(moe.shexp_down.type,
                            dense_mv(moe.shexp_down, sc_, sc_.sh_act.as<float>(), sc_.sh_down.as<float>(), nb), st);
    } else {
        cuda_check(cudaStreamWaitEvent(st, ev_sh_done_.get(), 0), "wait sh_done");
    }

    kern::MoeCombineArgs mc{sc_.r.as<float>(),
                            sc_.exp_down.as<float>(),
                            sc_.exp_w.as<float>(),
                            nullptr,
                            nullptr,
                            sc_.sh_down.as<float>(),
                            moe.shexp_gate_inp.as<float>(),
                            xn,
                            static_cast<int>(h_.d),
                            n_used};
    kern::k_moe_combine<<<dim3(nb, (static_cast<int>(h_.d) + 255) / 256), 256, 0, st>>>(mc);
}

// after_pair: recorded behind the gate and up pair, the point from which sc_.xq may be overwritten
void Runner::encode_layer_sh(uint32_t l, int nb, cudaStream_t st, cudaEvent_t after_pair) {
    const DevMoe& moe = w_.layers()[l].moe;
    const float* xn = sc_.xnorm.as<float>();
    const int sff = static_cast<int>(h_.shexp_ff);
    kern::launch_matvec_pair(
        moe.shexp_gate.type, moe.shexp_up.type,
        pair_mv(dense_mv(moe.shexp_gate, sc_, xn, sc_.sh_g.as<float>(), nb), moe.shexp_up, sc_.sh_u.as<float>()), st);
    if (after_pair) cuda_check(cudaEventRecord(after_pair, st), "rec sh_in");
    // Dedicated sh_xq/sh_xmeta preserve sc_.xq/sc_.xmeta for routed experts launched after plan_layer.
    kern::launch_silu_mul_q8(false,
                             {sc_.sh_g.as<float>(), sc_.sh_u.as<float>(), sc_.sh_act.as<float>(),
                              sc_.sh_xq.as<int8_t>(), sc_.sh_xmeta.as<kern::Q8Meta>(), sff, nb},
                             st);
    kern::MatvecArgs sda = dense_mv(moe.shexp_down, sc_, sc_.sh_act.as<float>(), sc_.sh_down.as<float>(), nb);
    sda.xq = sc_.sh_xq.as<int8_t>();
    sda.meta = sc_.sh_xmeta.as<kern::Q8Meta>();
    kern::launch_matvec(moe.shexp_down.type, sda, st);
}

// Work items [first, first + count) of the layer's list (every kernel works per item, so two ranges give the same bits
// as one launch). The activations are quantized into their own buffers: xq still holds the input of the later range.
void Runner::encode_moe_offload_gpu(uint32_t l, int nb, int count, int first) {
    if (count <= 0) return;
    cudaStream_t st = stream_.get();
    const DevMoe& moe = w_.layers()[l].moe;
    const float* xn = sc_.xnorm.as<float>();
    const int eff = static_cast<int>(h_.expert_ff);
    const int64_t fe = static_cast<int64_t>(first) * eff;

    kern::MatvecArgs ga = dense_mv(moe.gate_exps, sc_, xn, sc_.exp_g.as<float>() + fe, nb);
    ga.exp_ids = offload_->d_gpu_slots() + first;
    ga.work_x_idx = offload_->d_gpu_xidx() + first;
    ga.exp_bytes = moe.gate_exps.exp_bytes;
    ga.n_work = count;
    kern::launch_matvec_pair(moe.gate_exps.type, moe.up_exps.type, pair_mv(ga, moe.up_exps, sc_.exp_u.as<float>() + fe),
                             st);

    int8_t* xq = sc_.exp_aq.as<int8_t>() + fe;
    kern::Q8Meta* xm = sc_.exp_am.as<kern::Q8Meta>() + fe / 32;
    kern::launch_silu_mul_q8(
        true,
        {sc_.exp_g.as<float>() + fe, sc_.exp_u.as<float>() + fe, sc_.exp_act.as<float>() + fe, xq, xm, eff, count}, st);
    kern::MatvecArgs da = dense_mv(moe.down_exps, sc_, sc_.exp_act.as<float>() + fe,
                                   sc_.exp_down.as<float>() + static_cast<int64_t>(first) * h_.d, nb);
    da.xq = xq;
    da.meta = xm;
    da.exp_ids = offload_->d_gpu_slots() + first;
    da.exp_bytes = moe.down_exps.exp_bytes;
    da.n_work = count;
    da.x_div = 1;
    kern::launch_matvec(moe.down_exps.type, da, st);
}

void Runner::launch_moe_combine(uint32_t l, int nb, bool has_cpu) {
    cudaStream_t st = stream_.get();
    const DevMoe& moe = w_.layers()[l].moe;
    kern::MoeCombineArgs mc{sc_.r.as<float>(),
                            sc_.exp_down.as<float>(),
                            sc_.exp_w.as<float>(),
                            offload_->d_tok_map(),
                            has_cpu ? offload_->d_cpu_fix() : nullptr,
                            sc_.sh_down.as<float>(),
                            moe.shexp_gate_inp.as<float>(),
                            sc_.xnorm.as<float>(),
                            static_cast<int>(h_.d),
                            static_cast<int>(h_.n_expert_used)};
    kern::k_moe_combine<<<dim3(nb, (static_cast<int>(h_.d) + 255) / 256), 256, 0, st>>>(mc);
}

void Runner::encode_pass_resident(int slot_idx, int nb) {
    cudaStream_t st = stream_.get();
    const int d = static_cast<int>(h_.d);
    const DevMat& emb = w_.tok_embd();
    kern::k_embed<<<dim3((d + 255) / 256, nb), 256, 0, st>>>(emb.ptr(), emb.type, emb.row_bytes, d,
                                                             sc_.step.as<kern::StepParams>(), sc_.r.as<float>());
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        encode_layer_pre(slot_idx, l, nb, true);
        encode_moe_resident(l, nb);
    }
    launch_norm_q8(sc_.r.as<float>(), w_.output_norm().as<float>(), sc_, h_, nb, st);
    kern::launch_matvec(w_.output().type, dense_mv(w_.output(), sc_, sc_.xnorm.as<float>(), sc_.logits.as<float>(), nb),
                        st);
}

void Runner::exec_resident(int slot_idx, int nb) {
    if (!use_graphs_) {
        encode_pass_resident(slot_idx, nb);
        return;
    }
    CudaGraphExec& g = graphs_[static_cast<size_t>(slot_idx) * backend::BMAX + (nb - 1)];
    launch_or_capture(g, stream_.get(), [&] { encode_pass_resident(slot_idx, nb); });
}

void Runner::exec_layer_pre(int slot_idx, uint32_t l, int nb) {
    if (!use_graphs_) {
        encode_layer_pre(slot_idx, l, nb);
        return;
    }
    const size_t idx = (static_cast<size_t>(slot_idx) * backend::BMAX + (nb - 1)) * h_.n_layer + l;
    launch_or_capture(graphs_pre_[idx], stream_.get(), [&] { encode_layer_pre(slot_idx, l, nb); });
}

void Runner::exec_layer_sh(uint32_t l, int nb) {
    if (!use_graphs_) {
        encode_layer_sh(l, nb, stream_.get());
        return;
    }
    const size_t idx = static_cast<size_t>(nb - 1) * h_.n_layer + l;
    launch_or_capture(graphs_sh_[idx], stream_.get(), [&] { encode_layer_sh(l, nb, stream_.get()); });
}

void Runner::exec_layer_hit(uint32_t l, int nb) {
    const int full_work = nb * static_cast<int>(h_.n_expert_used);
    const size_t idx = static_cast<size_t>(nb - 1) * h_.n_layer + l;
    launch_or_capture(graphs_hit_[idx], stream_.get(), [&] {
        encode_moe_offload_gpu(l, nb, full_work);
        launch_moe_combine(l, nb, false);
    });
}

void Runner::run_pass_offload(int slot_idx, int nb) {
    cudaStream_t st = stream_.get();
    const int d = static_cast<int>(h_.d);
    const DevMat& emb = w_.tok_embd();
    kern::k_embed<<<dim3((d + 255) / 256, nb), 256, 0, st>>>(emb.ptr(), emb.type, emb.row_bytes, d,
                                                             sc_.step.as<kern::StepParams>(), sc_.r.as<float>());
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        offload_->lookahead().fence(st);
        exec_layer_pre(slot_idx, l, nb);
        offload_->copy_route_d2h(sc_.exp_ids.as<int>(), sc_.exp_w.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.raw(), nb,
                                 st);
        if (l + 1 < h_.n_layer && lookahead_on(nb)) encode_lookahead(l, nb);
        // Overlap shared-expert graph on GPU with host ev_route sync + LRU lookup + worklist H2D.
        exec_layer_sh(l, nb);
        offload_->plan_layer(l, nb, work_plan_, st);
        // hits first: they run while the promoted experts are copied (TONA_CUDA_SPLIT_HITS=0: the old order)
        const bool done = run_gpu_experts(
            work_plan_, split_hits_, use_graphs_,
            [&](int count, int first) { encode_moe_offload_gpu(l, nb, count, first); },
            [&] { offload_->wait_promoted(l, st); }, [&] { exec_layer_hit(l, nb); });
        if (!done) {
            offload_->run_cpu_misses(l, nb, work_plan_);
            offload_->finish_layer(l, nb, work_plan_, st);
            launch_moe_combine(l, nb, work_plan_.n_cpu_exps > 0);
        }
    }
    launch_norm_q8(sc_.r.as<float>(), w_.output_norm().as<float>(), sc_, h_, nb, st);
    kern::launch_matvec(w_.output().type, dense_mv(w_.output(), sc_, sc_.xnorm.as<float>(), sc_.logits.as<float>(), nb),
                        st);
}

void Runner::check_sync_timeout(cudaError_t err) {
    if (err == cudaSuccess) return;
    if (err == cudaErrorLaunchTimeout) {
        const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        if (watchdog_.record_timeout(now)) {
            std::fprintf(stderr, "CUDA backend: repeated launch timeout within 60 s; exiting with EXIT_GPU_STALLED\n");
            std::exit(backend::EXIT_GPU_STALLED);
        }
    }
    cuda_check(err, "cudaStreamSynchronize");
}

void Runner::run_slot(int slot_idx, const int32_t* tokens, int nb, float* host_logits, bool backup) {
    kern::upload_quant_tables();
    SeqState& s = slots_[slot_idx];
    if (s.pos + nb > max_ctx_) throw std::runtime_error("CUDA backend: context length exceeded");
    ensure_kv_capacity(slot_idx, s.pos + nb);
    for (int i = 0; i < nb; ++i) {
        if (tokens[i] < 0 || tokens[i] >= static_cast<int32_t>(h_.vocab)) {
            throw std::runtime_error("CUDA backend: token outside vocabulary");
        }
    }
    cudaStream_t st = stream_.get();
    if (backup && nb > 1) copy_recurrent(s.live, s.backup, st);
    kern::StepParams sp{{}, static_cast<int32_t>(s.pos), nb, static_cast<int32_t>(s.rope_delta)};
    for (int i = 0; i < nb; ++i) sp.tokens[i] = tokens[i];
    cuda_check(cudaMemcpyAsync(sc_.step.raw(), &sp, sizeof(sp), cudaMemcpyHostToDevice, st), "upload step");
    if (w_.resident()) {
        exec_resident(slot_idx, nb);
    } else {
        run_pass_offload(slot_idx, nb);
    }
    if (mtp_) {
        float* dst = trunk_h_.as<float>() + static_cast<int64_t>(slot_idx) * backend::BMAX * h_.d;
        cuda_check(cudaMemcpyAsync(dst, sc_.r.raw(), static_cast<size_t>(nb) * h_.d * sizeof(float),
                                   cudaMemcpyDeviceToDevice, st),
                   "copy trunk_h");
        fw_pos_[slot_idx] = s.pos;
        fw_nb_[slot_idx] = nb;
    }
    if (host_logits) {
        cuda_check(cudaMemcpyAsync(host_logits, sc_.logits.raw(), static_cast<size_t>(nb) * h_.vocab * sizeof(float),
                                   cudaMemcpyDeviceToHost, st),
                   "copy logits");
    }
    cuda_check(cudaMemcpyAsync(h_nan_.as<int>(), sc_.nan_rows.raw(), sizeof(int), cudaMemcpyDeviceToHost, st),
               "copy nan count");
    check_sync_timeout(cudaStreamSynchronize(st));
    nan_rows_ = *h_nan_.as<int>();
}

const float* Runner::forward(const int* slots, const int* n, int k, const int32_t* tok, bool backup) {
    if (k < 1 || k > seqs()) throw std::logic_error("CUDA backend: invalid slot count in forward_multi");
    for (int i = 0; i < k; ++i) {
        if (slots[i] < 0 || slots[i] >= seqs()) throw std::logic_error("CUDA backend: slot index out of range");
        if (slots_[slots[i]].pending_nb != 0) throw std::logic_error("CUDA backend: forward without commit");
        if (n[i] < 1 || n[i] > backend::BMAX) throw std::logic_error("CUDA backend: pass width outside 1..8");
    }
    size_t row = 0;
    for (int i = 0; i < k; ++i) {
        const int sidx = slots[i];
        SeqState& s = slots_[sidx];
        run_slot(sidx, tok, n[i], h_logits_.as<float>() + row * h_.vocab, backup);
        s.pending_nb = n[i];
        for (int t = 0; t < n[i]; ++t) s.pending_tokens[t] = tok[t];
        tok += n[i];
        row += static_cast<size_t>(n[i]);
    }
    return h_logits_.as<float>();
}

}  // namespace tona::cuda
