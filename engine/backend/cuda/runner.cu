#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "backend/cuda/kernels/attn.h"
#include "backend/cuda/kernels/deltanet.h"
#include "backend/cuda/kernels/matvec.h"
#include "backend/cuda/kernels/moe_ops.h"
#include "backend/cuda/kernels/ops.h"
#include "backend/cuda/runner.h"
#include "backend/env.h"
#include "backend/stall.h"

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

template <typename Fn>
void launch_or_capture(CudaGraphExec& g, cudaStream_t st, Fn&& fn) {
    if (!g) {
        cuda_check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "graph begin capture");
        fn();
        cudaGraph_t raw = nullptr;
        cuda_check(cudaStreamEndCapture(st, &raw), "graph end capture");
        cudaGraphExec_t exec = nullptr;
        cudaError_t err = cudaGraphInstantiate(&exec, raw, 0);
        cudaGraphDestroy(raw);
        cuda_check(err, "graph instantiate");
        g.set(exec);
    }
    cuda_check(cudaGraphLaunch(g.get(), st), "cudaGraphLaunch");
}

}  // namespace

Runner::Runner(const DeviceInfo& dev, const Weights& w, const Qwen35MoeModel& m, int64_t max_ctx, int seqs)
    : dev_(dev), w_(w), h_(m.hp()), layout_(compute_seq_layout(h_)), max_ctx_(max_ctx) {
    if (h_.n_expert > 512) throw std::runtime_error("CUDA backend: n_expert > 512 is not supported");
    if (h_.head_dim > 256) throw std::runtime_error("CUDA backend: head_dim > 256 is not supported");
    if (h_.dn_conv > 8) throw std::runtime_error("CUDA backend: dn_conv > 8 is not supported");
    kern::upload_quant_tables();
    use_graphs_ = (env::integer("TONA_CUDA_GRAPH", 1) != 0);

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

    sc_ = alloc_scratch(h_, kern::kAttnSplits, sizeof(kern::StepParams), sizeof(kern::Q8Meta), stream_.get());
    slots_.reserve(seqs);
    for (int s = 0; s < seqs; ++s) slots_.push_back(make_seq(h_, layout_, max_ctx_, stream_.get()));
    if (w_.resident()) {
        graphs_.resize(static_cast<size_t>(seqs) * backend::BMAX);
    } else {
        offload_ = std::make_unique<OffloadEngine>(w_, h_);
        graphs_pre_.resize(static_cast<size_t>(seqs) * backend::BMAX * h_.n_layer);
        graphs_sh_.resize(static_cast<size_t>(backend::BMAX) * h_.n_layer);
        graphs_hit_.resize(static_cast<size_t>(backend::BMAX) * h_.n_layer);
    }
    h_logits_.alloc(static_cast<size_t>(seqs) * backend::BMAX * h_.vocab * sizeof(float));
    h_nan_.alloc(sizeof(int));
    *h_nan_.as<int>() = 0;
    alloc_bytes_ =
        sc_.total_bytes + (offload_ ? offload_->allocated_bytes() : 0) +
        static_cast<size_t>(seqs) * (3 * layout_.recurrent + static_cast<size_t>(max_ctx_) * layout_.kv_row());
    stream_.sync();
}

void Runner::encode_deltanet(int slot_idx, uint32_t l, uint32_t dn_idx, int nb) {
    cudaStream_t st = stream_.get();
    const DevDeltaNet& dn = w_.layers()[l].dn;
    const float* xn = sc_.xnorm.as<float>();
    kern::launch_matvec(dn.qkv.type, dense_mv(dn.qkv, sc_, xn, sc_.qkv.as<float>(), nb), st);
    kern::launch_matvec(dn.gate.type, dense_mv(dn.gate, sc_, xn, sc_.dn_z.as<float>(), nb), st);
    kern::launch_matvec(dn.beta.type, dense_mv(dn.beta, sc_, xn, sc_.dn_beta.as<float>(), nb), st);
    kern::launch_matvec(dn.alpha.type, dense_mv(dn.alpha, sc_, xn, sc_.dn_alpha.as<float>(), nb), st);

    const int kd = static_cast<int>(h_.dn_k_heads * h_.dn_head_dim);
    const int vd = static_cast<int>(h_.dn_v_heads * h_.dn_head_dim);
    const int ch = 2 * kd + vd;
    kern::ConvSiluArgs ca{sc_.qkv.as<float>(),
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
                          sc_.dn_beta.as<float>(),
                          sc_.dn_alpha.as<float>(),
                          dn.dt_bias.as<float>(),
                          dn.a_log.as<float>(),
                          dn.ssm_norm.as<float>(),
                          slots_[slot_idx].live.dn_state[dn_idx],
                          sc_.dn_out.as<float>(),
                          static_cast<int>(h_.dn_k_heads),
                          static_cast<int>(h_.dn_v_heads),
                          static_cast<int>(h_.dn_head_dim),
                          nb,
                          h_.rms_eps};
    kern::launch_deltanet(da, st);

    kern::launch_quantize_q8(sc_.dn_out.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), vd, nb, st);
    kern::launch_matvec(dn.ssm_out.type, dense_mv(dn.ssm_out, sc_, sc_.dn_out.as<float>(), sc_.y.as<float>(), nb), st);
}

void Runner::encode_attn(int slot_idx, uint32_t l, uint32_t attn_idx, int nb) {
    cudaStream_t st = stream_.get();
    const DevAttn& at = w_.layers()[l].attn;
    const float* xn = sc_.xnorm.as<float>();
    kern::launch_matvec(at.q.type, dense_mv(at.q, sc_, xn, sc_.qfull.as<float>(), nb), st);
    kern::launch_matvec(at.k.type, dense_mv(at.k, sc_, xn, sc_.k.as<float>(), nb), st);
    kern::launch_matvec(at.v.type, dense_mv(at.v, sc_, xn, sc_.v.as<float>(), nb), st);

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
    kern::launch_gqa_decode(da, st);

    const int aq = static_cast<int>(h_.n_head * h_.head_dim);
    kern::k_attn_gate<<<(nb * aq + 255) / 256, 256, 0, st>>>(sc_.attn_out.as<float>(), sc_.gate.as<float>(), nb * aq);
    kern::launch_quantize_q8(sc_.attn_out.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), aq, nb, st);
    kern::launch_matvec(at.o.type, dense_mv(at.o, sc_, sc_.attn_out.as<float>(), sc_.y.as<float>(), nb), st);
}

void Runner::encode_layer_pre(int slot_idx, uint32_t l, int nb) {
    cudaStream_t st = stream_.get();
    const int d = static_cast<int>(h_.d);
    const DevLayer& dl = w_.layers()[l];
    kern::k_rmsnorm<<<nb, 256, 0, st>>>(sc_.r.as<float>(), dl.attn_norm.as<float>(), sc_.xnorm.as<float>(), d,
                                        h_.rms_eps);
    kern::launch_quantize_q8(sc_.xnorm.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), d, nb, st);
    if (dl.kind == Qwen35LayerKind::DeltaNet) {
        encode_deltanet(slot_idx, l, dn_idx_map_[l], nb);
    } else {
        encode_attn(slot_idx, l, attn_idx_map_[l], nb);
    }
    kern::k_add_residual<<<(nb * d + 255) / 256, 256, 0, st>>>(sc_.r.as<float>(), sc_.y.as<float>(), nb * d);
    kern::k_rmsnorm<<<nb, 256, 0, st>>>(sc_.r.as<float>(), dl.post_attn_norm.as<float>(), sc_.xnorm.as<float>(), d,
                                        h_.rms_eps);
    kern::launch_quantize_q8(sc_.xnorm.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), d, nb, st);
    kern::launch_matvec(dl.moe.router.type,
                        dense_mv(dl.moe.router, sc_, sc_.xnorm.as<float>(), sc_.router.as<float>(), nb), st);
    kern::RouterArgs ra{sc_.router.as<float>(), sc_.exp_ids.as<int>(),         sc_.exp_w.as<float>(),
                        sc_.nan_rows.as<int>(), static_cast<int>(h_.n_expert), static_cast<int>(h_.n_expert_used)};
    kern::k_router_topk<<<nb, 256, 0, st>>>(ra);
}

void Runner::encode_moe_resident(uint32_t l, int nb) {
    cudaStream_t st = stream_.get();
    const DevMoe& moe = w_.layers()[l].moe;
    const float* xn = sc_.xnorm.as<float>();
    const int n_used = static_cast<int>(h_.n_expert_used);
    const int eff = static_cast<int>(h_.expert_ff);
    const int sff = static_cast<int>(h_.shexp_ff);

    kern::launch_matvec(moe.gate_exps.type, exp_mv(moe.gate_exps, sc_, xn, sc_.exp_g.as<float>(), {nb, n_used, n_used}),
                        st);
    kern::launch_matvec(moe.up_exps.type, exp_mv(moe.up_exps, sc_, xn, sc_.exp_u.as<float>(), {nb, n_used, n_used}),
                        st);
    const int exp_n = nb * n_used * eff;
    kern::k_silu_mul_det<<<(exp_n + 255) / 256, 256, 0, st>>>(sc_.exp_g.as<float>(), sc_.exp_u.as<float>(),
                                                              sc_.exp_act.as<float>(), exp_n);

    kern::launch_matvec(moe.shexp_gate.type, dense_mv(moe.shexp_gate, sc_, xn, sc_.sh_g.as<float>(), nb), st);
    kern::launch_matvec(moe.shexp_up.type, dense_mv(moe.shexp_up, sc_, xn, sc_.sh_u.as<float>(), nb), st);
    const int sh_n = nb * sff;
    kern::k_silu_mul<<<(sh_n + 255) / 256, 256, 0, st>>>(sc_.sh_g.as<float>(), sc_.sh_u.as<float>(),
                                                         sc_.sh_act.as<float>(), sh_n);

    kern::launch_quantize_q8(sc_.exp_act.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), eff,
                             nb * n_used, st);
    kern::launch_matvec(moe.down_exps.type,
                        exp_mv(moe.down_exps, sc_, sc_.exp_act.as<float>(), sc_.exp_down.as<float>(), {nb, n_used, 1}),
                        st);

    kern::launch_quantize_q8(sc_.sh_act.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), sff, nb, st);
    kern::launch_matvec(moe.shexp_down.type,
                        dense_mv(moe.shexp_down, sc_, sc_.sh_act.as<float>(), sc_.sh_down.as<float>(), nb), st);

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
    kern::k_moe_combine<<<nb, 256, 0, st>>>(mc);
}

void Runner::encode_layer_sh(uint32_t l, int nb) {
    cudaStream_t st = stream_.get();
    const DevMoe& moe = w_.layers()[l].moe;
    const float* xn = sc_.xnorm.as<float>();
    const int sff = static_cast<int>(h_.shexp_ff);
    kern::launch_matvec(moe.shexp_gate.type, dense_mv(moe.shexp_gate, sc_, xn, sc_.sh_g.as<float>(), nb), st);
    kern::launch_matvec(moe.shexp_up.type, dense_mv(moe.shexp_up, sc_, xn, sc_.sh_u.as<float>(), nb), st);
    const int sh_n = nb * sff;
    kern::k_silu_mul<<<(sh_n + 255) / 256, 256, 0, st>>>(sc_.sh_g.as<float>(), sc_.sh_u.as<float>(),
                                                         sc_.sh_act.as<float>(), sh_n);
    // Dedicated sh_xq/sh_xmeta preserve sc_.xq/sc_.xmeta for routed experts launched after plan_layer.
    kern::launch_quantize_q8(sc_.sh_act.as<float>(), sc_.sh_xq.as<int8_t>(), sc_.sh_xmeta.as<kern::Q8Meta>(), sff, nb,
                             st);
    kern::MatvecArgs sda = dense_mv(moe.shexp_down, sc_, sc_.sh_act.as<float>(), sc_.sh_down.as<float>(), nb);
    sda.xq = sc_.sh_xq.as<int8_t>();
    sda.meta = sc_.sh_xmeta.as<kern::Q8Meta>();
    kern::launch_matvec(moe.shexp_down.type, sda, st);
}

void Runner::encode_moe_offload_gpu(uint32_t l, int nb, int n_gpu_work) {
    if (n_gpu_work <= 0) return;
    cudaStream_t st = stream_.get();
    const DevMoe& moe = w_.layers()[l].moe;
    const float* xn = sc_.xnorm.as<float>();
    const int eff = static_cast<int>(h_.expert_ff);

    kern::MatvecArgs ga = dense_mv(moe.gate_exps, sc_, xn, sc_.exp_g.as<float>(), nb);
    ga.exp_ids = offload_->d_gpu_slots();
    ga.work_x_idx = offload_->d_gpu_xidx();
    ga.exp_bytes = moe.gate_exps.exp_bytes;
    ga.n_work = n_gpu_work;
    kern::launch_matvec(moe.gate_exps.type, ga, st);

    kern::MatvecArgs ua = dense_mv(moe.up_exps, sc_, xn, sc_.exp_u.as<float>(), nb);
    ua.exp_ids = offload_->d_gpu_slots();
    ua.work_x_idx = offload_->d_gpu_xidx();
    ua.exp_bytes = moe.up_exps.exp_bytes;
    ua.n_work = n_gpu_work;
    kern::launch_matvec(moe.up_exps.type, ua, st);

    const int exp_n = n_gpu_work * eff;
    kern::k_silu_mul_det<<<(exp_n + 255) / 256, 256, 0, st>>>(sc_.exp_g.as<float>(), sc_.exp_u.as<float>(),
                                                              sc_.exp_act.as<float>(), exp_n);
    kern::launch_quantize_q8(sc_.exp_act.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), eff,
                             n_gpu_work, st);
    kern::MatvecArgs da = dense_mv(moe.down_exps, sc_, sc_.exp_act.as<float>(), sc_.exp_down.as<float>(), nb);
    da.exp_ids = offload_->d_gpu_slots();
    da.exp_bytes = moe.down_exps.exp_bytes;
    da.n_work = n_gpu_work;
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
    kern::k_moe_combine<<<nb, 256, 0, st>>>(mc);
}

void Runner::encode_pass_resident(int slot_idx, int nb) {
    cudaStream_t st = stream_.get();
    const int d = static_cast<int>(h_.d);
    const DevMat& emb = w_.tok_embd();
    kern::k_embed<<<dim3((d + 255) / 256, nb), 256, 0, st>>>(emb.ptr(), emb.type, emb.row_bytes, d,
                                                             sc_.step.as<kern::StepParams>(), sc_.r.as<float>());
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        encode_layer_pre(slot_idx, l, nb);
        encode_moe_resident(l, nb);
    }
    kern::k_rmsnorm<<<nb, 256, 0, st>>>(sc_.r.as<float>(), w_.output_norm().as<float>(), sc_.xnorm.as<float>(), d,
                                        h_.rms_eps);
    kern::launch_quantize_q8(sc_.xnorm.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), d, nb, st);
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
        encode_layer_sh(l, nb);
        return;
    }
    const size_t idx = static_cast<size_t>(nb - 1) * h_.n_layer + l;
    launch_or_capture(graphs_sh_[idx], stream_.get(), [&] { encode_layer_sh(l, nb); });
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
        exec_layer_pre(slot_idx, l, nb);
        offload_->copy_route_d2h(sc_.exp_ids.as<int>(), sc_.exp_w.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.raw(), nb,
                                 st);
        // Overlap shared-expert graph on GPU with host ev_route sync + LRU lookup + worklist H2D.
        exec_layer_sh(l, nb);
        offload_->plan_layer(l, nb, work_plan_, st);
        if (work_plan_.n_cpu_exps == 0 && use_graphs_) {
            exec_layer_hit(l, nb);
        } else {
            encode_moe_offload_gpu(l, nb, work_plan_.n_gpu_work);
            offload_->run_cpu_misses(l, nb, work_plan_);
            offload_->finish_layer(l, nb, work_plan_, st);
            launch_moe_combine(l, nb, work_plan_.n_cpu_exps > 0);
        }
    }
    kern::k_rmsnorm<<<nb, 256, 0, st>>>(sc_.r.as<float>(), w_.output_norm().as<float>(), sc_.xnorm.as<float>(), d,
                                        h_.rms_eps);
    kern::launch_quantize_q8(sc_.xnorm.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), d, nb, st);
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
    SeqState& s = slots_[slot_idx];
    if (s.pos + nb > max_ctx_) throw std::runtime_error("CUDA backend: context length exceeded");
    for (int i = 0; i < nb; ++i) {
        if (tokens[i] < 0 || tokens[i] >= static_cast<int32_t>(h_.vocab)) {
            throw std::runtime_error("CUDA backend: token outside vocabulary");
        }
    }
    cudaStream_t st = stream_.get();
    if (backup && nb > 1) copy_recurrent(s.live, s.backup, st);
    kern::StepParams sp{};
    for (int i = 0; i < nb; ++i) sp.tokens[i] = tokens[i];
    sp.pos = static_cast<int32_t>(s.pos);
    sp.nb = nb;
    cuda_check(cudaMemcpyAsync(sc_.step.raw(), &sp, sizeof(sp), cudaMemcpyHostToDevice, st), "upload step");
    if (w_.resident()) {
        exec_resident(slot_idx, nb);
    } else {
        run_pass_offload(slot_idx, nb);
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
