// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <stdexcept>

#include "backends/cuda/kernels/attn.h"
#include "backends/cuda/kernels/draft_ops.h"
#include "backends/cuda/kernels/mamba2.h"
#include "backends/cuda/kernels/matvec.h"
#include "backends/cuda/kernels/nh_ops.h"
#include "backends/cuda/kernels/nh_router_fused.h"
#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/models/nemotron_h/nh_runner.h"
#include "backends/cuda/offload_split.h"

namespace tona::cuda {

namespace {

kern::MatvecArgs nh_dense_mv(const DevMat& m, const NhScratch& sc, const float* xf, float* y, int nb) {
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

}  // namespace

void NhRunner::set_feature_taps(float* feat, const std::vector<int64_t>& layers) {
    feat_ = feat;
    tap_layers_ = layers;
}

void NhRunner::tap_features(uint32_t l, int nb) {
    if (!feat_) return;
    const int d = static_cast<int>(h_.d);
    for (size_t k = 0; k < tap_layers_.size(); ++k) {
        if (tap_layers_[k] != static_cast<int64_t>(l)) continue;
        kern::FeatTapArgs a{
            sc_.R.as<float>(), feat_, nb, d, static_cast<int>(k), static_cast<int>(tap_layers_.size()), 0, 0};
        kern::k_feat_tap<<<dim3((d + 255) / 256, nb), 256, 0, stream_.get()>>>(a);
    }
}

void NhRunner::encode_mamba(int slot_idx, uint32_t l, uint32_t m_idx, int nb) {
    cudaStream_t st = stream_.get();
    const NhDevMamba& sm = w_.layers()[l].ssm;
    const Mamba2Dims m = h_.mamba2();
    const int d = static_cast<int>(h_.d);
    const int inner = static_cast<int>(m.inner);
    const int conv_dim = static_cast<int>(m.conv_dim());
    const int in_dim = static_cast<int>(m.in_proj_dim());
    const int heads = static_cast<int>(m.heads);

    kern::launch_matvec(sm.in_proj.type, nh_dense_mv(sm.in_proj, sc_, sc_.xn.as<float>(), sc_.zxbcdt.as<float>(), nb),
                        st);
    if (nb > 1) {
        const int64_t sl_off = static_cast<int64_t>(slot_idx) * layout_.n_mamba + m_idx;
        float* dx = pend_xbc_.as<float>() + sl_off * backend::BMAX * conv_dim;
        float* dd = pend_dt_.as<float>() + sl_off * backend::BMAX * heads;
        const size_t spitch = static_cast<size_t>(in_dim) * sizeof(float);
        cuda_check(cudaMemcpy2DAsync(dx, static_cast<size_t>(conv_dim) * sizeof(float), sc_.zxbcdt.as<float>() + inner,
                                     spitch, static_cast<size_t>(conv_dim) * sizeof(float), static_cast<size_t>(nb),
                                     cudaMemcpyDeviceToDevice, st),
                   "nh save pend_xbc");
        cuda_check(
            cudaMemcpy2DAsync(dd, static_cast<size_t>(heads) * sizeof(float), sc_.zxbcdt.as<float>() + inner + conv_dim,
                              spitch, static_cast<size_t>(heads) * sizeof(float), static_cast<size_t>(nb),
                              cudaMemcpyDeviceToDevice, st),
            "nh save pend_dt");
    }
    kern::MambaConvArgs ca{sc_.zxbcdt.as<float>(),
                           sm.conv1d.as<float>(),
                           sm.conv1d_bias.as<float>(),
                           slots_[slot_idx].live.conv[m_idx],
                           sc_.conv_out.as<float>(),
                           inner,
                           conv_dim,
                           in_dim,
                           static_cast<int>(m.conv),
                           nb,
                           sm.in_scale};
    kern::k_mamba_conv_silu<<<(conv_dim + 255) / 256, 256, 0, st>>>(ca);

    kern::MambaScanArgs sa{sc_.conv_out.as<float>(),
                           sc_.zxbcdt.as<float>(),
                           sm.dt_bias.as<float>(),
                           sm.a.as<float>(),
                           sm.dskip.as<float>(),
                           slots_[slot_idx].live.ssm[m_idx],
                           sc_.ssm_y.as<float>(),
                           inner,
                           heads,
                           static_cast<int>(h_.ssm_head_dim()),
                           static_cast<int>(m.state),
                           static_cast<int>(m.groups),
                           conv_dim,
                           in_dim,
                           inner + conv_dim,
                           nb,
                           sm.in_scale};
    kern::launch_mamba_scan(sa, false, st);

    const bool fuse_q8 = ((inner / static_cast<int>(m.groups)) & 31) == 0;
    kern::MambaGateNormArgs ga{sc_.ssm_y.as<float>(),
                               sc_.zxbcdt.as<float>(),
                               sm.norm.as<float>(),
                               nullptr,
                               inner,
                               static_cast<int>(m.groups),
                               in_dim,
                               h_.rms_eps,
                               sm.in_scale,
                               fuse_q8 ? sc_.xq.as<int8_t>() : nullptr,
                               fuse_q8 ? sc_.xmeta.as<kern::Q8Meta>() : nullptr};
    kern::k_mamba_gate_gnorm<<<dim3(m.groups, nb), 256, 0, st>>>(ga);
    if (!fuse_q8)
        kern::launch_quantize_q8(sc_.ssm_y.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), inner, nb,
                                 st);
    kern::launch_matvec(sm.out_proj.type, nh_dense_mv(sm.out_proj, sc_, sc_.ssm_y.as<float>(), sc_.y.as<float>(), nb),
                        st);
    kern::k_add_scaled<<<(nb * d + 255) / 256, 256, 0, st>>>(sc_.R.as<float>(), sc_.y.as<float>(), sm.out_scale,
                                                             nb * d);
}

void NhRunner::encode_attn(int slot_idx, uint32_t l, uint32_t a_idx, int nb) {
    cudaStream_t st = stream_.get();
    const NhDevAttn& at = w_.layers()[l].attn;
    const int d = static_cast<int>(h_.d);
    const int nh = static_cast<int>(h_.n_head);
    const int nkv = static_cast<int>(at.n_kv);
    const int hd = static_cast<int>(h_.head_dim);
    const float* xn = sc_.xn.as<float>();

    kern::launch_matvec(at.q.type, nh_dense_mv(at.q, sc_, xn, sc_.q.as<float>(), nb), st);
    kern::launch_matvec(at.k.type, nh_dense_mv(at.k, sc_, xn, sc_.k.as<float>(), nb), st);
    kern::launch_matvec(at.v.type, nh_dense_mv(at.v, sc_, xn, sc_.v.as<float>(), nb), st);

    kern::k_kv_store_plain<<<dim3(nkv, nb), 128, 0, st>>>(
        {sc_.k.as<float>(), sc_.v.as<float>(), slots_[slot_idx].kv_k[a_idx].as<__half>(),
         slots_[slot_idx].kv_v[a_idx].as<__half>(), sc_.step.as<kern::StepParams>(), nkv, hd});

    kern::AttnDecodeArgs da{sc_.q.as<float>(),
                            slots_[slot_idx].kv_k[a_idx].as<__half>(),
                            slots_[slot_idx].kv_v[a_idx].as<__half>(),
                            sc_.step.as<kern::StepParams>(),
                            sc_.part_o.as<float>(),
                            sc_.part_ml.as<float>(),
                            sc_.attn_out.as<float>(),
                            nh,
                            nkv,
                            hd,
                            nb};
    if (hd == 128 && (nh / nkv) <= 32) {
        kern::k_gqa_split_128<16><<<dim3(da.splits, nkv, nb), (nh / nkv) * 32, 0, st>>>(da);
        kern::k_gqa_combine_128<<<dim3(nh, nb), 128, 0, st>>>(da);
    } else {
        kern::k_gqa_plain_gen<<<dim3(nh, nb), 32, 0, st>>>(da);
    }
    const int aq = nh * hd;
    kern::launch_quantize_q8(sc_.attn_out.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), aq, nb, st);
    kern::launch_matvec(at.o.type, nh_dense_mv(at.o, sc_, sc_.attn_out.as<float>(), sc_.y.as<float>(), nb), st);
    kern::k_add_scaled<<<(nb * d + 255) / 256, 256, 0, st>>>(sc_.R.as<float>(), sc_.y.as<float>(), 1.0f, nb * d);
}

// The latent-down matvec (unless the fused kernel ran it) and the quantization of its output
void NhRunner::encode_moe_latent(uint32_t l, int nb, cudaStream_t st, bool matvec_done) {
    const NhDevMoe& dm = w_.layers()[l].moe;
    const int d = static_cast<int>(h_.d);
    const int lat = static_cast<int>(h_.latent ? h_.latent : h_.d);
    if (matvec_done) {
        // the fused router kernel wrote sc_.xl
    } else if (dm.latent_down.ptr()) {
        kern::launch_matvec(dm.latent_down.type,
                            nh_dense_mv(dm.latent_down, sc_, sc_.xn.as<float>(), sc_.xl.as<float>(), nb), st);
    } else {
        cuda_check(cudaMemcpyAsync(sc_.xl.raw(), sc_.xn.raw(), static_cast<size_t>(nb) * d * sizeof(float),
                                   cudaMemcpyDeviceToDevice, st),
                   "nh copy xl");
    }
    kern::launch_quantize_q8(sc_.xl.as<float>(), sc_.xl_xq.as<int8_t>(), sc_.xl_xmeta.as<kern::Q8Meta>(), lat, nb, st);
}

NhRunner::PrePlan NhRunner::plan_moe_pre(const NhDevMoe& dm, const kern::MatvecArgs& rmv, const kern::MatvecArgs& lmv,
                                         bool resident) const {
    PrePlan p;
    p.fused = router_fused_ > 0 && dm.router.type == 0 && kern::router_fused_usable(rmv);
    p.lat_in_kernel = p.fused && router_fused_ > 1 && latent_fusable(dm, lmv);
    p.fork_latent = resident && lat_fork_ && !p.lat_in_kernel;
    p.sh_now = resident && sh_fork_ && (p.fused || !sh_late_);
    return p;
}

bool NhRunner::latent_fusable(const NhDevMoe& dm, const kern::MatvecArgs& lmv) const {
    return dm.latent_down.ptr() && kern::latent_fused_usable(lmv, dm.latent_down.type);
}

void NhRunner::fork_moe_latent(uint32_t l, int nb) {
    cuda_check(cudaEventRecord(ev_lat_fork_.get(), stream_.get()), "nh rec lat fork");
    cuda_check(cudaStreamWaitEvent(lat_stream_.get(), ev_lat_fork_.get(), 0), "nh wait lat fork");
    encode_moe_latent(l, nb, lat_stream_.get(), false);
    cuda_check(cudaEventRecord(ev_lat_done_.get(), lat_stream_.get()), "nh rec lat done");
}

// resident: the latent projection runs on lat_stream_ beside the router and top-k and the shared expert on
// side_stream_ (encode_moe_resident joins both). The shared expert starts after the router matvec: router, shared up
// and latent projection together saturate DRAM, while the top-k phase leaves it at 40 % (nsys GPU metrics, width 8)
void NhRunner::encode_moe_pre(uint32_t l, int nb, bool resident) {
    cudaStream_t st = stream_.get();
    const NhDevMoe& dm = w_.layers()[l].moe;
    const kern::MatvecArgs rmv = nh_dense_mv(dm.router, sc_, sc_.xn.as<float>(), sc_.router.as<float>(), nb);
    kern::SigmoidRouterArgs ra{
        sc_.router.as<float>(), dm.router_bias.as<float>(),    sc_.exp_ids.as<int>(),       sc_.exp_w.as<float>(),
        sc_.nan_rows.as<int>(), static_cast<int>(dm.n_expert), static_cast<int>(dm.n_used), h_.expert_scale};
    kern::MatvecArgs lmv = nh_dense_mv(dm.latent_down, sc_, sc_.xn.as<float>(), sc_.xl.as<float>(), nb);
    const PrePlan pp = plan_moe_pre(dm, rmv, lmv, resident);
    const bool fused = pp.fused, lat_in_kernel = pp.lat_in_kernel;
    lat_forked_ = pp.fork_latent;
    const bool sh_now = pp.sh_now;
    if (sh_now) fork_moe_sh(l, nb);
    if (lat_forked_) fork_moe_latent(l, nb);
    if (fused) {
        kern::launch_router_fused(rmv, ra, lat_in_kernel ? &lmv : nullptr, barrier_.as<unsigned>() + l, st);
    } else {
        kern::launch_matvec(dm.router.type, rmv, st);
        if (resident && sh_fork_ && sh_late_) fork_moe_sh(l, nb);  // streams while the top-k runs
        kern::k_router_sigmoid_topk<<<nb, 256, 0, st>>>(ra);
    }
    if (!lat_forked_) encode_moe_latent(l, nb, st, lat_in_kernel);
}

// The router of the next MoE block on the input of this one: its top Lookahead::kK experts per token. The logits go
// into sc_.router, which the top-k above has consumed. It stays in the stream of the layer on Bolt: the layers are
// short (0.2 ms), a stream of its own cost 2.4 to 4.7 % of the decode there against 1.3 % gain on the Coder
// (research/measurements/2026-11-30-cuda-lookahead-stream-4090.md).
void NhRunner::encode_lookahead(int moe_idx, int nb) {
    cudaStream_t st = stream_.get();
    const NhDevMoe& next = w_.layers()[w_.moe_blocks()[moe_idx + 1]].moe;
    kern::launch_matvec(next.router.type, nh_dense_mv(next.router, sc_, sc_.xn.as<float>(), sc_.router.as<float>(), nb),
                        st);
    kern::SigmoidRouterArgs la{sc_.router.as<float>(),
                               next.router_bias.as<float>(),
                               offload_->lookahead().d_ids(),
                               offload_->lookahead().d_w(),
                               nullptr,
                               static_cast<int>(next.n_expert),
                               Lookahead::kK,
                               h_.expert_scale};
    kern::k_router_sigmoid_topk<<<nb, 256, 0, st>>>(la);
}

// after_up: recorded behind the up projection, the point from which sc_.xq may be overwritten
void NhRunner::encode_moe_sh(uint32_t l, int nb, cudaStream_t st, cudaEvent_t after_up) {
    const NhDevMoe& dm = w_.layers()[l].moe;
    const int sff = static_cast<int>(h_.shexp_ff);
    kern::launch_matvec(dm.shexp_up.type, nh_dense_mv(dm.shexp_up, sc_, sc_.xn.as<float>(), sc_.sh_u.as<float>(), nb),
                        st);
    if (after_up) cuda_check(cudaEventRecord(after_up, st), "nh rec sh_in");
    if ((sff & 31) == 0) {
        const int subs = sff >> 5;
        kern::k_relu_sq_q8<<<dim3((subs + 3) / 4, nb), 128, 0, st>>>(sc_.sh_u.as<float>(), sc_.sh_act.as<float>(),
                                                                     sc_.sh_xq.as<int8_t>(),
                                                                     sc_.sh_xmeta.as<kern::Q8Meta>(), sff, nb);
    } else {
        kern::k_relu_sq<<<(nb * sff + 255) / 256, 256, 0, st>>>(sc_.sh_u.as<float>(), sc_.sh_act.as<float>(), nb * sff);
        kern::launch_quantize_q8(sc_.sh_act.as<float>(), sc_.sh_xq.as<int8_t>(), sc_.sh_xmeta.as<kern::Q8Meta>(), sff,
                                 nb, st);
    }
    kern::MatvecArgs sda = nh_dense_mv(dm.shexp_down, sc_, sc_.sh_act.as<float>(), sc_.sh_down.as<float>(), nb);
    sda.xq = sc_.sh_xq.as<int8_t>();
    sda.meta = sc_.sh_xmeta.as<kern::Q8Meta>();
    kern::launch_matvec(dm.shexp_down.type, sda, st);
}

void NhRunner::fork_moe_sh(uint32_t l, int nb) {
    cudaStream_t st = stream_.get(), side = side_stream_.get();
    cuda_check(cudaEventRecord(ev_fork_.get(), st), "nh rec fork");
    cuda_check(cudaStreamWaitEvent(side, ev_fork_.get(), 0), "nh wait fork");
    encode_moe_sh(l, nb, side, ev_sh_in_.get());
    cuda_check(cudaEventRecord(ev_sh_done_.get(), side), "nh rec sh_done");
}

void NhRunner::encode_moe_resident(uint32_t l, int nb) {
    cudaStream_t st = stream_.get();
    if (!sh_fork_) encode_moe_sh(l, nb, st);
    if (lat_forked_) cuda_check(cudaStreamWaitEvent(st, ev_lat_done_.get(), 0), "nh wait lat done");
    const NhDevMoe& dm = w_.layers()[l].moe;
    const int n_used = static_cast<int>(dm.n_used);
    const int eff = static_cast<int>(dm.expert_ff);
    kern::MatvecArgs ua = nh_dense_mv(dm.up_exps, sc_, sc_.xl.as<float>(), sc_.exp_u.as<float>(), nb);
    ua.xq = sc_.xl_xq.as<int8_t>();
    ua.meta = sc_.xl_xmeta.as<kern::Q8Meta>();
    ua.exp_ids = sc_.exp_ids.as<int>();
    ua.exp_bytes = dm.up_exps.exp_bytes;
    ua.n_used = n_used;
    ua.x_div = n_used;
    kern::launch_matvec(dm.up_exps.type, ua, st);
    if (sh_fork_) cuda_check(cudaStreamWaitEvent(st, ev_sh_in_.get(), 0), "nh wait sh_in");
    if ((eff & 31) == 0) {
        const int subs = eff >> 5;
        kern::k_relu_sq_q8<<<dim3((subs + 3) / 4, nb * n_used), 128, 0, st>>>(
            sc_.exp_u.as<float>(), sc_.exp_act.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), eff,
            nb * n_used);
    } else {
        kern::k_relu_sq<<<(nb * n_used * eff + 255) / 256, 256, 0, st>>>(sc_.exp_u.as<float>(), sc_.exp_act.as<float>(),
                                                                         nb * n_used * eff);
        kern::launch_quantize_q8(sc_.exp_act.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), eff,
                                 nb * n_used, st);
    }
    kern::MatvecArgs da = nh_dense_mv(dm.down_exps, sc_, sc_.exp_act.as<float>(), sc_.exp_down.as<float>(), nb);
    da.exp_ids = sc_.exp_ids.as<int>();
    da.exp_bytes = dm.down_exps.exp_bytes;
    da.n_used = n_used;
    da.x_div = 1;
    kern::launch_matvec(dm.down_exps.type, da, st);
    if (sh_fork_) cuda_check(cudaStreamWaitEvent(st, ev_sh_done_.get(), 0), "nh wait sh_done");
    launch_moe_finish(l, nb, false, false);
}

// Work items [first, first + count) of the layer's list (every kernel works per item, so two ranges give the same bits
// as one launch): the up kernels read xl_xq, the squared activations are quantized into xq at the item offset.
void NhRunner::encode_moe_offload_gpu(uint32_t l, int nb, int count, int first) {
    if (count <= 0) return;
    cudaStream_t st = stream_.get();
    const NhDevMoe& dm = w_.layers()[l].moe;
    const int eff = static_cast<int>(dm.expert_ff);
    const int64_t fe = static_cast<int64_t>(first) * eff;
    kern::MatvecArgs ua = nh_dense_mv(dm.up_exps, sc_, sc_.xl.as<float>(), sc_.exp_u.as<float>() + fe, nb);
    ua.xq = sc_.xl_xq.as<int8_t>();
    ua.meta = sc_.xl_xmeta.as<kern::Q8Meta>();
    ua.exp_ids = offload_->d_gpu_slots() + first;
    ua.work_x_idx = offload_->d_gpu_xidx() + first;
    ua.exp_bytes = dm.up_exps.exp_bytes;
    ua.n_work = count;
    kern::launch_matvec(dm.up_exps.type, ua, st);
    int8_t* xq = sc_.xq.as<int8_t>() + fe;
    kern::Q8Meta* xm = sc_.xmeta.as<kern::Q8Meta>() + fe / 32;
    if ((eff & 31) == 0) {
        const int subs = eff >> 5;
        kern::k_relu_sq_q8<<<dim3((subs + 3) / 4, count), 128, 0, st>>>(
            sc_.exp_u.as<float>() + fe, sc_.exp_act.as<float>() + fe, xq, xm, eff, count);
    } else {
        kern::k_relu_sq<<<(count * eff + 255) / 256, 256, 0, st>>>(sc_.exp_u.as<float>() + fe,
                                                                   sc_.exp_act.as<float>() + fe, count * eff);
        kern::launch_quantize_q8(sc_.exp_act.as<float>() + fe, xq, xm, eff, count, st);
    }
    kern::MatvecArgs da =
        nh_dense_mv(dm.down_exps, sc_, sc_.exp_act.as<float>() + fe,
                    sc_.exp_down.as<float>() + static_cast<int64_t>(first) * dm.down_exps.out_rows, nb);
    da.xq = xq;
    da.meta = xm;
    da.exp_ids = offload_->d_gpu_slots() + first;
    da.exp_bytes = dm.down_exps.exp_bytes;
    da.n_work = count;
    da.x_div = 1;
    kern::launch_matvec(dm.down_exps.type, da, st);
}

void NhRunner::launch_moe_finish(uint32_t l, int nb, bool offloaded, bool has_cpu) {
    cudaStream_t st = stream_.get();
    const NhDevMoe& dm = w_.layers()[l].moe;
    const int d = static_cast<int>(h_.d);
    const int lat = static_cast<int>(h_.latent ? h_.latent : h_.d);
    kern::LatentCombineArgs lc{sc_.y_lat.as<float>(),
                               sc_.exp_down.as<float>(),
                               sc_.exp_w.as<float>(),
                               offloaded ? offload_->d_tok_map() : nullptr,
                               has_cpu ? offload_->d_cpu_fix() : nullptr,
                               lat,
                               static_cast<int>(dm.n_used)};
    kern::k_latent_moe_combine<<<dim3(nb, (lat + 255) / 256), 256, 0, st>>>(lc);
    if (dm.latent_up.ptr()) {
        kern::launch_quantize_q8(sc_.y_lat.as<float>(), sc_.y_lat_xq.as<int8_t>(), sc_.y_lat_xmeta.as<kern::Q8Meta>(),
                                 lat, nb, st);
        kern::MatvecArgs lua = nh_dense_mv(dm.latent_up, sc_, sc_.y_lat.as<float>(), sc_.y_up.as<float>(), nb);
        lua.xq = sc_.y_lat_xq.as<int8_t>();
        lua.meta = sc_.y_lat_xmeta.as<kern::Q8Meta>();
        kern::launch_matvec(dm.latent_up.type, lua, st);
        kern::k_add2_residual<<<(nb * d + 255) / 256, 256, 0, st>>>(sc_.R.as<float>(), sc_.y_up.as<float>(),
                                                                    sc_.sh_down.as<float>(), nb * d);
    } else {
        kern::k_add2_residual<<<(nb * d + 255) / 256, 256, 0, st>>>(sc_.R.as<float>(), sc_.y_lat.as<float>(),
                                                                    sc_.sh_down.as<float>(), nb * d);
    }
}

void NhRunner::encode_pass_resident(int slot_idx, int nb, uint32_t l0, uint32_t l1) {
    cudaStream_t st = stream_.get();
    const int d = static_cast<int>(h_.d);
    if (l0 == 0) {
        const DevMat& emb = w_.tok_embd();
        kern::k_embed<<<dim3((d + 255) / 256, nb), 256, 0, st>>>(emb.ptr(), emb.type, emb.row_bytes, d,
                                                                 sc_.step.as<kern::StepParams>(), sc_.R.as<float>());
    }
    for (uint32_t l = l0; l < l1; ++l) {
        const NhDevLayer& dl = w_.layers()[l];
        tap_features(l, nb);
        kern::launch_rmsnorm_q8({sc_.R.as<float>(), dl.attn_norm.as<float>(), sc_.xn.as<float>(), sc_.xq.as<int8_t>(),
                                 sc_.xmeta.as<kern::Q8Meta>(), d, h_.rms_eps},
                                nb, st);
        if (dl.kind == BoltBlockKind::Mamba2) {
            encode_mamba(slot_idx, l, mamba_idx_map_[l], nb);
        } else if (dl.kind == BoltBlockKind::Attention) {
            encode_attn(slot_idx, l, attn_idx_map_[l], nb);
        } else {
            encode_moe_pre(l, nb, true);
            encode_moe_resident(l, nb);
        }
    }
    if (l1 < h_.n_layer) return;
    kern::launch_rmsnorm_q8({sc_.R.as<float>(), w_.output_norm().as<float>(), sc_.xn.as<float>(), sc_.xq.as<int8_t>(),
                             sc_.xmeta.as<kern::Q8Meta>(), d, h_.rms_eps},
                            nb, st);
    kern::launch_matvec(w_.output().type, nh_dense_mv(w_.output(), sc_, sc_.xn.as<float>(), sc_.logits.as<float>(), nb),
                        st);
}

void NhRunner::run_pass_offload(int slot_idx, int nb) {
    cudaStream_t st = stream_.get();
    const int d = static_cast<int>(h_.d);
    const DevMat& emb = w_.tok_embd();
    kern::k_embed<<<dim3((d + 255) / 256, nb), 256, 0, st>>>(emb.ptr(), emb.type, emb.row_bytes, d,
                                                             sc_.step.as<kern::StepParams>(), sc_.R.as<float>());
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        tap_features(l, nb);
        exec_block_pre(slot_idx, l, nb);
        const NhDevLayer& dl = w_.layers()[l];
        if (dl.kind != BoltBlockKind::Moe) continue;
        const int mi = dl.moe_idx;
        const bool want_la = mi + 1 < static_cast<int>(w_.moe_blocks().size()) && lookahead_on(nb) &&
                             w_.layers()[w_.moe_blocks()[mi + 1]].moe.n_expert > 0;
        if (want_la) encode_lookahead(mi, nb);
        offload_->copy_route_d2h(
            mi, {sc_.exp_ids.as<int>(), sc_.exp_w.as<float>(), sc_.xl_xq.as<int8_t>(), sc_.xl_xmeta.raw()}, nb, st,
            want_la);
        exec_moe_sh(mi, l, nb);
        offload_->plan_layer(mi, nb, work_plan_, st);
        // hits first: they run while the promoted experts are copied (TONA_CUDA_SPLIT_HITS=0: the old order)
        const bool done = run_gpu_experts(
            work_plan_, split_hits_, use_graphs_,
            [&](int count, int first) { encode_moe_offload_gpu(l, nb, count, first); },
            [&] { offload_->wait_promoted(mi, st); }, [&] { exec_moe_hit(mi, l, nb); });
        if (!done) {
            offload_->run_cpu_misses(mi, nb, work_plan_);
            offload_->finish_layer(mi, nb, work_plan_, st);
            launch_moe_finish(l, nb, true, work_plan_.n_cpu_exps > 0);
        }
    }
    kern::launch_rmsnorm_q8({sc_.R.as<float>(), w_.output_norm().as<float>(), sc_.xn.as<float>(), sc_.xq.as<int8_t>(),
                             sc_.xmeta.as<kern::Q8Meta>(), d, h_.rms_eps},
                            nb, st);
    kern::launch_matvec(w_.output().type, nh_dense_mv(w_.output(), sc_, sc_.xn.as<float>(), sc_.logits.as<float>(), nb),
                        st);
}

}  // namespace tona::cuda
