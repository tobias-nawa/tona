#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "backend/cuda/kernels/attn.h"
#include "backend/cuda/kernels/deltanet.h"
#include "backend/cuda/kernels/matvec.h"
#include "backend/cuda/kernels/moe_ops.h"
#include "backend/cuda/kernels/ops.h"
#include "backend/cuda/kernels/q4_ops.h"
#include "backend/cuda/q4_runner.h"
#include "backend/stall.h"

namespace tona::cuda {

namespace {

bool q4_is_float_mat(uint32_t t) { return t == 0 || t == 1 || t == 30; }

kern::MatvecArgs q4_dense_mv(const DevMat& m, const Q4Scratch& sc, const float* xf, float* y, int nb) {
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

void Q4Runner::ensure_quant_tables() { kern::upload_quant_tables(); }

void Q4Runner::encode_gr(const DevGR& gr, float* inj_out, int nb) {
    cudaStream_t st = stream_.get();
    const int d = static_cast<int>(h_.d);
    const int hc = static_cast<int>(h_.n_hc);
    const int hcd = hc * d;
    const int rank = static_cast<int>(h_.hc_rank);
    kern::k_hc_norm<<<dim3(hc, nb), 256, 0, st>>>(sc_.R.as<float>(), gr.norm.as<float>(), sc_.xn.as<float>(), nullptr,
                                                  d, h_.rms_eps);
    if (!q4_is_float_mat(gr.down.type) || (inj_out && gr.inject.ptr() && !q4_is_float_mat(gr.inject.type))) {
        kern::launch_quantize_q8(sc_.xn.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), hcd, nb, st);
    }
    kern::launch_matvec(gr.down.type, q4_dense_mv(gr.down, sc_, sc_.xn.as<float>(), sc_.hc_lo.as<float>(), nb), st);
    if (inj_out && gr.inject.ptr()) {
        kern::launch_matvec(gr.inject.type, q4_dense_mv(gr.inject, sc_, sc_.xn.as<float>(), inj_out, nb), st);
    }
    kern::k_hc_silu_div<<<(nb * rank + 255) / 256, 256, 0, st>>>(sc_.hc_lo.as<float>(), nullptr, nb * rank,
                                                                 1.0f / static_cast<float>(hc));
    if (!q4_is_float_mat(gr.up.type)) {
        kern::launch_quantize_q8(sc_.hc_lo.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), rank, nb,
                                 st);
    }
    kern::launch_matvec(gr.up.type, q4_dense_mv(gr.up, sc_, sc_.hc_lo.as<float>(), sc_.hc_gate.as<float>(), nb), st);
    kern::k_hc_mix_gate<<<dim3((d + 255) / 256, nb), 256, 0, st>>>(sc_.xn.as<float>(), sc_.hc_gate.as<float>(),
                                                                   sc_.mixed.as<float>(), nullptr, d, hc);
}

void Q4Runner::encode_ple(int slot_idx, int nb) {
    cudaStream_t st = stream_.get();
    const int d = static_cast<int>(h_.d);
    const int hc = static_cast<int>(h_.n_hc);
    const int hcd = hc * d;
    const DevPle& pl = w_.ple();
    if (!q4_is_float_mat(pl.key.type) || !q4_is_float_mat(pl.value.type)) {
        kern::launch_quantize_q8(sc_.ple_emb.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), d, nb, st);
    }
    kern::launch_matvec(pl.key.type, q4_dense_mv(pl.key, sc_, sc_.ple_emb.as<float>(), sc_.ple_key.as<float>(), nb),
                        st);
    kern::launch_matvec(pl.value.type, q4_dense_mv(pl.value, sc_, sc_.ple_emb.as<float>(), sc_.ple_val.as<float>(), nb),
                        st);
    kern::PleGateArgs ga{sc_.R.as<float>(),
                         sc_.ple_key.as<float>(),
                         sc_.ple_val.as<float>(),
                         pl.norm_key.as<float>(),
                         pl.norm_query.as<float>(),
                         pl.norm_conv.as<float>(),
                         sc_.ple_gated.as<float>(),
                         sc_.ple_normed.as<float>(),
                         d,
                         hc,
                         h_.rms_eps};
    kern::k_ple_gate_norm<<<dim3(hc, nb), 256, 0, st>>>(ga);
    if (nb > 1) {
        float* dst = pend_ple_.as<float>() + static_cast<int64_t>(slot_idx) * backend::BMAX * hcd;
        cuda_check(cudaMemcpyAsync(dst, sc_.ple_normed.raw(), static_cast<size_t>(nb) * hcd * sizeof(float),
                                   cudaMemcpyDeviceToDevice, st),
                   "q4 save pend_ple");
    }
    kern::PleConvArgs ca{sc_.R.as<float>(),
                         sc_.ple_gated.as<float>(),
                         sc_.ple_normed.as<float>(),
                         pl.conv1d.as<float>(),
                         slots_[slot_idx].live.ple_hist,
                         hcd,
                         static_cast<int>(h_.ple_conv),
                         static_cast<int>(h_.ple_ngram),
                         nb};
    kern::k_ple_conv_silu<<<(hcd + 255) / 256, 256, 0, st>>>(ca);
}

void Q4Runner::encode_deltanet(int slot_idx, uint32_t l, uint32_t dn_idx, int nb) {
    cudaStream_t st = stream_.get();
    const DevDeltaNet& dn = w_.layers()[l].dn;
    const float* mx = sc_.mixed.as<float>();
    kern::launch_matvec(dn.qkv.type, q4_dense_mv(dn.qkv, sc_, mx, sc_.qkv.as<float>(), nb), st);
    kern::launch_matvec(dn.gate.type, q4_dense_mv(dn.gate, sc_, mx, sc_.dn_z.as<float>(), nb), st);
    kern::launch_matvec(dn.beta.type, q4_dense_mv(dn.beta, sc_, mx, sc_.dn_beta.as<float>(), nb), st);
    kern::launch_matvec(dn.alpha.type, q4_dense_mv(dn.alpha, sc_, mx, sc_.dn_alpha.as<float>(), nb), st);

    const int kd = static_cast<int>(h_.dn_k_dim());
    const int vd = static_cast<int>(h_.dn_v_dim());
    const int ch = 2 * kd + vd;
    if (nb > 1) {
        const int vh = static_cast<int>(h_.dn_v_heads);
        const int64_t sl_off = static_cast<int64_t>(slot_idx) * layout_.n_dn + dn_idx;
        float* dq = pend_dn_qkv_.as<float>() + sl_off * backend::BMAX * ch;
        float* db = pend_dn_ba_.as<float>() + sl_off * 2 * backend::BMAX * vh;
        cuda_check(cudaMemcpyAsync(dq, sc_.qkv.raw(), static_cast<size_t>(nb) * ch * sizeof(float),
                                   cudaMemcpyDeviceToDevice, st),
                   "q4 save pend_qkv");
        cuda_check(cudaMemcpyAsync(db, sc_.dn_beta.raw(), static_cast<size_t>(nb) * vh * sizeof(float),
                                   cudaMemcpyDeviceToDevice, st),
                   "q4 save pend_beta");
        cuda_check(cudaMemcpyAsync(db + static_cast<int64_t>(backend::BMAX) * vh, sc_.dn_alpha.raw(),
                                   static_cast<size_t>(nb) * vh * sizeof(float), cudaMemcpyDeviceToDevice, st),
                   "q4 save pend_alpha");
    }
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
    const int split_blks = 2 * static_cast<int>(h_.dn_k_heads) + (vd + 127) / 128;
    kern::k_dn_split_l2norm<<<dim3(split_blks, nb), 128, 0, st>>>(la);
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
                          h_.rms_eps,
                          true};
    kern::launch_deltanet(da, st);
    kern::launch_quantize_q8(sc_.dn_out.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), vd, nb, st);
    kern::launch_matvec(dn.ssm_out.type, q4_dense_mv(dn.ssm_out, sc_, sc_.dn_out.as<float>(), sc_.y.as<float>(), nb),
                        st);
}

void Q4Runner::encode_qsa_proj(int slot_idx, uint32_t l, uint32_t qsa_idx, int nb) {
    cudaStream_t st = stream_.get();
    const DevQsa& qsa = w_.layers()[l].qsa;
    const int nh = static_cast<int>(h_.n_head);
    const int nkv = static_cast<int>(h_.n_head_kv);
    const int hd = static_cast<int>(h_.head_dim);
    const float* mx = sc_.mixed.as<float>();
    kern::launch_matvec(qsa.idx_k.type, q4_dense_mv(qsa.idx_k, sc_, mx, sc_.idx_k_raw.as<float>(), nb), st);
    kern::launch_matvec(qsa.q.type, q4_dense_mv(qsa.q, sc_, mx, sc_.qfull.as<float>(), nb), st);
    kern::launch_matvec(qsa.k.type, q4_dense_mv(qsa.k, sc_, mx, sc_.k.as<float>(), nb), st);
    kern::launch_matvec(qsa.v.type, q4_dense_mv(qsa.v, sc_, mx, sc_.v.as<float>(), nb), st);
    kern::launch_matvec(qsa.idx_q.type, q4_dense_mv(qsa.idx_q, sc_, mx, sc_.idx_q.as<float>(), nb), st);
    if (nb > 1) {
        const int64_t sl_off = static_cast<int64_t>(slot_idx) * layout_.n_qsa + qsa_idx;
        float* di = pend_idx_k_.as<float>() + sl_off * backend::BMAX * h_.idx_dim;
        cuda_check(cudaMemcpyAsync(di, sc_.idx_k_raw.raw(), static_cast<size_t>(nb) * h_.idx_dim * sizeof(float),
                                   cudaMemcpyDeviceToDevice, st),
                   "q4 save pend_idx");
    }

    kern::QsaIdxUpdateArgs ua{sc_.idx_k_raw.as<float>(),
                              qsa.idx_k_norm.as<float>(),
                              w_.rope_inv_freq(),
                              sc_.step.as<kern::StepParams>(),
                              slots_[slot_idx].live.idx_raw[qsa_idx],
                              slots_[slot_idx].idx_pool[qsa_idx].as<float>(),
                              static_cast<int>(h_.idx_dim),
                              static_cast<int>(h_.idx_block),
                              static_cast<int>(h_.rope_dims),
                              w_.rope_mscale(),
                              h_.rms_eps};
    kern::k_qsa_idx_update<<<1, std::max<int>(128, static_cast<int>(h_.idx_dim)), 0, st>>>(ua);

    kern::AttnPrepArgs pa{sc_.qfull.as<float>(),
                          sc_.k.as<float>(),
                          sc_.v.as<float>(),
                          qsa.q_norm.as<float>(),
                          qsa.k_norm.as<float>(),
                          w_.rope_inv_freq(),
                          sc_.step.as<kern::StepParams>(),
                          sc_.q.as<float>(),
                          sc_.gate.as<float>(),
                          slots_[slot_idx].kv_k[qsa_idx].as<__half>(),
                          slots_[slot_idx].kv_v[qsa_idx].as<__half>(),
                          nh,
                          nkv,
                          hd,
                          static_cast<int>(h_.rope_dims),
                          w_.rope_mscale(),
                          h_.rms_eps};
    kern::k_attn_prep_q<<<dim3(nh, nb), 256, 0, st>>>(pa);
    kern::k_attn_prep_kv<<<dim3(nkv, nb), 256, 0, st>>>(pa);
}

void Q4Runner::encode_qsa(int slot_idx, uint32_t l, uint32_t qsa_idx, int nb) {
    cudaStream_t st = stream_.get();
    const DevQsa& qsa = w_.layers()[l].qsa;
    const int nh = static_cast<int>(h_.n_head);
    const int nkv = static_cast<int>(h_.n_head_kv);
    const int hd = static_cast<int>(h_.head_dim);
    encode_qsa_proj(slot_idx, l, qsa_idx, nb);

    kern::QsaIdxQArgs iqa{sc_.idx_q.as<float>(),
                          qsa.idx_q_norm.as<float>(),
                          w_.rope_inv_freq(),
                          sc_.step.as<kern::StepParams>(),
                          static_cast<int>(h_.idx_heads),
                          static_cast<int>(h_.idx_dim),
                          static_cast<int>(h_.rope_dims),
                          w_.rope_mscale(),
                          h_.rms_eps};
    kern::k_qsa_idx_q_prep<<<dim3(h_.idx_heads, nb), std::max<int>(128, static_cast<int>(h_.idx_dim)), 0, st>>>(iqa);

    kern::QsaScoreArgs sa{sc_.idx_q.as<float>(),
                          slots_[slot_idx].idx_pool[qsa_idx].as<float>(),
                          sc_.step.as<kern::StepParams>(),
                          sc_.idx_scores.as<float>(),
                          sc_.idx_cells.as<int32_t>(),
                          sc_.idx_ncells.as<int32_t>(),
                          static_cast<int>(h_.idx_heads),
                          static_cast<int>(h_.idx_dim),
                          static_cast<int>(h_.idx_block),
                          static_cast<int>(h_.idx_top_k),
                          sc_.score_stride,
                          sc_.max_cells};
    kern::k_qsa_score_blocks<<<dim3((sc_.score_stride + 255) / 256, nb), 256, 0, st>>>(sa);
    kern::k_qsa_topk_blocks<<<nb, 256, 0, st>>>(sa);

    kern::QsaSparseAttnArgs da{sc_.q.as<float>(),
                               slots_[slot_idx].kv_k[qsa_idx].as<__half>(),
                               slots_[slot_idx].kv_v[qsa_idx].as<__half>(),
                               sc_.idx_cells.as<int32_t>(),
                               sc_.idx_ncells.as<int32_t>(),
                               sc_.step.as<kern::StepParams>(),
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
        kern::k_qsa_sparse_split_256<256, 16><<<dim3(kern::kAttnSplits, nkv, nb), (nh / nkv) * 32, 0, st>>>(da);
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
                                nb};
        kern::k_gqa_combine_256<<<dim3(nh, nb), 256, 0, st>>>(ca);
    } else {
        kern::k_qsa_sparse_gen<<<dim3(nh, nb), 32, 0, st>>>(da);
    }
    const int aq = nh * hd;
    kern::k_attn_gate<<<(nb * aq + 255) / 256, 256, 0, st>>>(sc_.attn_out.as<float>(), sc_.gate.as<float>(), nb * aq);
    kern::launch_quantize_q8(sc_.attn_out.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), aq, nb, st);
    kern::launch_matvec(qsa.o.type, q4_dense_mv(qsa.o, sc_, sc_.attn_out.as<float>(), sc_.y.as<float>(), nb), st);
}

void Q4Runner::encode_layer_pre(int slot_idx, uint32_t l, int nb) {
    cudaStream_t st = stream_.get();
    const int d = static_cast<int>(h_.d);
    const int hc = static_cast<int>(h_.n_hc);
    const Q4DevLayer& dl = w_.layers()[l];
    if (l == h_.ple_layer) encode_ple(slot_idx, nb);
    encode_gr(dl.gr_attn, sc_.inject.as<float>(), nb);
    kern::launch_quantize_q8(sc_.mixed.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), d, nb, st);
    if (dl.is_qsa) {
        encode_qsa(slot_idx, l, qsa_idx_map_[l], nb);
    } else {
        encode_deltanet(slot_idx, l, dn_idx_map_[l], nb);
    }
    kern::k_hc_combine<<<dim3((d + 255) / 256, nb), 256, 0, st>>>(sc_.R.as<float>(), sc_.y.as<float>(),
                                                                  sc_.inject.as<float>(), d, hc, nb);
    encode_gr(dl.gr_ffn, sc_.inject.as<float>(), nb);
    kern::launch_quantize_q8(sc_.mixed.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), d, nb, st);
    kern::launch_matvec(dl.moe.router.type,
                        q4_dense_mv(dl.moe.router, sc_, sc_.mixed.as<float>(), sc_.router.as<float>(), nb), st);
    kern::RouterArgs ra{sc_.router.as<float>(), sc_.exp_ids.as<int>(),         sc_.exp_w.as<float>(),
                        sc_.nan_rows.as<int>(), static_cast<int>(h_.n_expert), static_cast<int>(h_.n_expert_used)};
    kern::k_router_topk<<<nb, 32, 0, st>>>(ra);
}

void Q4Runner::encode_moe_resident(uint32_t l, int nb) {
    cudaStream_t st = stream_.get();
    const DevMoe& moe = w_.layers()[l].moe;
    const float* mx = sc_.mixed.as<float>();
    const int d = static_cast<int>(h_.d);
    const int n_used = static_cast<int>(h_.n_expert_used);
    const int eff = static_cast<int>(h_.expert_ff);
    const int sff = static_cast<int>(h_.shexp_ff);
    auto mk = [&](const DevMat& m, const float* xf, float* y, int xdiv) {
        kern::MatvecArgs a = q4_dense_mv(m, sc_, xf, y, nb);
        a.exp_ids = sc_.exp_ids.as<int>();
        a.exp_bytes = m.exp_bytes;
        a.n_used = n_used;
        a.x_div = xdiv;
        return a;
    };
    kern::launch_matvec(moe.gate_exps.type, mk(moe.gate_exps, mx, sc_.exp_g.as<float>(), n_used), st);
    kern::launch_matvec(moe.up_exps.type, mk(moe.up_exps, mx, sc_.exp_u.as<float>(), n_used), st);
    kern::k_silu_mul_det<<<(nb * n_used * eff + 255) / 256, 256, 0, st>>>(sc_.exp_g.as<float>(), sc_.exp_u.as<float>(),
                                                                          sc_.exp_act.as<float>(), nb * n_used * eff);
    kern::launch_matvec(moe.shexp_gate.type, q4_dense_mv(moe.shexp_gate, sc_, mx, sc_.sh_g.as<float>(), nb), st);
    kern::launch_matvec(moe.shexp_up.type, q4_dense_mv(moe.shexp_up, sc_, mx, sc_.sh_u.as<float>(), nb), st);
    kern::k_silu_mul<<<(nb * sff + 255) / 256, 256, 0, st>>>(sc_.sh_g.as<float>(), sc_.sh_u.as<float>(),
                                                             sc_.sh_act.as<float>(), nb * sff);
    kern::launch_quantize_q8(sc_.exp_act.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), eff,
                             nb * n_used, st);
    kern::launch_matvec(moe.down_exps.type, mk(moe.down_exps, sc_.exp_act.as<float>(), sc_.exp_down.as<float>(), 1),
                        st);
    kern::launch_quantize_q8(sc_.sh_act.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), sff, nb, st);
    kern::launch_matvec(moe.shexp_down.type,
                        q4_dense_mv(moe.shexp_down, sc_, sc_.sh_act.as<float>(), sc_.sh_down.as<float>(), nb), st);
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
    kern::k_moe_combine<<<dim3(nb, (d + 255) / 256), 256, 0, st>>>(mc);
    kern::k_hc_combine<<<dim3((d + 255) / 256, nb), 256, 0, st>>>(
        sc_.R.as<float>(), sc_.y.as<float>(), sc_.inject.as<float>(), d, static_cast<int>(h_.n_hc), nb);
}

void Q4Runner::encode_layer_sh(uint32_t l, int nb) {
    cudaStream_t st = stream_.get();
    const DevMoe& moe = w_.layers()[l].moe;
    const float* mx = sc_.mixed.as<float>();
    const int sff = static_cast<int>(h_.shexp_ff);
    kern::launch_matvec(moe.shexp_gate.type, q4_dense_mv(moe.shexp_gate, sc_, mx, sc_.sh_g.as<float>(), nb), st);
    kern::launch_matvec(moe.shexp_up.type, q4_dense_mv(moe.shexp_up, sc_, mx, sc_.sh_u.as<float>(), nb), st);
    kern::k_silu_mul<<<(nb * sff + 255) / 256, 256, 0, st>>>(sc_.sh_g.as<float>(), sc_.sh_u.as<float>(),
                                                             sc_.sh_act.as<float>(), nb * sff);
    kern::launch_quantize_q8(sc_.sh_act.as<float>(), sc_.sh_xq.as<int8_t>(), sc_.sh_xmeta.as<kern::Q8Meta>(), sff, nb,
                             st);
    kern::MatvecArgs sda = q4_dense_mv(moe.shexp_down, sc_, sc_.sh_act.as<float>(), sc_.sh_down.as<float>(), nb);
    sda.xq = sc_.sh_xq.as<int8_t>();
    sda.meta = sc_.sh_xmeta.as<kern::Q8Meta>();
    kern::launch_matvec(moe.shexp_down.type, sda, st);
}

void Q4Runner::encode_moe_offload_gpu(uint32_t l, int nb, int n_gpu_work) {
    if (n_gpu_work <= 0) return;
    cudaStream_t st = stream_.get();
    const DevMoe& moe = w_.layers()[l].moe;
    const float* mx = sc_.mixed.as<float>();
    const int eff = static_cast<int>(h_.expert_ff);
    kern::MatvecArgs ga = q4_dense_mv(moe.gate_exps, sc_, mx, sc_.exp_g.as<float>(), nb);
    ga.exp_ids = offload_->d_gpu_slots();
    ga.work_x_idx = offload_->d_gpu_xidx();
    ga.exp_bytes = moe.gate_exps.exp_bytes;
    ga.n_work = n_gpu_work;
    kern::launch_matvec(moe.gate_exps.type, ga, st);
    kern::MatvecArgs ua = q4_dense_mv(moe.up_exps, sc_, mx, sc_.exp_u.as<float>(), nb);
    ua.exp_ids = offload_->d_gpu_slots();
    ua.work_x_idx = offload_->d_gpu_xidx();
    ua.exp_bytes = moe.up_exps.exp_bytes;
    ua.n_work = n_gpu_work;
    kern::launch_matvec(moe.up_exps.type, ua, st);
    kern::k_silu_mul_det<<<(n_gpu_work * eff + 255) / 256, 256, 0, st>>>(sc_.exp_g.as<float>(), sc_.exp_u.as<float>(),
                                                                         sc_.exp_act.as<float>(), n_gpu_work * eff);
    kern::launch_quantize_q8(sc_.exp_act.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), eff,
                             n_gpu_work, st);
    kern::MatvecArgs da = q4_dense_mv(moe.down_exps, sc_, sc_.exp_act.as<float>(), sc_.exp_down.as<float>(), nb);
    da.exp_ids = offload_->d_gpu_slots();
    da.exp_bytes = moe.down_exps.exp_bytes;
    da.n_work = n_gpu_work;
    da.x_div = 1;
    kern::launch_matvec(moe.down_exps.type, da, st);
}

void Q4Runner::launch_moe_combine(uint32_t l, int nb, bool has_cpu) {
    cudaStream_t st = stream_.get();
    const DevMoe& moe = w_.layers()[l].moe;
    const int d = static_cast<int>(h_.d);
    kern::MoeCombineArgs mc{sc_.y.as<float>(),
                            sc_.exp_down.as<float>(),
                            sc_.exp_w.as<float>(),
                            offload_->d_tok_map(),
                            has_cpu ? offload_->d_cpu_fix() : nullptr,
                            sc_.sh_down.as<float>(),
                            moe.shexp_gate_inp.as<float>(),
                            sc_.mixed.as<float>(),
                            d,
                            static_cast<int>(h_.n_expert_used),
                            true};
    kern::k_moe_combine<<<dim3(nb, (d + 255) / 256), 256, 0, st>>>(mc);
    kern::k_hc_combine<<<dim3((d + 255) / 256, nb), 256, 0, st>>>(
        sc_.R.as<float>(), sc_.y.as<float>(), sc_.inject.as<float>(), d, static_cast<int>(h_.n_hc), nb);
}

void Q4Runner::encode_pass_resident(int slot_idx, int nb) {
    cudaStream_t st = stream_.get();
    const int d = static_cast<int>(h_.d);
    const DevMat& emb = w_.tok_embd();
    kern::k_embed<<<dim3((d + 255) / 256, nb), 256, 0, st>>>(emb.ptr(), emb.type, emb.row_bytes, d,
                                                             sc_.step.as<kern::StepParams>(), sc_.emb.as<float>());
    kern::k_bcast_hc<<<dim3((d + 255) / 256, nb), 256, 0, st>>>(sc_.emb.as<float>(), sc_.R.as<float>(), d,
                                                                static_cast<int>(h_.n_hc), nb);
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        encode_layer_pre(slot_idx, l, nb);
        encode_moe_resident(l, nb);
    }
    encode_gr(w_.gr_head(), nullptr, nb);
    kern::launch_quantize_q8(sc_.mixed.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), d, nb, st);
    kern::launch_matvec(w_.output().type,
                        q4_dense_mv(w_.output(), sc_, sc_.mixed.as<float>(), sc_.logits.as<float>(), nb), st);
}

void Q4Runner::run_pass_offload(int slot_idx, int nb) {
    cudaStream_t st = stream_.get();
    const int d = static_cast<int>(h_.d);
    const DevMat& emb = w_.tok_embd();
    kern::k_embed<<<dim3((d + 255) / 256, nb), 256, 0, st>>>(emb.ptr(), emb.type, emb.row_bytes, d,
                                                             sc_.step.as<kern::StepParams>(), sc_.emb.as<float>());
    kern::k_bcast_hc<<<dim3((d + 255) / 256, nb), 256, 0, st>>>(sc_.emb.as<float>(), sc_.R.as<float>(), d,
                                                                static_cast<int>(h_.n_hc), nb);
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        exec_layer_pre(slot_idx, l, nb);
        offload_->copy_route_d2h(sc_.exp_ids.as<int>(), sc_.exp_w.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.raw(), nb,
                                 st);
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
    encode_gr(w_.gr_head(), nullptr, nb);
    kern::launch_quantize_q8(sc_.mixed.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), d, nb, st);
    kern::launch_matvec(w_.output().type,
                        q4_dense_mv(w_.output(), sc_, sc_.mixed.as<float>(), sc_.logits.as<float>(), nb), st);
}

}  // namespace tona::cuda
