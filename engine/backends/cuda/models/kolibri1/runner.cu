// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA forward pass runner implementation for Kolibri 1.1 (kolibri1), resident and offloaded MoE.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "backends/cuda/kernels/decode_fast.h"
#include "backends/cuda/kernels/matvec.h"
#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/models/kolibri1/kernels_norm_moe.h"
#include "backends/cuda/models/kolibri1/kernels_sliding.h"
#include "backends/cuda/models/kolibri1/kernels_sparse.h"
#include "backends/cuda/models/kolibri1/runner.h"
#include "base/env.h"

namespace tona::cuda::kolibri {

namespace {

size_t alloc_buf(DevBuf& b, size_t bytes) {
    b.alloc(bytes);
    return b.bytes();
}

}  // namespace

size_t KolibriRunner::alloc_scratch() {
    const size_t B = backend::BMAX;
    const size_t d = h_.d;
    const size_t aq = static_cast<size_t>(h_.n_head) * h_.head_dim;
    const size_t akv = static_cast<size_t>(h_.n_head_kv) * h_.head_dim;
    const size_t nu = B * h_.n_expert_used;
    size_t n = 0;
    const size_t sp = static_cast<size_t>(attn_splits_);
    const std::pair<DevBuf*, size_t> spec[] = {
        {&sc_.step, sizeof(kern::StepParams)},
        {&sc_.inv_freq, 64 * sizeof(double)},
        {&sc_.r, B * d * sizeof(float)},
        {&sc_.xn, B * d * sizeof(float)},
        {&sc_.y, B * d * sizeof(float)},
        {&sc_.xq, B * d},
        {&sc_.xm, B * (d / 32) * sizeof(kern::Q8Meta)},
        {&sc_.t_q, B * aq * sizeof(float)},
        {&sc_.t_k, B * akv * sizeof(float)},
        {&sc_.t_v, B * akv * sizeof(float)},
        {&sc_.t_o, B * aq * sizeof(float)},
        {&sc_.part_o, B * aq * sp * sizeof(float)},
        {&sc_.part_m, B * h_.n_head * sp * sizeof(float)},
        {&sc_.part_l, B * h_.n_head * sp * sizeof(float)},
        {&sc_.qo_q, B * aq},
        {&sc_.qo_m, B * (aq / 32) * sizeof(kern::Q8Meta)},
        {&sc_.q_route, B * kKolibriRouteMax * kNvfp4HeadBytes},
        {&sc_.pool_mask, B * layout_.max_blk},
        {&sc_.scores, B * static_cast<size_t>(max_ctx_) * sizeof(float)},
        {&sc_.cells, B * kKolibriMaxCells * sizeof(int32_t)},
        {&sc_.n_cells, B * sizeof(int32_t)},
        {&sc_.dg, B * h_.dense_ff * sizeof(float)},
        {&sc_.du, B * h_.dense_ff * sizeof(float)},
        {&sc_.dact, B * h_.dense_ff * sizeof(float)},
        {&sc_.dq_q, B * h_.dense_ff},
        {&sc_.dq_m, B * (h_.dense_ff / 32) * sizeof(kern::Q8Meta)},
        {&sc_.router_logits, B * h_.n_expert * sizeof(float)},
        {&sc_.exp_ids, nu * sizeof(int)},
        {&sc_.exp_w, nu * sizeof(float)},
        {&sc_.nan_rows, sizeof(int)},
        {&sc_.eg, nu * h_.expert_ff * sizeof(float)},
        {&sc_.eu, nu * h_.expert_ff * sizeof(float)},
        {&sc_.eact, nu * h_.expert_ff * sizeof(float)},
        {&sc_.eq_q, nu * h_.expert_ff},
        {&sc_.eq_m, nu * (h_.expert_ff / 32) * sizeof(kern::Q8Meta)},
        {&sc_.ed, nu * d * sizeof(float)},
        {&sc_.sh_g, B * h_.shexp_ff * sizeof(float)},
        {&sc_.sh_u, B * h_.shexp_ff * sizeof(float)},
        {&sc_.sh_act, B * h_.shexp_ff * sizeof(float)},
        {&sc_.sh_q, B * h_.shexp_ff},
        {&sc_.sh_m, B * (h_.shexp_ff / 32) * sizeof(kern::Q8Meta)},
        {&sc_.sh_d, B * d * sizeof(float)},
        {&sc_.logits, B * h_.vocab * sizeof(float)},
    };
    for (const auto& [buf, bytes] : spec) n += alloc_buf(*buf, bytes);
    return n;
}

KolibriRunner::KolibriRunner(const DeviceInfo& dev, const KolibriWeights& w, const Kolibri1Model& m, int64_t max_ctx,
                             int seqs)
    : dev_(dev),
      w_(w),
      h_(m.hp()),
      layout_(compute_kolibri_seq_layout(h_, max_ctx)),
      max_ctx_(max_ctx),
      slots_(std::max(1, seqs)),
      attn_splits_(pick_kolibri_splits(dev_, h_)) {
    alloc_bytes_ += alloc_scratch();
    k_kolibri_init_inv_freq<<<1, 64, 0, stream_.get()>>>(sc_.inv_freq.as<double>(), h_.rope_base);
    life_.init(static_cast<int>(slots_.size()));
    life_.set_base_bytes(slots_[0].alloc(h_, layout_, max_ctx_, stream_.get()));
    if (!w_.resident()) {
        offload_ = std::make_unique<KolibriOffload>(w_, h_);
        alloc_bytes_ += offload_->allocated_bytes();
    }
    if (kolibri_prefill_supported(m)) {
        prefill_ = std::make_unique<KolibriPrefillEngine>(dev_, w_, h_, layout_, max_ctx_);
        alloc_bytes_ += prefill_->allocated_bytes();
    }
    h_logits_.alloc(static_cast<size_t>(backend::BMAX) * h_.vocab * sizeof(float));
    h_nan_.alloc(sizeof(int));
    h_step_.alloc(sizeof(kern::StepParams));
    graphs_.resize(slots_.size());
    use_graph_ = w_.resident() && !env::flag("TONA_CUDA_NO_GRAPH");
    stream_.sync();
}

KolibriRunner::~KolibriRunner() = default;

void KolibriRunner::launch_dense_mv(const DevMat& mat, const float* xf, const int8_t* xq, const void* xm, float* y,
                                    int nb) {
    kern::MatvecArgs a{};
    a.w = mat.ptr();
    a.xq = xq;
    a.meta = static_cast<const kern::Q8Meta*>(xm);
    a.xf = xf;
    a.y = y;
    a.row_bytes = mat.row_bytes;
    a.k = static_cast<int>(mat.k);
    a.out_rows = static_cast<int>(mat.out_rows);
    a.n_used = 1;
    a.nb = nb;
    a.x_div = 1;
    kern::launch_matvec(mat.type, a, stream_.get());
}

void KolibriRunner::run_sliding(KolibriSeqState& st, const KolibriDevLayer& dl, uint32_t l, int nb) {
    const cudaStream_t s = stream_.get();
    launch_dense_mv(dl.attn.q, sc_.xn.as<float>(), sc_.xq.as<int8_t>(), sc_.xm.raw(), sc_.t_q.as<float>(), nb);
    launch_dense_mv(dl.attn.k, sc_.xn.as<float>(), sc_.xq.as<int8_t>(), sc_.xm.raw(), sc_.t_k.as<float>(), nb);
    launch_dense_mv(dl.attn.v, sc_.xn.as<float>(), sc_.xq.as<int8_t>(), sc_.xm.raw(), sc_.t_v.as<float>(), nb);

    const int nh = static_cast<int>(h_.n_head);
    const int nkv = static_cast<int>(h_.n_head_kv);
    const SlidingPrepArgs pa{sc_.t_q.as<float>(),
                             dl.attn.q_norm.as<float>(),
                             sc_.t_k.as<float>(),
                             dl.attn.k_norm.as<float>(),
                             sc_.t_v.as<float>(),
                             st.ring[l],
                             sc_.step.as<kern::StepParams>(),
                             sc_.inv_freq.as<double>(),
                             nh,
                             nkv,
                             layout_.ring_cap,
                             h_.rms_eps};
    k_kolibri_sliding_prep<<<dim3(nh + nkv, nb), 128, 0, s>>>(pa);

    const SlidingAttnArgs aa{sc_.t_q.as<float>(),
                             st.ring[l],
                             sc_.part_o.as<float>(),
                             sc_.part_m.as<float>(),
                             sc_.part_l.as<float>(),
                             sc_.t_o.as<float>(),
                             sc_.step.as<kern::StepParams>(),
                             nh,
                             nkv,
                             static_cast<int>(h_.window),
                             layout_.ring_cap,
                             attn_splits_,
                             1.0f / std::sqrt(static_cast<float>(h_.head_dim))};
    k_kolibri_sliding_attn_s1<<<dim3(nkv, nb, attn_splits_), 384, 0, s>>>(aa);
    k_kolibri_attn_split_s2<<<dim3(nh, nb), 128, 0, s>>>(sc_.part_o.as<float>(), sc_.part_m.as<float>(),
                                                         sc_.part_l.as<float>(), sc_.t_o.as<float>(), nh, attn_splits_);
    const int aq = nh * static_cast<int>(h_.head_dim);
    kern::launch_quantize_q8(sc_.t_o.as<float>(), sc_.qo_q.as<int8_t>(), sc_.qo_m.as<kern::Q8Meta>(), aq, nb, s);
    launch_dense_mv(dl.attn.o, sc_.t_o.as<float>(), sc_.qo_q.as<int8_t>(), sc_.qo_m.raw(), sc_.y.as<float>(), nb);
}

void KolibriRunner::run_sparse(KolibriSeqState& st, const KolibriDevLayer& dl, uint32_t l, int nb) {
    const cudaStream_t s = stream_.get();
    const bool owns = dl.attn.owns_kv;
    launch_dense_mv(dl.attn.q, sc_.xn.as<float>(), sc_.xq.as<int8_t>(), sc_.xm.raw(), sc_.t_q.as<float>(), nb);
    if (owns) {
        launch_dense_mv(dl.attn.k, sc_.xn.as<float>(), sc_.xq.as<int8_t>(), sc_.xm.raw(), sc_.t_k.as<float>(), nb);
        launch_dense_mv(dl.attn.v, sc_.xn.as<float>(), sc_.xq.as<int8_t>(), sc_.xm.raw(), sc_.t_v.as<float>(), nb);
    }
    const int nh = static_cast<int>(h_.n_head);
    const int nkv = static_cast<int>(h_.n_head_kv);
    const SparsePrepArgs pa{sc_.t_q.as<float>(),
                            dl.attn.q_norm.as<float>(),
                            owns ? sc_.t_k.as<float>() : nullptr,
                            owns ? dl.attn.k_norm.as<float>() : nullptr,
                            owns ? sc_.t_v.as<float>() : nullptr,
                            st.kv[l],
                            owns ? st.raw_k0[l] : nullptr,
                            sc_.step.as<kern::StepParams>(),
                            nh,
                            nkv,
                            owns ? 1 : 0,
                            layout_.raw_cap,
                            h_.rms_eps};
    k_kolibri_sparse_prep<<<dim3(nh + (owns ? nkv : 0), nb), 128, 0, s>>>(pa);

    if (owns) {
        const SparseFlushArgs fa{st.raw_k0[l], st.blk_sum[l], sc_.step.as<kern::StepParams>(),
                                 static_cast<int>(h_.pool_block), layout_.raw_cap};
        k_kolibri_sparse_flush_blk<<<nb, 128, 0, s>>>(fa);
    }
    const SparseScoreArgs sa{sc_.t_q.as<float>(),
                             st.kv[l],
                             st.blk_sum[l],
                             sc_.pool_mask.as<uint8_t>(),
                             sc_.scores.as<float>(),
                             sc_.cells.as<int32_t>(),
                             sc_.n_cells.as<int32_t>(),
                             sc_.q_route.as<uint8_t>(),
                             owns ? st.raw_k0[l] : nullptr,
                             sc_.step.as<kern::StepParams>(),
                             nh,
                             nkv,
                             h_.is_pool_source[l] ? 1 : 0,
                             owns ? 1 : 0,
                             static_cast<int>(h_.index_topk),
                             static_cast<int>(h_.pool_block),
                             static_cast<int>(h_.pool_blocks),
                             layout_.max_blk,
                             static_cast<int>(max_ctx_),
                             layout_.raw_cap};
    launch_kolibri_sparse_score(sa, nb, s);

    const SparseAttnArgs aa{sc_.t_q.as<float>(),
                            st.kv[l],
                            sc_.cells.as<int32_t>(),
                            sc_.n_cells.as<int32_t>(),
                            sc_.part_o.as<float>(),
                            sc_.part_m.as<float>(),
                            sc_.part_l.as<float>(),
                            sc_.t_o.as<float>(),
                            nh,
                            nkv,
                            attn_splits_,
                            1.0f / std::sqrt(static_cast<float>(h_.head_dim))};
    k_kolibri_sparse_attn_s1<<<dim3(nkv, nb, attn_splits_), 384, 0, s>>>(aa);
    k_kolibri_attn_split_s2<<<dim3(nh, nb), 128, 0, s>>>(sc_.part_o.as<float>(), sc_.part_m.as<float>(),
                                                         sc_.part_l.as<float>(), sc_.t_o.as<float>(), nh, attn_splits_);
    const int aq = nh * static_cast<int>(h_.head_dim);
    kern::launch_quantize_q8(sc_.t_o.as<float>(), sc_.qo_q.as<int8_t>(), sc_.qo_m.as<kern::Q8Meta>(), aq, nb, s);
    launch_dense_mv(dl.attn.o, sc_.t_o.as<float>(), sc_.qo_q.as<int8_t>(), sc_.qo_m.raw(), sc_.y.as<float>(), nb);
}

void KolibriRunner::run_dense_ffn(const KolibriDevLayer& dl, int nb) {
    const cudaStream_t s = stream_.get();
    launch_dense_mv(dl.dense_gate, sc_.xn.as<float>(), sc_.xq.as<int8_t>(), sc_.xm.raw(), sc_.dg.as<float>(), nb);
    launch_dense_mv(dl.dense_up, sc_.xn.as<float>(), sc_.xq.as<int8_t>(), sc_.xm.raw(), sc_.du.as<float>(), nb);
    const kern::SiluMulQ8Args sa{sc_.dg.as<float>(),
                                 sc_.du.as<float>(),
                                 sc_.dact.as<float>(),
                                 sc_.dq_q.as<int8_t>(),
                                 sc_.dq_m.as<kern::Q8Meta>(),
                                 static_cast<int>(h_.dense_ff),
                                 nb};
    kern::launch_silu_mul_q8(true, sa, s);
    launch_dense_mv(dl.dense_down, sc_.dact.as<float>(), sc_.dq_q.as<int8_t>(), sc_.dq_m.raw(), sc_.y.as<float>(), nb);
}

void KolibriRunner::run_shared_expert(const KolibriDevMoe& dm, int nb) {
    const cudaStream_t s = stream_.get();
    launch_dense_mv(dm.shexp_gate, sc_.xn.as<float>(), sc_.xq.as<int8_t>(), sc_.xm.raw(), sc_.sh_g.as<float>(), nb);
    launch_dense_mv(dm.shexp_up, sc_.xn.as<float>(), sc_.xq.as<int8_t>(), sc_.xm.raw(), sc_.sh_u.as<float>(), nb);
    const kern::SiluMulQ8Args sa{sc_.sh_g.as<float>(),
                                 sc_.sh_u.as<float>(),
                                 sc_.sh_act.as<float>(),
                                 sc_.sh_q.as<int8_t>(),
                                 sc_.sh_m.as<kern::Q8Meta>(),
                                 static_cast<int>(h_.shexp_ff),
                                 nb};
    kern::launch_silu_mul_q8(true, sa, s);
    launch_dense_mv(dm.shexp_down, sc_.sh_act.as<float>(), sc_.sh_q.as<int8_t>(), sc_.sh_m.raw(), sc_.sh_d.as<float>(),
                    nb);
}

void KolibriRunner::run_moe(const KolibriDevLayer& dl, uint32_t l, int nb) {
    const cudaStream_t s = stream_.get();
    const KolibriDevMoe& dm = dl.moe;
    const int d = static_cast<int>(h_.d);
    const int nu = static_cast<int>(h_.n_expert_used);
    const int ff = static_cast<int>(h_.expert_ff);

    launch_dense_mv(dm.router, sc_.xn.as<float>(), sc_.xq.as<int8_t>(), sc_.xm.raw(), sc_.router_logits.as<float>(),
                    nb);
    const SigmoidRawRouterArgs ra{sc_.router_logits.as<float>(),
                                  dm.router_bias.as<float>(),
                                  sc_.exp_ids.as<int>(),
                                  sc_.exp_w.as<float>(),
                                  sc_.nan_rows.as<int>(),
                                  static_cast<int>(h_.n_expert),
                                  nu};
    k_kolibri_router_sigmoid_raw<<<nb, 256, 0, s>>>(ra);

    int n_work = nb * nu;
    const int* exp_slots = sc_.exp_ids.as<int>();
    const int* work_x = nullptr;
    const int* tok_map = nullptr;
    const int64_t* cpu_fix = nullptr;

    if (offload_) {
        offload_->copy_route_d2h(sc_.exp_ids.as<int>(), sc_.exp_w.as<float>(), sc_.xq.as<int8_t>(), sc_.xm.raw(), nb,
                                 s);
        offload_->plan_layer(l, nb, work_plan_, s);
        n_work = work_plan_.n_gpu_work;
        exp_slots = offload_->d_gpu_slots();
        work_x = offload_->d_gpu_xidx();
        tok_map = offload_->d_tok_map();
        cpu_fix = (work_plan_.n_cpu_exps > 0) ? offload_->d_cpu_fix() : nullptr;
    }

    if (n_work > 0) {
        auto launch_exp = [&](const DevMat& mat, const float* xf, const int8_t* xq, const void* xm, float* y,
                              const int* wx, int x_div) {
            kern::MatvecArgs a{};
            a.w = mat.ptr();
            a.xq = xq;
            a.meta = static_cast<const kern::Q8Meta*>(xm);
            a.xf = xf;
            a.y = y;
            a.exp_ids = exp_slots;
            a.work_x_idx = wx;
            a.row_bytes = mat.row_bytes;
            a.exp_bytes = mat.exp_bytes;
            a.k = static_cast<int>(mat.k);
            a.out_rows = static_cast<int>(mat.out_rows);
            a.n_used = nu;
            a.nb = nb;
            a.x_div = x_div;
            a.n_work = n_work;
            kern::launch_matvec(mat.type, a, s);
        };
        launch_exp(dm.gate_exps, sc_.xn.as<float>(), sc_.xq.as<int8_t>(), sc_.xm.raw(), sc_.eg.as<float>(), work_x, nu);
        launch_exp(dm.up_exps, sc_.xn.as<float>(), sc_.xq.as<int8_t>(), sc_.xm.raw(), sc_.eu.as<float>(), work_x, nu);
        const kern::SiluMulQ8Args sa{sc_.eg.as<float>(),
                                     sc_.eu.as<float>(),
                                     sc_.eact.as<float>(),
                                     sc_.eq_q.as<int8_t>(),
                                     sc_.eq_m.as<kern::Q8Meta>(),
                                     ff,
                                     n_work};
        kern::launch_silu_mul_q8(true, sa, s);
        launch_exp(dm.down_exps, sc_.eact.as<float>(), sc_.eq_q.as<int8_t>(), sc_.eq_m.raw(), sc_.ed.as<float>(),
                   nullptr, 1);
    }
    run_shared_expert(dm, nb);

    if (offload_) {
        offload_->run_cpu_misses(l, nb, work_plan_);
        offload_->copy_cpu_fix_h2d(nb, work_plan_, s);
    }
    const MoeSumUngatedArgs ma{
        sc_.y.as<float>(), sc_.ed.as<float>(), sc_.exp_w.as<float>(), tok_map, cpu_fix, sc_.sh_d.as<float>(), d, nu};
    k_kolibri_moe_sum_ungated<<<dim3((d + 255) / 256, nb), 256, 0, s>>>(ma);
    if (offload_) offload_->schedule_fills(l, work_plan_, s);
}

void KolibriRunner::run_layer(KolibriSeqState& st, uint32_t l, int nb) {
    const cudaStream_t s = stream_.get();
    const KolibriDevLayer& dl = w_.layers()[l];
    const int d = static_cast<int>(h_.d);
    if (dl.is_window) {
        run_sliding(st, dl, l, nb);
    } else {
        run_sparse(st, dl, l, nb);
    }
    const SandwichNormArgs post_attn{sc_.r.as<float>(),
                                     sc_.y.as<float>(),
                                     dl.post_attn_norm.as<float>(),
                                     dl.ffn_norm.as<float>(),
                                     sc_.r.as<float>(),
                                     sc_.xn.as<float>(),
                                     sc_.xq.as<int8_t>(),
                                     sc_.xm.as<kern::Q8Meta>(),
                                     d,
                                     h_.rms_eps};
    k_kolibri_sandwich_norm<<<nb, 256, 0, s>>>(post_attn);

    if (dl.is_moe) {
        run_moe(dl, l, nb);
    } else {
        run_dense_ffn(dl, nb);
    }
    const bool last = (l + 1 == h_.n_layer);
    const float* next_w = last ? w_.output_norm().as<float>() : w_.layers()[l + 1].attn_norm.as<float>();
    const SandwichNormArgs post_ffn{
        sc_.r.as<float>(),  sc_.y.as<float>(),   dl.post_ffn_norm.as<float>(), next_w, sc_.r.as<float>(),
        sc_.xn.as<float>(), sc_.xq.as<int8_t>(), sc_.xm.as<kern::Q8Meta>(),    d,      h_.rms_eps};
    k_kolibri_sandwich_norm<<<nb, 256, 0, s>>>(post_ffn);
}

void KolibriRunner::run_slot_kernels(KolibriSeqState& st, int nb) {
    const cudaStream_t s = stream_.get();
    cuda_check(cudaMemsetAsync(sc_.nan_rows.raw(), 0, sizeof(int), s), "kolibri nan zero");
    const int d = static_cast<int>(h_.d);
    const DevMat& emb = w_.tok_embd();
    kern::k_embed<<<dim3((d + 255) / 256, nb), 256, 0, s>>>(emb.ptr(), emb.type, emb.row_bytes, d,
                                                            sc_.step.as<kern::StepParams>(), sc_.r.as<float>());
    const SandwichNormArgs first{sc_.r.as<float>(),
                                 nullptr,
                                 nullptr,
                                 w_.layers()[0].attn_norm.as<float>(),
                                 sc_.r.as<float>(),
                                 sc_.xn.as<float>(),
                                 sc_.xq.as<int8_t>(),
                                 sc_.xm.as<kern::Q8Meta>(),
                                 d,
                                 h_.rms_eps};
    k_kolibri_sandwich_norm<<<nb, 256, 0, s>>>(first);
    for (uint32_t l = 0; l < h_.n_layer; ++l) run_layer(st, l, nb);
    launch_dense_mv(w_.output(), sc_.xn.as<float>(), sc_.xq.as<int8_t>(), sc_.xm.raw(), sc_.logits.as<float>(), nb);
}

void KolibriRunner::check_sync_timeout(cudaError_t err) {
    if (err == cudaSuccess) return;
    if (err == cudaErrorLaunchTimeout) {
        const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        if (watchdog_.record_timeout(now)) {
            std::fprintf(stderr, "CUDA kolibri1: repeated timeout within 60 s; exiting with EXIT_GPU_STALLED\n");
            std::exit(backend::EXIT_GPU_STALLED);
        }
    }
    cuda_check(err, "kolibri cudaStreamSynchronize");
}

void KolibriRunner::run_slot(int slot_idx, const int32_t* tokens, int nb, float* host_logits) {
    if (slot_idx < 0 || slot_idx >= static_cast<int>(slots_.size()))
        throw std::out_of_range("CUDA kolibri1: slot out of range");
    if (nb < 1 || nb > backend::BMAX) throw std::logic_error("CUDA kolibri1: pass width out of range");
    for (int i = 0; i < nb; ++i) {
        if (tokens[i] < 0 || tokens[i] >= static_cast<int32_t>(h_.vocab))
            throw std::runtime_error("CUDA kolibri1: token outside vocabulary");
    }
    KolibriSeqState& st = slots_[slot_idx];
    if (st.pos + nb > max_ctx_) throw std::runtime_error("CUDA kolibri1: context length exceeded");
    ensure_kv_capacity(slot_idx, st.pos + nb);
    st.pending.clear();

    const cudaStream_t s = stream_.get();
    auto* sp = h_step_.as<kern::StepParams>();
    std::memset(sp, 0, sizeof(*sp));
    for (int i = 0; i < nb; ++i) sp->tokens[i] = tokens[i];
    sp->pos = static_cast<int32_t>(st.pos);
    sp->nb = nb;
    cuda_check(cudaMemcpyAsync(sc_.step.raw(), sp, sizeof(*sp), cudaMemcpyHostToDevice, s), "kolibri step h2d");

    if (use_graph_) {
        launch_or_capture_graph(
            graphs_[slot_idx][nb], s, [&] { run_slot_kernels(st, nb); }, cudaStreamCaptureModeRelaxed);
    } else {
        run_slot_kernels(st, nb);
    }

    const size_t lg_bytes = static_cast<size_t>(nb) * h_.vocab * sizeof(float);
    cuda_check(cudaMemcpyAsync(host_logits, sc_.logits.raw(), lg_bytes, cudaMemcpyDeviceToHost, s), "kolibri lg d2h");
    cuda_check(cudaMemcpyAsync(h_nan_.as<void>(), sc_.nan_rows.raw(), sizeof(int), cudaMemcpyDeviceToHost, s),
               "kolibri nan d2h");
    check_sync_timeout(cudaStreamSynchronize(s));
    st.pending.assign(tokens, tokens + nb);
    const int nans = *h_nan_.as<int>();
    if (nans > 0) nan_rows_ += nans;
}

const float* KolibriRunner::forward(const int* slots, const int* n, int k, const int32_t* tok) {
    if (k < 1 || k > static_cast<int>(slots_.size())) throw std::logic_error("CUDA kolibri1: invalid slot count");
    int total = 0;
    for (int i = 0; i < k; ++i) {
        if (slots[i] < 0 || slots[i] >= static_cast<int>(slots_.size()))
            throw std::out_of_range("CUDA kolibri1: slot out of range");
        if (!life_.active(slots[i])) throw std::logic_error("CUDA kolibri1: forward on a slot without storage");
        if (n[i] < 0 || n[i] > backend::BMAX) throw std::logic_error("CUDA kolibri1: pass width out of range");
        total += n[i];
    }
    if (total < 1 || total > backend::BMAX) throw std::logic_error("CUDA kolibri1: pass width out of range");
    int off = 0;
    for (int i = 0; i < k; ++i) {
        if (n[i] <= 0) continue;
        run_slot(slots[i], tok + off, n[i], h_logits_.as<float>() + static_cast<size_t>(off) * h_.vocab);
        off += n[i];
    }
    return h_logits_.as<float>();
}
}  // namespace tona::cuda::kolibri
