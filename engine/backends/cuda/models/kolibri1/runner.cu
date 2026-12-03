// CUDA forward pass runner implementation for Kolibri 1.1 (kolibri1), resident and offloaded MoE.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "backends/cuda/kernels/decode_fast.h"
#include "backends/cuda/kernels/matvec.h"
#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/models/kolibri1/kernels_norm_moe.h"
#include "backends/cuda/models/kolibri1/kernels_sliding.h"
#include "backends/cuda/models/kolibri1/kernels_sparse.h"
#include "backends/cuda/models/kolibri1/runner.h"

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
    n += alloc_buf(sc_.step, sizeof(kern::StepParams));
    n += alloc_buf(sc_.r, B * d * sizeof(float));
    n += alloc_buf(sc_.xn, B * d * sizeof(float));
    n += alloc_buf(sc_.y, B * d * sizeof(float));
    n += alloc_buf(sc_.xq, B * d);
    n += alloc_buf(sc_.xm, B * (d / 32) * sizeof(kern::Q8Meta));
    n += alloc_buf(sc_.t_q, B * aq * sizeof(float));
    n += alloc_buf(sc_.t_k, B * akv * sizeof(float));
    n += alloc_buf(sc_.t_v, B * akv * sizeof(float));
    n += alloc_buf(sc_.t_o, B * aq * sizeof(float));
    n += alloc_buf(sc_.qo_q, B * aq);
    n += alloc_buf(sc_.qo_m, B * (aq / 32) * sizeof(kern::Q8Meta));
    n += alloc_buf(sc_.q_route, B * kKolibriRouteMax * kNvfp4HeadBytes);
    n += alloc_buf(sc_.pool_mask, B * layout_.max_blk);
    n += alloc_buf(sc_.scores, B * static_cast<size_t>(max_ctx_) * sizeof(float));
    n += alloc_buf(sc_.cells, B * kKolibriMaxCells * sizeof(int32_t));
    n += alloc_buf(sc_.n_cells, B * sizeof(int32_t));
    n += alloc_buf(sc_.dg, B * h_.dense_ff * sizeof(float));
    n += alloc_buf(sc_.du, B * h_.dense_ff * sizeof(float));
    n += alloc_buf(sc_.dact, B * h_.dense_ff * sizeof(float));
    n += alloc_buf(sc_.dq_q, B * h_.dense_ff);
    n += alloc_buf(sc_.dq_m, B * (h_.dense_ff / 32) * sizeof(kern::Q8Meta));
    n += alloc_buf(sc_.router_logits, B * h_.n_expert * sizeof(float));
    n += alloc_buf(sc_.exp_ids, nu * sizeof(int));
    n += alloc_buf(sc_.exp_w, nu * sizeof(float));
    n += alloc_buf(sc_.nan_rows, sizeof(int));
    n += alloc_buf(sc_.eg, nu * h_.expert_ff * sizeof(float));
    n += alloc_buf(sc_.eu, nu * h_.expert_ff * sizeof(float));
    n += alloc_buf(sc_.eact, nu * h_.expert_ff * sizeof(float));
    n += alloc_buf(sc_.eq_q, nu * h_.expert_ff);
    n += alloc_buf(sc_.eq_m, nu * (h_.expert_ff / 32) * sizeof(kern::Q8Meta));
    n += alloc_buf(sc_.ed, nu * d * sizeof(float));
    n += alloc_buf(sc_.sh_g, B * h_.shexp_ff * sizeof(float));
    n += alloc_buf(sc_.sh_u, B * h_.shexp_ff * sizeof(float));
    n += alloc_buf(sc_.sh_act, B * h_.shexp_ff * sizeof(float));
    n += alloc_buf(sc_.sh_q, B * h_.shexp_ff);
    n += alloc_buf(sc_.sh_m, B * (h_.shexp_ff / 32) * sizeof(kern::Q8Meta));
    n += alloc_buf(sc_.sh_d, B * d * sizeof(float));
    n += alloc_buf(sc_.logits, B * h_.vocab * sizeof(float));
    return n;
}

KolibriRunner::KolibriRunner(const DeviceInfo& dev, const KolibriWeights& w, const Kolibri1Model& m, int64_t max_ctx,
                             int seqs)
    : dev_(dev),
      w_(w),
      h_(m.hp()),
      layout_(compute_kolibri_seq_layout(h_, max_ctx)),
      max_ctx_(max_ctx),
      slots_(std::max(1, seqs)) {
    alloc_bytes_ += alloc_scratch();
    for (auto& s : slots_) alloc_bytes_ += s.alloc(h_, layout_, max_ctx_, stream_.get());
    if (!w_.resident()) {
        offload_ = std::make_unique<KolibriOffload>(w_, h_);
        alloc_bytes_ += offload_->allocated_bytes();
    }
    h_logits_.alloc(static_cast<size_t>(backend::BMAX) * h_.vocab * sizeof(float));
    h_nan_.alloc(sizeof(int));
    stream_.sync();
}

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
                             nh,
                             nkv,
                             layout_.ring_cap,
                             h_.rms_eps,
                             h_.rope_base};
    k_kolibri_sliding_prep<<<dim3(nh + nkv, nb), 128, 0, s>>>(pa);

    const SlidingAttnArgs aa{sc_.t_q.as<float>(),
                             st.ring[l],
                             sc_.t_o.as<float>(),
                             sc_.step.as<kern::StepParams>(),
                             nh,
                             nkv,
                             static_cast<int>(h_.window),
                             layout_.ring_cap,
                             1.0f / std::sqrt(static_cast<float>(h_.head_dim))};
    k_kolibri_sliding_attn<<<dim3(nh, nb), 32, 0, s>>>(aa);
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
    k_kolibri_sparse_score<<<nb, 256, 0, s>>>(sa);

    const SparseAttnArgs aa{sc_.t_q.as<float>(),
                            st.kv[l],
                            sc_.cells.as<int32_t>(),
                            sc_.n_cells.as<int32_t>(),
                            sc_.t_o.as<float>(),
                            nh,
                            nkv,
                            1.0f / std::sqrt(static_cast<float>(h_.head_dim))};
    k_kolibri_sparse_attn<<<dim3(nh, nb), 32, 0, s>>>(aa);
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

void KolibriRunner::run_slot(int slot_idx, const int32_t* tokens, int nb, float* host_logits) {
    KolibriSeqState& st = slots_[slot_idx];
    if (st.pos + nb > max_ctx_) throw std::runtime_error("CUDA kolibri1: context length exceeded");
    st.pending.assign(tokens, tokens + nb);

    const cudaStream_t s = stream_.get();
    kern::StepParams sp{};
    for (int i = 0; i < nb; ++i) sp.tokens[i] = tokens[i];
    sp.pos = static_cast<int32_t>(st.pos);
    sp.nb = nb;
    cuda_check(cudaMemcpyAsync(sc_.step.raw(), &sp, sizeof(sp), cudaMemcpyHostToDevice, s), "kolibri step h2d");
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
    const size_t lg_bytes = static_cast<size_t>(nb) * h_.vocab * sizeof(float);
    cuda_check(cudaMemcpyAsync(host_logits, sc_.logits.raw(), lg_bytes, cudaMemcpyDeviceToHost, s), "kolibri lg d2h");
    cuda_check(cudaMemcpyAsync(h_nan_.as<void>(), sc_.nan_rows.raw(), sizeof(int), cudaMemcpyDeviceToHost, s),
               "kolibri nan d2h");
    stream_.sync();
    const int nans = *h_nan_.as<int>();
    if (nans > 0) nan_rows_ += nans;
}

const float* KolibriRunner::forward(const int* slots, const int* n, int k, const int32_t* tok) {
    int total = 0;
    for (int i = 0; i < k; ++i) total += n[i];
    if (total < 1 || total > backend::BMAX) throw std::logic_error("CUDA kolibri1: pass width out of range");
    int off = 0;
    for (int i = 0; i < k; ++i) {
        if (n[i] <= 0) continue;
        run_slot(slots[i], tok + off, n[i], h_logits_.as<float>() + static_cast<size_t>(off) * h_.vocab);
        off += n[i];
    }
    return h_logits_.as<float>();
}

void KolibriRunner::commit(int m) {
    KolibriSeqState& st = slots_[cur_slot_];
    if (m < 0 || m > static_cast<int>(st.pending.size())) throw std::logic_error("CUDA kolibri1: commit out of range");
    st.tokens.insert(st.tokens.end(), st.pending.begin(), st.pending.begin() + m);
    st.pos += m;
    st.pending.clear();
}

void KolibriRunner::reset() {
    if (offload_) offload_->sync_copies();
    slots_[cur_slot_].reset(stream_.get());
    stream_.sync();
}

void KolibriRunner::recover() {
    if (offload_) offload_->sync_copies();
    stream_.sync();
}

void KolibriRunner::save_state() {
    slots_[cur_slot_].save_state(stream_.get());
    stream_.sync();
}

void KolibriRunner::load_state() {
    slots_[cur_slot_].load_state(stream_.get());
    stream_.sync();
}

void KolibriRunner::stash(backend::HostSnap& out) const { slots_[cur_slot_].stash(layout_, out, stream_.get()); }
size_t KolibriRunner::stash_bytes() const { return slots_[cur_slot_].stash_bytes(layout_); }
void KolibriRunner::unstash(const backend::HostSnap& in) {
    slots_[cur_slot_].unstash(layout_, in, stream_.get());
    stream_.sync();
}
bool KolibriRunner::snap_fits(const backend::HostSnap& in) const { return slots_[cur_slot_].snap_fits(layout_, in); }

void KolibriRunner::use_slot(int s) {
    if (s < 0 || s >= static_cast<int>(slots_.size())) throw std::out_of_range("CUDA kolibri1: slot out of range");
    cur_slot_ = s;
}

}  // namespace tona::cuda::kolibri
