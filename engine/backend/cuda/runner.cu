#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "backend/cuda/kernels/attn.h"
#include "backend/cuda/kernels/deltanet.h"
#include "backend/cuda/kernels/matvec.h"
#include "backend/cuda/kernels/ops.h"
#include "backend/cuda/runner.h"
#include "backend/env.h"

namespace tona::cuda {

namespace {

DevBuf alloc_counted(size_t bytes, size_t& total) {
    DevBuf b(bytes);
    total += bytes;
    return b;
}

kern::MatvecArgs dense_mv(const DevMat& m, const Scratch& sc, const float* xf, float* y, int nb) {
    kern::MatvecArgs a{};
    a.w = m.ptr();
    a.xq = sc.xq.as<int8_t>();
    a.meta = sc.xmeta.as<kern::Q8Meta>();
    a.xf = xf;
    a.y = y;
    a.exp_ids = nullptr;
    a.row_bytes = m.row_bytes;
    a.exp_bytes = 0;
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

}  // namespace

Runner::Runner(const DeviceInfo& dev, const Weights& w, const Qwen35MoeModel& m, int64_t max_ctx, int seqs)
    : dev_(dev), w_(w), h_(m.hp()), layout_(compute_seq_layout(h_)), max_ctx_(max_ctx) {
    if (h_.n_expert > 512) throw std::runtime_error("CUDA backend: n_expert > 512 is not supported");
    if (h_.head_dim > 256) throw std::runtime_error("CUDA backend: head_dim > 256 is not supported");
    if (h_.dn_conv > 8) throw std::runtime_error("CUDA backend: dn_conv > 8 is not supported");
    kern::upload_quant_tables();
    use_graphs_ = (env::integer("TONA_CUDA_GRAPH", 1) != 0);
    init_scratch();
    slots_.reserve(seqs);
    for (int s = 0; s < seqs; ++s) slots_.push_back(make_seq(h_, layout_, max_ctx_, stream_.get()));
    graphs_.resize(static_cast<size_t>(seqs) * backend::BMAX);
    h_logits_.alloc(static_cast<size_t>(seqs) * backend::BMAX * h_.vocab * sizeof(float));
    h_nan_.alloc(sizeof(int));
    *h_nan_.as<int>() = 0;
    alloc_bytes_ = sc_.total_bytes + static_cast<size_t>(seqs) *
                                         (3 * layout_.recurrent + static_cast<size_t>(max_ctx_) * layout_.kv_row());
    stream_.sync();
}

void Runner::init_scratch() {
    size_t& tot = sc_.total_bytes;
    const size_t B = backend::BMAX;
    const size_t d = h_.d;
    const size_t kd = static_cast<size_t>(h_.dn_k_heads) * h_.dn_head_dim;
    const size_t vd = static_cast<size_t>(h_.dn_v_heads) * h_.dn_head_dim;
    const size_t ch = 2 * kd + vd;
    const size_t aq = static_cast<size_t>(h_.n_head) * h_.head_dim;
    const size_t akv = static_cast<size_t>(h_.n_head_kv) * h_.head_dim;
    const size_t max_q_elems = std::max({B * d, B * vd, B * aq, B * h_.n_expert_used * h_.expert_ff, B * h_.shexp_ff});

    sc_.step = alloc_counted(sizeof(kern::StepParams), tot);
    sc_.nan_rows = alloc_counted(sizeof(int), tot);
    sc_.nan_rows.zero(stream_.get());
    sc_.r = alloc_counted(B * d * sizeof(float), tot);
    sc_.xnorm = alloc_counted(B * d * sizeof(float), tot);
    sc_.y = alloc_counted(B * d * sizeof(float), tot);
    sc_.xq = alloc_counted(std::max<size_t>(32, max_q_elems), tot);
    sc_.xmeta = alloc_counted(std::max<size_t>(1, max_q_elems / 32) * sizeof(kern::Q8Meta), tot);

    sc_.qkv = alloc_counted(B * ch * sizeof(float), tot);
    sc_.conv = alloc_counted(B * ch * sizeof(float), tot);
    sc_.dn_q = alloc_counted(B * kd * sizeof(float), tot);
    sc_.dn_k = alloc_counted(B * kd * sizeof(float), tot);
    sc_.dn_v = alloc_counted(B * vd * sizeof(float), tot);
    sc_.dn_z = alloc_counted(B * vd * sizeof(float), tot);
    sc_.dn_beta = alloc_counted(B * h_.dn_v_heads * sizeof(float), tot);
    sc_.dn_alpha = alloc_counted(B * h_.dn_v_heads * sizeof(float), tot);
    sc_.dn_out = alloc_counted(B * vd * sizeof(float), tot);

    sc_.qfull = alloc_counted(B * 2 * aq * sizeof(float), tot);
    sc_.q = alloc_counted(B * aq * sizeof(float), tot);
    sc_.gate = alloc_counted(B * aq * sizeof(float), tot);
    sc_.k = alloc_counted(B * akv * sizeof(float), tot);
    sc_.v = alloc_counted(B * akv * sizeof(float), tot);
    sc_.attn_out = alloc_counted(B * aq * sizeof(float), tot);
    sc_.part_o = alloc_counted(B * h_.n_head * kern::kAttnSplits * h_.head_dim * sizeof(float), tot);
    sc_.part_ml = alloc_counted(B * h_.n_head * kern::kAttnSplits * 2 * sizeof(float), tot);

    sc_.router = alloc_counted(B * h_.n_expert * sizeof(float), tot);
    sc_.exp_ids = alloc_counted(B * h_.n_expert_used * sizeof(int), tot);
    sc_.exp_w = alloc_counted(B * h_.n_expert_used * sizeof(float), tot);
    sc_.exp_g = alloc_counted(B * h_.n_expert_used * h_.expert_ff * sizeof(float), tot);
    sc_.exp_u = alloc_counted(B * h_.n_expert_used * h_.expert_ff * sizeof(float), tot);
    sc_.exp_act = alloc_counted(B * h_.n_expert_used * h_.expert_ff * sizeof(float), tot);
    sc_.exp_down = alloc_counted(B * h_.n_expert_used * d * sizeof(float), tot);
    sc_.sh_g = alloc_counted(B * h_.shexp_ff * sizeof(float), tot);
    sc_.sh_u = alloc_counted(B * h_.shexp_ff * sizeof(float), tot);
    sc_.sh_act = alloc_counted(B * h_.shexp_ff * sizeof(float), tot);
    sc_.sh_down = alloc_counted(B * d * sizeof(float), tot);
    sc_.logits = alloc_counted(B * h_.vocab * sizeof(float), tot);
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

void Runner::encode_moe(uint32_t l, int nb) {
    cudaStream_t st = stream_.get();
    const DevMoe& moe = w_.layers()[l].moe;
    const float* xn = sc_.xnorm.as<float>();
    const int n_used = static_cast<int>(h_.n_expert_used);
    const int eff = static_cast<int>(h_.expert_ff);
    const int sff = static_cast<int>(h_.shexp_ff);

    kern::launch_matvec(moe.router.type, dense_mv(moe.router, sc_, xn, sc_.router.as<float>(), nb), st);
    kern::RouterArgs ra{sc_.router.as<float>(), sc_.exp_ids.as<int>(),         sc_.exp_w.as<float>(),
                        sc_.nan_rows.as<int>(), static_cast<int>(h_.n_expert), n_used};
    kern::k_router_topk<<<nb, 256, 0, st>>>(ra);

    kern::launch_matvec(moe.gate_exps.type, exp_mv(moe.gate_exps, sc_, xn, sc_.exp_g.as<float>(), {nb, n_used, n_used}),
                        st);
    kern::launch_matvec(moe.up_exps.type, exp_mv(moe.up_exps, sc_, xn, sc_.exp_u.as<float>(), {nb, n_used, n_used}),
                        st);
    const int exp_n = nb * n_used * eff;
    kern::k_silu_mul<<<(exp_n + 255) / 256, 256, 0, st>>>(sc_.exp_g.as<float>(), sc_.exp_u.as<float>(),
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
                            sc_.sh_down.as<float>(),
                            moe.shexp_gate_inp.as<float>(),
                            xn,
                            static_cast<int>(h_.d),
                            n_used};
    kern::k_moe_combine<<<nb, 256, 0, st>>>(mc);
}

void Runner::encode_pass(int slot_idx, int nb) {
    cudaStream_t st = stream_.get();
    const int d = static_cast<int>(h_.d);
    const DevMat& emb = w_.tok_embd();
    kern::k_embed<<<dim3((d + 255) / 256, nb), 256, 0, st>>>(emb.ptr(), emb.type, emb.row_bytes, d,
                                                             sc_.step.as<kern::StepParams>(), sc_.r.as<float>());

    uint32_t dn_idx = 0;
    uint32_t attn_idx = 0;
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        const DevLayer& dl = w_.layers()[l];
        kern::k_rmsnorm<<<nb, 256, 0, st>>>(sc_.r.as<float>(), dl.attn_norm.as<float>(), sc_.xnorm.as<float>(), d,
                                            h_.rms_eps);
        kern::launch_quantize_q8(sc_.xnorm.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), d, nb, st);
        if (dl.kind == Qwen35LayerKind::DeltaNet) {
            encode_deltanet(slot_idx, l, dn_idx++, nb);
        } else {
            encode_attn(slot_idx, l, attn_idx++, nb);
        }
        kern::k_add_residual<<<(nb * d + 255) / 256, 256, 0, st>>>(sc_.r.as<float>(), sc_.y.as<float>(), nb * d);
        kern::k_rmsnorm<<<nb, 256, 0, st>>>(sc_.r.as<float>(), dl.post_attn_norm.as<float>(), sc_.xnorm.as<float>(), d,
                                            h_.rms_eps);
        kern::launch_quantize_q8(sc_.xnorm.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), d, nb, st);
        encode_moe(l, nb);
    }

    kern::k_rmsnorm<<<nb, 256, 0, st>>>(sc_.r.as<float>(), w_.output_norm().as<float>(), sc_.xnorm.as<float>(), d,
                                        h_.rms_eps);
    kern::launch_quantize_q8(sc_.xnorm.as<float>(), sc_.xq.as<int8_t>(), sc_.xmeta.as<kern::Q8Meta>(), d, nb, st);
    kern::launch_matvec(w_.output().type, dense_mv(w_.output(), sc_, sc_.xnorm.as<float>(), sc_.logits.as<float>(), nb),
                        st);
}

void Runner::exec_graph_or_stream(int slot_idx, int nb) {
    cudaStream_t st = stream_.get();
    if (!use_graphs_) {
        encode_pass(slot_idx, nb);
        return;
    }
    CudaGraphExec& g = graphs_[static_cast<size_t>(slot_idx) * backend::BMAX + (nb - 1)];
    if (!g) {
        cuda_check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "graph begin capture");
        encode_pass(slot_idx, nb);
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
    exec_graph_or_stream(slot_idx, nb);
    if (host_logits) {
        cuda_check(cudaMemcpyAsync(host_logits, sc_.logits.raw(), static_cast<size_t>(nb) * h_.vocab * sizeof(float),
                                   cudaMemcpyDeviceToHost, st),
                   "copy logits");
    }
    cuda_check(cudaMemcpyAsync(h_nan_.as<int>(), sc_.nan_rows.raw(), sizeof(int), cudaMemcpyDeviceToHost, st),
               "copy nan count");
    stream_.sync();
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

void Runner::commit(int m) {
    SeqState& s = slots_[cur_slot_];
    if (m < 1 || m > s.pending_nb) throw std::logic_error("CUDA backend: commit outside 1..nb");
    if (m < s.pending_nb) {
        copy_recurrent(s.backup, s.live, stream_.get());
        run_slot(cur_slot_, s.pending_tokens, m, nullptr, false);
    }
    for (int i = 0; i < m; ++i) s.tokens.push_back(s.pending_tokens[i]);
    s.pos += m;
    s.pending_nb = 0;
}

void Runner::reset() {
    clear_seq(slots_[cur_slot_], stream_.get());
    stream_.sync();
}

void Runner::recover() {
    (void)cudaGetLastError();
    for (auto& g : graphs_) g.reset();
    reset();
}

void Runner::save_state() {
    SeqState& s = slots_[cur_slot_];
    if (s.pending_nb != 0) throw std::logic_error("CUDA backend: save_state with uncommitted pass");
    copy_recurrent(s.live, s.saved, stream_.get());
    stream_.sync();
    s.has_saved = true;
    s.snap_pos = s.pos;
    s.snap_tokens = s.tokens;
}

void Runner::load_state() {
    SeqState& s = slots_[cur_slot_];
    if (!s.has_saved) throw std::logic_error("CUDA backend: load_state without save_state");
    copy_recurrent(s.saved, s.live, stream_.get());
    stream_.sync();
    s.pos = s.snap_pos;
    s.tokens = s.snap_tokens;
    s.pending_nb = 0;
}

void Runner::stash(backend::HostSnap& out) const { stash_seq(slots_[cur_slot_], layout_, out, stream_.get()); }

size_t Runner::stash_bytes() const {
    const SeqState& s = slots_[cur_slot_];
    if (!s.has_saved) return 0;
    return layout_.recurrent + static_cast<size_t>(s.snap_pos) * layout_.kv_row();
}

void Runner::unstash(const backend::HostSnap& in) {
    unstash_seq(slots_[cur_slot_], layout_, in, max_ctx_, stream_.get());
}

bool Runner::snap_fits(const backend::HostSnap& in) const { return snap_fits_seq(layout_, in, max_ctx_); }

void Runner::use_slot(int s) {
    if (s < 0 || s >= seqs()) throw std::logic_error("CUDA backend: slot index out of range");
    cur_slot_ = s;
}

}  // namespace tona::cuda
