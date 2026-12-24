// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Q4Runner constructor, sequence lifecycle, checkpoint/stash, and MTP forwarding methods for qwen4exp.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

#include "backends/cuda/kernels/deltanet.h"
#include "backends/cuda/kernels/dequant_q8.h"
#include "backends/cuda/kernels/matvec.h"
#include "backends/cuda/kernels/mtp_ops.h"
#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/kernels/q4_ops.h"
#include "backends/cuda/models/qwen4exp/q4_ple.h"
#include "backends/cuda/models/qwen4exp/q4_runner.h"
#include "base/env.h"
#include "base/stall.h"
#include "core/memory/snap_layout.h"

namespace tona::cuda {

namespace {

template <typename Fn>
void q4_launch_or_capture(CudaGraphExec& g, cudaStream_t st, Fn&& fn) {
    launch_or_capture_graph(g, st, std::forward<Fn>(fn), cudaStreamCaptureModeThreadLocal);
}

}  // namespace

void Q4Runner::exec_resident(int slot_idx, int nb) {
    if (!use_graphs_) {
        encode_pass_resident(slot_idx, nb);
        return;
    }
    CudaGraphExec& g = graphs_[static_cast<size_t>(slot_idx) * backend::BMAX + (nb - 1)];
    q4_launch_or_capture(g, stream_.get(), [&] { encode_pass_resident(slot_idx, nb); });
}

void Q4Runner::exec_layer_pre(int slot_idx, uint32_t l, int nb) {
    if (!use_graphs_) {
        encode_layer_pre(slot_idx, l, nb);
        return;
    }
    const size_t idx = (static_cast<size_t>(slot_idx) * backend::BMAX + (nb - 1)) * h_.n_layer + l;
    q4_launch_or_capture(graphs_pre_[idx], stream_.get(), [&] { encode_layer_pre(slot_idx, l, nb); });
}

void Q4Runner::exec_layer_sh(uint32_t l, int nb) {
    if (!use_graphs_) {
        encode_layer_sh(l, nb);
        return;
    }
    const size_t idx = static_cast<size_t>(nb - 1) * h_.n_layer + l;
    q4_launch_or_capture(graphs_sh_[idx], stream_.get(), [&] { encode_layer_sh(l, nb); });
}

void Q4Runner::exec_layer_hit(uint32_t l, int nb) {
    const int full_work = nb * static_cast<int>(h_.n_expert_used);
    const size_t idx = static_cast<size_t>(nb - 1) * h_.n_layer + l;
    q4_launch_or_capture(graphs_hit_[idx], stream_.get(), [&] {
        encode_moe_offload_gpu(l, nb, full_work);
        launch_moe_combine(l, nb, false);
    });
}

Q4Runner::Q4Runner(const DeviceInfo& dev, const Q4Weights& w, const Qwen4ExpModel& m, const Q4RunnerLimits& lim)
    : dev_(dev), w_(w), model_(m), h_(m.hp()), layout_(compute_q4_seq_layout(h_, lim.kv_int8)), max_ctx_(lim.max_ctx) {
    const int seqs = lim.seqs;
    const bool enable_mtp = lim.enable_mtp;
    layout_.kv_hot = lim.kv_hot;
    const uint32_t mtp_exp = w_.has_mtp_weights() ? w_.mtp().n_expert : 0u;
    const uint32_t mtp_used = w_.has_mtp_weights() ? w_.mtp().n_used : 0u;
    q4_check_runner_shapes(h_, w_.has_mtp_weights(), mtp_exp, mtp_used);
    kern::upload_quant_tables();
    ensure_quant_tables();
    use_graphs_ = (env::integer("TONA_CUDA_GRAPH", 1) != 0);
    split_hits_ = (env::integer("TONA_CUDA_SPLIT_HITS", 1) != 0);
    lookahead_ = (env::integer("TONA_CUDA_LOOKAHEAD", 0) != 0);

    dn_idx_map_.assign(h_.n_layer, 0);
    qsa_idx_map_.assign(h_.n_layer, 0);
    uint32_t dn_i = 0, qs_i = 0;
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        if (w_.layers()[l].is_qsa) {
            qsa_idx_map_[l] = qs_i++;
        } else {
            dn_idx_map_[l] = dn_i++;
        }
    }

    const int max_exp = static_cast<int>(std::max(h_.n_expert, w_.has_mtp_weights() ? w_.mtp().n_expert : 0u));
    const int max_used = static_cast<int>(std::max(h_.n_expert_used, w_.has_mtp_weights() ? w_.mtp().n_used : 0u));
    sc_ = alloc_q4_scratch(h_, {max_exp, max_used, max_ctx_, sizeof(kern::StepParams), sizeof(kern::Q8Meta)},
                           stream_.get());
    slots_.reserve(seqs);
    for (int s = 0; s < seqs; ++s) slots_.push_back(make_q4_seq(h_, layout_, max_ctx_, stream_.get()));
    if (w_.resident()) {
        graphs_.resize(static_cast<size_t>(seqs) * backend::BMAX);
    } else {
        offload_ = std::make_unique<Q4OffloadEngine>(w_, h_);
        graphs_pre_.resize(static_cast<size_t>(seqs) * backend::BMAX * h_.n_layer);
        graphs_sh_.resize(static_cast<size_t>(backend::BMAX) * h_.n_layer);
        graphs_hit_.resize(static_cast<size_t>(backend::BMAX) * h_.n_layer);
    }
    h_ple_.alloc(static_cast<size_t>(backend::BMAX) * h_.d * sizeof(float));
    h_logits_.alloc(static_cast<size_t>(seqs) * backend::BMAX * h_.vocab * sizeof(float));
    h_nan_.alloc(sizeof(int));
    *h_nan_.as<int>() = 0;
    fw_pos_.assign(seqs, 0);
    fw_nb_.assign(seqs, 0);
    if (enable_mtp && w_.has_mtp_weights()) {
        mtp_ = std::make_unique<Q4MtpEngine>(m, w_, sc_, MtpConfig{max_ctx_, seqs, use_graphs_}, stream_.get());
        trunk_h_.alloc(static_cast<size_t>(seqs) * backend::BMAX * h_.n_hc * h_.d * sizeof(float));
    }
    const size_t ch = 2 * static_cast<size_t>(h_.dn_k_dim()) + h_.dn_v_dim();
    pend_ple_.alloc(static_cast<size_t>(seqs) * backend::BMAX * h_.n_hc * h_.d * sizeof(float));
    if (layout_.n_dn > 0) {
        pend_dn_qkv_.alloc(static_cast<size_t>(seqs) * layout_.n_dn * backend::BMAX * ch * sizeof(float));
        pend_dn_ba_.alloc(static_cast<size_t>(seqs) * layout_.n_dn * 2 * backend::BMAX * h_.dn_v_heads * sizeof(float));
    }
    if (layout_.n_qsa > 0) {
        pend_idx_k_.alloc(static_cast<size_t>(seqs) * layout_.n_qsa * backend::BMAX * h_.idx_dim * sizeof(float));
    }
    graphs_replay_.resize(static_cast<size_t>(seqs) * (backend::BMAX - 1));
    alloc_bytes_ = sc_.total_bytes + (offload_ ? offload_->allocated_bytes() : 0) +
                   (mtp_ ? mtp_->allocated_bytes() : 0) + trunk_h_.bytes() + pend_ple_.bytes() + pend_dn_qkv_.bytes() +
                   pend_dn_ba_.bytes() + pend_idx_k_.bytes() +
                   static_cast<size_t>(seqs) *
                       (3 * layout_.recurrent + static_cast<size_t>(std::min(max_ctx_, lim.kv_hot)) * layout_.kv_row() +
                        layout_.idx_pool_bytes(max_ctx_, h_.idx_block, h_.idx_dim));
    stream_.sync();
}

void Q4Runner::replay_recurrent(int slot_idx, int m) {
    cudaStream_t st = stream_.get();
    Q4SeqState& s = slots_[slot_idx];
    copy_q4_recurrent(s.backup, s.live, st);
    kern::StepParams sp{};
    sp.pos = static_cast<int32_t>(s.pos);
    sp.nb = m;
    cuda_check(cudaMemcpyAsync(sc_.step.raw(), &sp, sizeof(sp), cudaMemcpyHostToDevice, st), "q4 replay step");

    auto encode = [&] {
        const int hcd = static_cast<int>(h_.n_hc * h_.d);
        const float* p_ple = pend_ple_.as<float>() + static_cast<int64_t>(slot_idx) * backend::BMAX * hcd;
        kern::k_ple_hist_only<<<(hcd + 255) / 256, 256, 0, st>>>(
            p_ple, s.live.ple_hist, hcd, static_cast<int>(h_.ple_conv), static_cast<int>(h_.ple_ngram), m);

        const int kd = static_cast<int>(h_.dn_k_dim());
        const int vd = static_cast<int>(h_.dn_v_dim());
        const int ch = 2 * kd + vd;
        const int vh = static_cast<int>(h_.dn_v_heads);
        const int split_blks = 2 * static_cast<int>(h_.dn_k_heads) + (vd + 127) / 128;
        for (uint32_t l = 0; l < h_.n_layer; ++l) {
            if (w_.layers()[l].is_qsa) {
                const uint32_t qi = qsa_idx_map_[l];
                const int64_t off = static_cast<int64_t>(slot_idx) * layout_.n_qsa + qi;
                const float* pk = pend_idx_k_.as<float>() + off * backend::BMAX * h_.idx_dim;
                kern::QsaIdxUpdateArgs ua{pk,
                                          w_.layers()[l].qsa.idx_k_norm.as<float>(),
                                          w_.rope_inv_freq(),
                                          sc_.step.as<kern::StepParams>(),
                                          s.live.idx_raw[qi],
                                          s.idx_pool[qi].as<float>(),
                                          static_cast<int>(h_.idx_dim),
                                          static_cast<int>(h_.idx_block),
                                          static_cast<int>(h_.rope_dims),
                                          w_.rope_mscale(),
                                          h_.rms_eps};
                kern::k_qsa_idx_update<<<1, kern::q4_qsa_idx_threads(static_cast<int>(h_.idx_dim)), 0, st>>>(ua);
                continue;
            }
            const uint32_t di = dn_idx_map_[l];
            const DevDeltaNet& dn = w_.layers()[l].dn;
            const int64_t off = static_cast<int64_t>(slot_idx) * layout_.n_dn + di;
            const float* pq = pend_dn_qkv_.as<float>() + off * backend::BMAX * ch;
            const float* pb = pend_dn_ba_.as<float>() + off * 2 * backend::BMAX * vh;
            const float* pa = pb + static_cast<int64_t>(backend::BMAX) * vh;
            kern::k_dn_conv_silu<<<(ch + 255) / 256, 256, 0, st>>>({pq, dn.conv1d.as<float>(), s.live.dn_conv[di],
                                                                    sc_.conv.as<float>(), ch,
                                                                    static_cast<int>(h_.dn_conv), m});
            kern::k_dn_split_l2norm<<<dim3(split_blks, m), 128, 0, st>>>(
                {sc_.conv.as<float>(), sc_.dn_q.as<float>(), sc_.dn_k.as<float>(), sc_.dn_v.as<float>(), kd, vd,
                 static_cast<int>(h_.dn_k_heads), static_cast<int>(h_.dn_head_dim), h_.rms_eps});
            kern::launch_deltanet_replay(
                {sc_.dn_q.as<float>(), sc_.dn_k.as<float>(), sc_.dn_v.as<float>(), sc_.dn_z.as<float>(), pb, pa,
                 dn.dt_bias.as<float>(), dn.a_log.as<float>(), dn.ssm_norm.as<float>(), s.live.dn_state[di],
                 sc_.dn_out.as<float>(), static_cast<int>(h_.dn_k_heads), vh, static_cast<int>(h_.dn_head_dim), m,
                 h_.rms_eps, true},
                st);
        }
    };
    if (use_graphs_ && m >= 1 && m < backend::BMAX) {
        const size_t idx = static_cast<size_t>(slot_idx) * (backend::BMAX - 1) + (m - 1);
        q4_launch_or_capture(graphs_replay_[idx], st, encode);
    } else {
        encode();
    }
}

void Q4Runner::commit(int m) {
    Q4SeqState& s = slots_[cur_slot_];
    if (m < 1 || m > s.pending_nb) throw std::logic_error("CUDA qwen4exp: commit outside 1..nb");
    const int64_t old_pos = s.pos;
    const int32_t tok0 = s.pending_tokens[0];
    if (m < s.pending_nb) {
        replay_recurrent(cur_slot_, m);
        fw_nb_[cur_slot_] = m;
    }
    for (int i = 0; i < m; ++i) s.tokens.push_back(s.pending_tokens[i]);
    s.pos += m;
    s.pending_nb = 0;
    if (mtp_) mtp_->on_target_commit(cur_slot_, old_pos, tok0);
}

void Q4Runner::reset() {
    clear_q4_seq(slots_[cur_slot_], stream_.get());
    fw_nb_[cur_slot_] = 0;
    if (mtp_) mtp_->on_reset(cur_slot_, stream_.get());
    stream_.sync();
}

void Q4Runner::recover() {
    (void)cudaGetLastError();
    if (offload_) offload_->sync_copies();
    for (auto& g : graphs_) g.reset();
    for (auto& g : graphs_pre_) g.reset();
    for (auto& g : graphs_sh_) g.reset();
    for (auto& g : graphs_hit_) g.reset();
    for (auto& g : graphs_replay_) g.reset();
    if (mtp_) mtp_->on_recover();
    reset();
}

void Q4Runner::save_state() {
    Q4SeqState& s = slots_[cur_slot_];
    if (s.pending_nb != 0) throw std::logic_error("CUDA qwen4exp: save_state with uncommitted pass");
    copy_q4_recurrent(s.live, s.saved, stream_.get());
    if (mtp_) mtp_->on_save(cur_slot_, stream_.get());
    stream_.sync();
    s.has_saved = true;
    s.snap_pos = s.pos;
    s.snap_tokens = s.tokens;
}

void Q4Runner::load_state() {
    Q4SeqState& s = slots_[cur_slot_];
    if (!s.has_saved) throw std::logic_error("CUDA qwen4exp: load_state without save_state");
    copy_q4_recurrent(s.saved, s.live, stream_.get());
    if (mtp_) mtp_->on_load(cur_slot_, s.snap_pos, stream_.get());
    stream_.sync();
    s.pos = s.snap_pos;
    s.tokens = s.snap_tokens;
    s.pending_nb = 0;
    fw_nb_[cur_slot_] = 0;
}

void Q4Runner::stash(backend::HostSnap& out) const { stash_q4_seq(slots_[cur_slot_], h_, layout_, out, stream_.get()); }

size_t Q4Runner::stash_bytes() const {
    const Q4SeqState& s = slots_[cur_slot_];
    if (!s.has_saved) return 0;
    return layout_.recurrent + static_cast<size_t>(s.snap_pos) * layout_.kv_row() +
           static_cast<size_t>(layout_.n_qsa) * backend::snap_pool_bytes(s.snap_pos, h_.idx_block, h_.idx_dim);
}

void Q4Runner::unstash(const backend::HostSnap& in) {
    unstash_q4_seq(slots_[cur_slot_], h_, layout_, in, max_ctx_, stream_.get());
    fw_nb_[cur_slot_] = 0;
    if (mtp_) {
        mtp_->on_unstash(cur_slot_, stream_.get());
        stream_.sync();
    }
}

bool Q4Runner::snap_fits(const backend::HostSnap& in) const { return snap_fits_q4_seq(h_, layout_, in, max_ctx_); }

void Q4Runner::use_slot(int s) {
    if (s < 0 || s >= seqs()) throw std::logic_error("CUDA qwen4exp: slot out of range");
    cur_slot_ = s;
}

void Q4Runner::invalidate_pass_window(int slot) { fw_nb_[slot] = 0; }

backend::MtpPick Q4Runner::mtp_fill(int32_t next) {
    if (!mtp_) throw std::runtime_error("CUDA qwen4exp: no MTP head");
    const Q4SeqState& s = slots_[cur_slot_];
    if (s.pending_nb != 0) throw std::runtime_error("CUDA qwen4exp: mtp_fill before commit");
    const size_t hcd = static_cast<size_t>(h_.n_hc) * h_.d;
    const float* th = trunk_h_.as<float>() + static_cast<int64_t>(cur_slot_) * backend::BMAX * hcd;
    const backend::PassWindow fw{fw_nb_[cur_slot_] > 0, fw_pos_[cur_slot_], fw_nb_[cur_slot_]};
    return mtp_->fill({cur_slot_, &s.tokens, s.pos, next, th, fw}, stream_.get());
}

backend::MtpPick Q4Runner::mtp_step(int32_t tok) {
    if (!mtp_) throw std::runtime_error("CUDA qwen4exp: no MTP head");
    if (slots_[cur_slot_].pending_nb != 0) throw std::runtime_error("CUDA qwen4exp: mtp_step before commit");
    return mtp_->step(cur_slot_, tok, stream_.get());
}

void Q4Runner::mtp_step_multi(const int* slots, const int32_t* toks, int k, backend::MtpPick* out) {
    if (!mtp_) throw std::runtime_error("CUDA qwen4exp: no MTP head");
    for (int i = 0; i < k; ++i) {
        if (slots[i] < 0 || slots[i] >= seqs()) throw std::logic_error("CUDA qwen4exp: invalid MTP slot");
        if (slots_[slots[i]].pending_nb != 0) throw std::runtime_error("CUDA qwen4exp: mtp_step_multi before commit");
    }
    mtp_->step_multi(slots, toks, k, out, stream_.get());
}

void Q4Runner::mtp_keep_logits(bool on) {
    if (mtp_) mtp_->keep_logits(on);
}

const float* Q4Runner::mtp_logits() const { return mtp_ ? mtp_->logits(cur_slot_) : nullptr; }

void Q4Runner::check_sync_timeout(cudaError_t err) {
    if (err == cudaSuccess) return;
    if (err == cudaErrorLaunchTimeout) {
        const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        if (watchdog_.record_timeout(now)) {
            std::fprintf(stderr, "CUDA qwen4exp: repeated timeout within 60 s; exiting with EXIT_GPU_STALLED\n");
            std::exit(backend::EXIT_GPU_STALLED);
        }
    }
    cuda_check(err, "q4 cudaStreamSynchronize");
}

void Q4Runner::run_slot(int slot_idx, const int32_t* tokens, int nb, float* host_logits, bool backup) {
    kern::upload_quant_tables();
    Q4SeqState& s = slots_[slot_idx];
    if (s.pos + nb > max_ctx_) throw std::runtime_error("CUDA qwen4exp: context length exceeded");
    for (int i = 0; i < nb; ++i) {
        if (tokens[i] < 0 || tokens[i] >= static_cast<int32_t>(h_.vocab)) {
            throw std::runtime_error("CUDA qwen4exp: token outside vocabulary");
        }
    }
    cudaStream_t st = stream_.get();
    if (backup && nb > 1) copy_q4_recurrent(s.live, s.backup, st);
    if (!w_.resident() && h_.ple_layer > 0) {
        collect_ple_rows(h_, s.tokens, tokens, nb, ple_rows_);
        prefetch_ple_rows(model_, ple_rows_);
    } else {
        ple_rows_.clear();
        fill_ple_host(model_, s.tokens, tokens, nb, h_ple_.as<float>());
        cuda_check(cudaMemcpyAsync(sc_.ple_emb.raw(), h_ple_.as<float>(),
                                   static_cast<size_t>(nb) * h_.d * sizeof(float), cudaMemcpyHostToDevice, st),
                   "q4 upload ple");
    }
    kern::StepParams sp{};
    for (int i = 0; i < nb; ++i) sp.tokens[i] = tokens[i];
    sp.pos = static_cast<int32_t>(s.pos);
    sp.nb = nb;
    cuda_check(cudaMemcpyAsync(sc_.step.raw(), &sp, sizeof(sp), cudaMemcpyHostToDevice, st), "q4 upload step");
    if (w_.resident()) {
        exec_resident(slot_idx, nb);
    } else {
        run_pass_offload(slot_idx, nb);
    }
    if (mtp_) {
        const size_t hcd = static_cast<size_t>(h_.n_hc) * h_.d;
        float* dst = trunk_h_.as<float>() + static_cast<int64_t>(slot_idx) * backend::BMAX * hcd;
        cuda_check(cudaMemcpyAsync(dst, sc_.R.raw(), static_cast<size_t>(nb) * hcd * sizeof(float),
                                   cudaMemcpyDeviceToDevice, st),
                   "q4 copy trunk_h");
        fw_pos_[slot_idx] = s.pos;
        fw_nb_[slot_idx] = nb;
    }
    if (host_logits) {
        cuda_check(cudaMemcpyAsync(host_logits, sc_.logits.raw(), static_cast<size_t>(nb) * h_.vocab * sizeof(float),
                                   cudaMemcpyDeviceToHost, st),
                   "q4 copy logits");
    }
    cuda_check(cudaMemcpyAsync(h_nan_.as<int>(), sc_.nan_rows.raw(), sizeof(int), cudaMemcpyDeviceToHost, st),
               "q4 copy nan");
    check_sync_timeout(cudaStreamSynchronize(st));
    nan_rows_ = *h_nan_.as<int>();
}

const float* Q4Runner::forward(const int* slots, const int* n, int k, const int32_t* tok, bool backup) {
    if (k < 1 || k > seqs()) throw std::logic_error("CUDA qwen4exp: invalid slot count");
    for (int i = 0; i < k; ++i) {
        if (slots[i] < 0 || slots[i] >= seqs()) throw std::logic_error("CUDA qwen4exp: slot out of range");
        if (slots_[slots[i]].pending_nb != 0) throw std::logic_error("CUDA qwen4exp: forward without commit");
        if (n[i] < 1 || n[i] > backend::BMAX) throw std::logic_error("CUDA qwen4exp: width outside 1..8");
    }
    size_t row = 0;
    for (int i = 0; i < k; ++i) {
        const int sidx = slots[i];
        Q4SeqState& s = slots_[sidx];
        run_slot(sidx, tok, n[i], h_logits_.as<float>() + row * h_.vocab, backup);
        s.pending_nb = n[i];
        for (int t = 0; t < n[i]; ++t) s.pending_tokens[t] = tok[t];
        tok += n[i];
        row += static_cast<size_t>(n[i]);
    }
    return h_logits_.as<float>();
}

void Q4MtpEngine::init_head(cudaStream_t st) {
    head_rb_ = w_.output().row_bytes;
    const char* vf = env::text("TONA_MTP_VOCAB");
    full_head_ = (vf && std::string_view(vf) == "full");
    if (full_head_) return;
    const int64_t dyn = std::max<int64_t>(0, env::integer("TONA_MTP_DYN", 8192));
    vocab_ = backend::MtpVocabMap(backend::mtp_vocab_list(h_.vocab, backend::MtpList::Wide, vf, "cuda"),
                                  static_cast<size_t>(dyn), h_.vocab);
    const size_t n_rows = vocab_.size();
    trunc_head_.alloc(n_rows * static_cast<size_t>(head_rb_));
    map_dev_.alloc(n_rows * sizeof(int32_t));
    cuda_check(cudaMemcpyAsync(map_dev_.raw(), vocab_.data(), n_rows * sizeof(int32_t), cudaMemcpyHostToDevice, st),
               "q4 mtp map");
    const int n_stat = static_cast<int>(vocab_.n_static());
    if (n_stat > 0) {
        kern::k_copy_head_rows<<<n_stat, 256, 0, st>>>(w_.output().ptr(), trunc_head_.as<uint8_t>(),
                                                       map_dev_.as<int32_t>(), 0, head_rb_, n_stat);
    }
    alloc_bytes_ += trunc_head_.bytes() + map_dev_.bytes();
}

void Q4MtpEngine::sync_vocab(Q4MtpSlot& s, const std::vector<int32_t>& tokens, int32_t next, cudaStream_t st) {
    if (full_head_) return;
    const size_t nstat = vocab_.n_static();
    const size_t dyn = vocab_.n_ctx();
    const auto [first, n] = vocab_.sync(tokens, next, s.trk.scan, [](size_t, int32_t, int32_t) {});
    for (size_t done = 0; done < n;) {
        const size_t beg = (first + done) % dyn;
        const size_t cnt = std::min(n - done, dyn - beg);
        cuda_check(cudaMemcpyAsync(map_dev_.as<int32_t>() + nstat + beg, vocab_.data() + nstat + beg,
                                   cnt * sizeof(int32_t), cudaMemcpyHostToDevice, st),
                   "q4 mtp map sync");
        kern::k_copy_head_rows<<<static_cast<int>(cnt), 256, 0, st>>>(
            w_.output().ptr(), trunc_head_.as<uint8_t>(), map_dev_.as<int32_t>(), static_cast<int64_t>(nstat + beg),
            head_rb_, static_cast<int>(cnt));
        done += cnt;
    }
    stats_.dyn_rows += static_cast<int64_t>(n);
}

void Q4MtpEngine::step_multi(const int* slots, const int32_t* toks, int k, backend::MtpPick* out, cudaStream_t st) {
    for (int i = 0; i < k; ++i) out[i] = step(slots[i], toks[i], st);
}

void Q4MtpEngine::finish_prefill_kv(int slot, int64_t end_pos, const float* d_last_h, cudaStream_t st) {
    Q4MtpSlot& sl = slots_[slot];
    cuda_check(cudaMemcpyAsync(sl.hlast.raw(), d_last_h, sl.hlast.bytes(), cudaMemcpyDeviceToDevice, st),
               "q4 mtp pf hlast");
    sl.trk.after_prefill(end_pos);
    sl.trk.nb = 0;
    stats_.passes += 1;
}

void Q4MtpEngine::on_target_commit(int slot, int64_t old_pos, int32_t tok0) {
    slots_[slot].trk.on_target_pass(old_pos, tok0);
}
void Q4MtpEngine::on_save(int slot, cudaStream_t st) {
    Q4MtpSlot& sl = slots_[slot];
    cuda_check(cudaMemcpyAsync(sl.hlast_saved.raw(), sl.hlast.raw(), sl.hlast.bytes(), cudaMemcpyDeviceToDevice, st),
               "q4 mtp save");
    cuda_check(
        cudaMemcpyAsync(sl.idx_raw_saved.raw(), sl.idx_raw.raw(), sl.idx_raw.bytes(), cudaMemcpyDeviceToDevice, st),
        "q4 mtp save idx_raw");
    sl.trk.on_save();
}
void Q4MtpEngine::on_load(int slot, int64_t snap_pos, cudaStream_t st) {
    Q4MtpSlot& sl = slots_[slot];
    cuda_check(cudaMemcpyAsync(sl.hlast.raw(), sl.hlast_saved.raw(), sl.hlast.bytes(), cudaMemcpyDeviceToDevice, st),
               "q4 mtp load");
    cuda_check(
        cudaMemcpyAsync(sl.idx_raw.raw(), sl.idx_raw_saved.raw(), sl.idx_raw.bytes(), cudaMemcpyDeviceToDevice, st),
        "q4 mtp load idx_raw");
    sl.trk.on_load(snap_pos);
}
void Q4MtpEngine::on_unstash(int slot, cudaStream_t st) {
    Q4MtpSlot& sl = slots_[slot];
    sl.idx_raw.zero(st), sl.idx_raw_saved.zero(st);
    sl.hlast.zero(st), sl.hlast_saved.zero(st), sl.hout.zero(st);
    sl.trk.on_unstash_reset();
}
void Q4MtpEngine::on_reset(int slot, cudaStream_t st) {
    Q4MtpSlot& sl = slots_[slot];
    sl.idx_raw.zero(st), sl.hlast.zero(st), sl.hout.zero(st);
    sl.trk.on_reset(), sl.trk.nb = 0;
}
void Q4MtpEngine::on_recover() {
    for (auto& g : step_graphs_) g.reset();
    for (auto& g : fill_graphs_) g.reset();
}
void Q4MtpEngine::keep_logits(bool on) {
    if (on && !h_mlog_.as<float>()) h_mlog_.alloc(static_cast<size_t>(slots_.size()) * h_.vocab * sizeof(float));
    keep_mlog_ = on && (h_mlog_.as<float>() != nullptr);
}
const float* Q4MtpEngine::logits(int slot) const {
    return keep_mlog_ ? (h_mlog_.as<float>() + static_cast<size_t>(slot) * h_.vocab) : nullptr;
}

}  // namespace tona::cuda
