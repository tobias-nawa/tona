// Sequence lifecycle, Runner constructor, checkpoint/stash, and MTP forwarding methods of Runner.
#include <stdexcept>

#include "backend/cuda/kernels/attn.h"
#include "backend/cuda/kernels/dequant_q8.h"
#include "backend/cuda/runner.h"
#include "backend/env.h"

namespace tona::cuda {

Runner::Runner(const DeviceInfo& dev, const Weights& w, const Qwen35MoeModel& m, int64_t max_ctx, int seqs,
               bool enable_mtp)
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
    fw_pos_.assign(seqs, 0);
    fw_nb_.assign(seqs, 0);
    if (enable_mtp && h_.n_mtp > 0) {
        mtp_ = std::make_unique<MtpEngine>(m, w_, sc_, MtpConfig{max_ctx_, seqs, use_graphs_}, stream_.get());
        trunk_h_.alloc(static_cast<size_t>(seqs) * backend::BMAX * h_.d * sizeof(float));
    }
    if (env::integer("TONA_CUDA_L2_PERSIST", 0) != 0 && !slots_.empty() && dev_.l2_persist_max > 0) {
        configure_l2_persist(stream_.get(), slots_[0].live.blob.raw(), slots_[0].live.blob.bytes(),
                             dev_.l2_persist_max);
    }
    alloc_bytes_ =
        sc_.total_bytes + (offload_ ? offload_->allocated_bytes() : 0) + (mtp_ ? mtp_->allocated_bytes() : 0) +
        trunk_h_.bytes() +
        static_cast<size_t>(seqs) * (3 * layout_.recurrent + static_cast<size_t>(max_ctx_) * layout_.kv_row());
    stream_.sync();
}

void Runner::commit(int m) {
    SeqState& s = slots_[cur_slot_];
    if (m < 1 || m > s.pending_nb) throw std::logic_error("CUDA backend: commit outside 1..nb");
    const int64_t old_pos = s.pos;
    const int32_t tok0 = s.pending_tokens[0];
    if (m < s.pending_nb) {
        copy_recurrent(s.backup, s.live, stream_.get());
        run_slot(cur_slot_, s.pending_tokens, m, nullptr, false);
    }
    for (int i = 0; i < m; ++i) s.tokens.push_back(s.pending_tokens[i]);
    s.pos += m;
    s.pending_nb = 0;
    if (mtp_) mtp_->on_target_commit(cur_slot_, old_pos, tok0);
}

void Runner::reset() {
    clear_seq(slots_[cur_slot_], stream_.get());
    fw_nb_[cur_slot_] = 0;
    if (mtp_) mtp_->on_reset(cur_slot_, stream_.get());
    stream_.sync();
}

void Runner::recover() {
    (void)cudaGetLastError();
    if (offload_) offload_->sync_copies();
    for (auto& g : graphs_) g.reset();
    for (auto& g : graphs_pre_) g.reset();
    for (auto& g : graphs_sh_) g.reset();
    for (auto& g : graphs_hit_) g.reset();
    if (mtp_) mtp_->on_recover();
    reset();
}

void Runner::save_state() {
    SeqState& s = slots_[cur_slot_];
    if (s.pending_nb != 0) throw std::logic_error("CUDA backend: save_state with uncommitted pass");
    copy_recurrent(s.live, s.saved, stream_.get());
    if (mtp_) mtp_->on_save(cur_slot_, stream_.get());
    stream_.sync();
    s.has_saved = true;
    s.snap_pos = s.pos;
    s.snap_tokens = s.tokens;
}

void Runner::load_state() {
    SeqState& s = slots_[cur_slot_];
    if (!s.has_saved) throw std::logic_error("CUDA backend: load_state without save_state");
    copy_recurrent(s.saved, s.live, stream_.get());
    if (mtp_) mtp_->on_load(cur_slot_, s.snap_pos, stream_.get());
    stream_.sync();
    s.pos = s.snap_pos;
    s.tokens = s.snap_tokens;
    s.pending_nb = 0;
    fw_nb_[cur_slot_] = 0;
}

void Runner::stash(backend::HostSnap& out) const { stash_seq(slots_[cur_slot_], layout_, out, stream_.get()); }

size_t Runner::stash_bytes() const {
    const SeqState& s = slots_[cur_slot_];
    if (!s.has_saved) return 0;
    return layout_.recurrent + static_cast<size_t>(s.snap_pos) * layout_.kv_row();
}

void Runner::unstash(const backend::HostSnap& in) {
    unstash_seq(slots_[cur_slot_], layout_, in, max_ctx_, stream_.get());
    if (mtp_) mtp_->on_unstash(cur_slot_, slots_[cur_slot_].snap_pos);
}

bool Runner::snap_fits(const backend::HostSnap& in) const { return snap_fits_seq(layout_, in, max_ctx_); }

void Runner::use_slot(int s) {
    if (s < 0 || s >= seqs()) throw std::logic_error("CUDA backend: slot index out of range");
    cur_slot_ = s;
}

void Runner::invalidate_pass_window(int slot) { fw_nb_[slot] = 0; }

backend::MtpPick Runner::mtp_fill(int32_t next) {
    if (!mtp_) throw std::runtime_error("CUDA backend: no MTP head");
    const SeqState& s = slots_[cur_slot_];
    if (s.pending_nb != 0) throw std::runtime_error("CUDA backend: mtp_fill before commit");
    const float* th = trunk_h_.as<float>() + static_cast<int64_t>(cur_slot_) * backend::BMAX * h_.d;
    const backend::PassWindow fw{fw_nb_[cur_slot_] > 0, fw_pos_[cur_slot_], fw_nb_[cur_slot_]};
    return mtp_->fill({cur_slot_, &s.tokens, s.pos, next, th, fw}, stream_.get());
}

backend::MtpPick Runner::mtp_step(int32_t tok) {
    if (!mtp_) throw std::runtime_error("CUDA backend: no MTP head");
    if (slots_[cur_slot_].pending_nb != 0) throw std::runtime_error("CUDA backend: mtp_step before commit");
    return mtp_->step(cur_slot_, tok, stream_.get());
}

void Runner::mtp_step_multi(const int* slots, const int32_t* toks, int k, backend::MtpPick* out) {
    if (!mtp_) throw std::runtime_error("CUDA backend: no MTP head");
    for (int i = 0; i < k; ++i) {
        if (slots[i] < 0 || slots[i] >= seqs()) throw std::logic_error("CUDA backend: invalid MTP slot");
        if (slots_[slots[i]].pending_nb != 0) throw std::runtime_error("CUDA backend: mtp_step_multi before commit");
    }
    mtp_->step_multi(slots, toks, k, out, stream_.get());
}

void Runner::mtp_keep_logits(bool on) {
    if (mtp_) mtp_->keep_logits(on);
}

const float* Runner::mtp_logits() const { return mtp_ ? mtp_->logits(cur_slot_) : nullptr; }

}  // namespace tona::cuda
