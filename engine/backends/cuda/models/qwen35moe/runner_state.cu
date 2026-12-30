// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Sequence lifecycle, Runner constructor, checkpoint/stash, and MTP forwarding methods of Runner.
#include <stdexcept>

#include "backends/cuda/attn_calib.h"
#include "backends/cuda/kernels/attn.h"
#include "backends/cuda/kernels/deltanet.h"
#include "backends/cuda/kernels/dequant_q8.h"
#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/kv_layout_widths.h"
#include "backends/cuda/kv_pieces.h"
#include "backends/cuda/models/qwen35moe/runner.h"
#include "backends/cuda/q35_shape_check.h"
#include "backends/cuda/vmm/pool_helpers.h"
#include "base/env.h"

namespace tona::cuda {

Runner::Runner(const DeviceInfo& dev, const Weights& w, const Qwen35MoeModel& m, const RunnerLimits& lim)
    : dev_(dev), w_(w), h_(m.hp()), layout_(compute_seq_layout(h_, lim.kv_int8)), max_ctx_(lim.max_ctx) {
    const int seqs = lim.seqs;
    const bool enable_mtp = lim.enable_mtp;
    layout_.kv_hot = lim.kv_hot;
    q35_check_shapes(h_);
    kern::upload_quant_tables();
    use_graphs_ = (env::integer("TONA_CUDA_GRAPH", 1) != 0);
    split_hits_ = (env::integer("TONA_CUDA_SPLIT_HITS", 1) != 0);
    lookahead_ = (env::integer("TONA_CUDA_LOOKAHEAD", 0) != 0);
    sh_fork_ = (env::integer("TONA_CUDA_SH_FORK", 1) != 0);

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

    calibrate_dense_splits(h_.n_head, h_.n_head_kv, h_.head_dim);  // before the scratch is sized for the count
    sc_ = alloc_scratch(h_, kern::attn_splits(), sizeof(kern::StepParams), sizeof(kern::Q8Meta), stream_.get());
    slots_.reserve(seqs);
    life_.init(seqs);
    slots_.resize(seqs);
    if (SlotPool* pool = w_.slot_pool_mut()) {
        kv_pages_ = std::make_unique<KvPages>(
            *pool, [this] { quiesce_for_pages(); },
            [this](size_t l, int n) {
                if (offload_) offload_->resize_cache(static_cast<uint32_t>(l), n);
            });
    }
    slots_[0] = make_seq(h_, layout_, max_ctx_, stream_.get(), kv_pages_.get(), 0);
    if (w_.resident()) {
        graphs_.resize(static_cast<size_t>(seqs) * backend::BMAX);
    } else {
        offload_ = std::make_unique<OffloadEngine>(w_, h_);
        graphs_pre_.resize(static_cast<size_t>(seqs) * backend::BMAX * h_.n_layer);
        graphs_sh_.resize(static_cast<size_t>(backend::BMAX) * h_.n_layer);
        graphs_hit_.resize(static_cast<size_t>(backend::BMAX) * h_.n_layer);
    }
    if (layout_.n_dn > 0) {
        const size_t kd = static_cast<size_t>(h_.dn_k_heads) * h_.dn_head_dim;
        const size_t vd = static_cast<size_t>(h_.dn_v_heads) * h_.dn_head_dim;
        const size_t ch = 2 * kd + vd;
        const size_t n_slots_dn = static_cast<size_t>(seqs) * layout_.n_dn;
        pend_dn_qkv_.alloc(n_slots_dn * backend::BMAX * ch * sizeof(float));
        pend_dn_ba_.alloc(n_slots_dn * 2 * backend::BMAX * h_.dn_v_heads * sizeof(float));
        graphs_replay_.resize(static_cast<size_t>(seqs) * (backend::BMAX - 1));
    }
    h_logits_.alloc(static_cast<size_t>(seqs) * backend::BMAX * h_.vocab * sizeof(float));
    h_nan_.alloc(sizeof(int));
    *h_nan_.as<int>() = 0;
    fw_pos_.assign(seqs, 0);
    fw_nb_.assign(seqs, 0);
    if (enable_mtp && h_.n_mtp > 0) {
        mtp_ = std::make_unique<MtpEngine>(m, w_, sc_, MtpConfig{max_ctx_, seqs, use_graphs_, layout_.kv_row8 > 0},
                                           stream_.get());
        trunk_h_.alloc(static_cast<size_t>(seqs) * backend::BMAX * h_.d * sizeof(float));
    }
    alloc_bytes_ = sc_.total_bytes + pend_dn_qkv_.bytes() + pend_dn_ba_.bytes() +
                   (offload_ ? offload_->allocated_bytes() : 0) + trunk_h_.bytes();
    life_.set_base_bytes(3 * layout_.recurrent + slot_kv_bytes(0) + (mtp_ ? mtp_->allocated_bytes() : 0));
    stream_.sync();
}

void Runner::replay_deltanet(int slot_idx, int m) {
    if (layout_.n_dn == 0 || m <= 0) return;
    cudaStream_t st = stream_.get();
    SeqState& s = slots_[slot_idx];
    copy_recurrent(s.backup, s.live, st);
    const int kd = static_cast<int>(h_.dn_k_heads * h_.dn_head_dim);
    const int vd = static_cast<int>(h_.dn_v_heads * h_.dn_head_dim);
    const int ch = 2 * kd + vd;
    const int vh = static_cast<int>(h_.dn_v_heads);
    const int split_blks = 2 * static_cast<int>(h_.dn_k_heads) + (vd + 127) / 128;
    auto encode = [&] {
        for (uint32_t l = 0; l < h_.n_layer; ++l) {
            if (w_.layers()[l].kind != Qwen35LayerKind::DeltaNet) continue;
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
                 h_.rms_eps},
                st);
        }
    };
    if (!use_graphs_ || m >= backend::BMAX) {
        encode();
        return;
    }
    CudaGraphExec& g = graphs_replay_[static_cast<size_t>(slot_idx) * (backend::BMAX - 1) + (m - 1)];
    launch_or_capture_graph(g, st, encode);
}

void Runner::commit(int m) {
    SeqState& s = slots_[cur_slot_];
    if (m < 1 || m > s.pending_nb) throw std::logic_error("CUDA backend: commit outside 1..nb");
    const int64_t old_pos = s.pos;
    const int32_t tok0 = s.pending_tokens[0];
    if (m < s.pending_nb) {
        replay_deltanet(cur_slot_, m);
        fw_nb_[cur_slot_] = m;
    }
    for (int i = 0; i < m; ++i) s.tokens.push_back(s.pending_tokens[i]);
    s.pos += m;
    s.pending_nb = 0;
    if (mtp_) mtp_->on_target_commit(cur_slot_, old_pos, tok0);
}

void Runner::invalidate_slot_graphs(int slot_idx) {
    const size_t base = static_cast<size_t>(slot_idx) * backend::BMAX;
    if (!graphs_.empty()) {
        for (size_t i = 0; i < backend::BMAX; ++i) graphs_[base + i].reset();
    }
    if (!graphs_pre_.empty()) {
        const size_t pre_base = base * h_.n_layer;
        for (size_t i = 0; i < static_cast<size_t>(backend::BMAX) * h_.n_layer; ++i) graphs_pre_[pre_base + i].reset();
    }
}

bool Runner::ensure_kv_capacity(int slot_idx, int64_t needed_pos) {
    try {
        if (!ensure_seq_kv(slots_[slot_idx], layout_, needed_pos, max_ctx_, stream_.get())) return false;
    } catch (...) {
        invalidate_slot_graphs(slot_idx);
        throw;
    }
    invalidate_slot_graphs(slot_idx);
    return true;
}

bool Runner::kv_reserve(int64_t positions) {
    const int s = cur_slot_;
    const bool ok = backend::kv_try_reserve(
        [&] { return positions <= slots_[s].kv_cap && (!mtp_ || positions <= mtp_->slot_kv_cap(s)); },
        [&] {
            ensure_kv_capacity(s, positions);
            if (mtp_) mtp_->ensure_kv(s, positions, stream_.get());
        });
    if (!ok) (void)cudaGetLastError();  // the failed cudaMalloc must not surface in the next pass
    return ok;
}

bool Runner::kv_fits(int s, int64_t positions) const {
    if (s < 0 || s >= seqs()) return true;
    const bool cold = !life_.active(s);  // a parked chat that comes back needs its rows at once, not the first step
    const SeqState& st = slots_[s];
    const size_t non_kv = (cold ? 3 * layout_.recurrent : 0) + (mtp_ ? mtp_->kv_fits_bytes(s, positions) : 0);
    if (kv_pages_) {
        SlotPool* pool = w_.slot_pool_mut();
        if (!pool) return false;
        const int64_t new_cells =
            paged_kv_target_cells(cold ? 0 : st.kv_cap, layout_.kv_hot, max_ctx_, kv_step_init_env(), positions);
        const std::vector<size_t> k_cells(layout_.n_attn, layout_.kv_k_one());
        const std::vector<size_t> v_cells(layout_.n_attn, layout_.kv_v_one());
        if (!kv_pages_delta_fits(*pool, cold ? nullptr : st.kv_ranges, k_cells, v_cells, new_cells)) return false;
        return backend::kv_bytes_fit(non_kv, [] { return device_free_vram(); });
    }
    const backend::KvGrowTerms t{
        cold ? 0 : st.kv_cap, layout_.kv_hot,    max_ctx_, kv_step_init_env(), static_cast<int>(layout_.n_attn),
        layout_.kv_k_one(),   layout_.kv_v_one()};
    const size_t need = backend::kv_grow_vram_bytes(t, positions) + non_kv;
    return backend::kv_bytes_fit(need, [] { return device_free_vram(); });
}

void Runner::reset() {
    clear_seq(slots_[cur_slot_], stream_.get());
    try {
        if (shrink_seq_kv(slots_[cur_slot_], layout_, max_ctx_, stream_.get())) invalidate_slot_graphs(cur_slot_);
    } catch (...) {
        invalidate_slot_graphs(cur_slot_);
        throw;
    }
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
    for (auto& g : graphs_replay_) g.reset();
    if (mtp_) mtp_->on_recover();
    reset();
}

void Runner::save_state() {
    SeqState& s = slots_[cur_slot_];
    if (s.pending_nb != 0) throw std::logic_error("CUDA backend: save_state with uncommitted pass");
    if (mtp_) mtp_->ensure_kv(cur_slot_, s.pos, stream_.get());
    copy_recurrent(s.live, s.saved, stream_.get());
    if (mtp_) mtp_->on_save(cur_slot_, stream_.get());
    stream_.sync();
    s.has_saved = true;
    s.snap_pos = s.pos;
    s.snap_tokens = s.tokens;
    s.snap_rope_delta = s.rope_delta;
    s.snap_has_image = s.has_image;
}

void Runner::load_state() {
    SeqState& s = slots_[cur_slot_];
    if (!s.has_saved) throw std::logic_error("CUDA backend: load_state without save_state");
    copy_recurrent(s.saved, s.live, stream_.get());
    if (mtp_) mtp_->on_load(cur_slot_, s.snap_pos, stream_.get());
    stream_.sync();
    s.pos = s.snap_pos;
    s.tokens = s.snap_tokens;
    s.rope_delta = s.snap_rope_delta;
    s.has_image = s.snap_has_image;
    s.pending_nb = 0;
    fw_nb_[cur_slot_] = 0;
}

// The trunk's planes, then the K and V of the head: the order of stash_plane_bytes()
std::vector<KvPlane> Runner::stash_planes(int64_t rows) const {
    std::vector<KvPlane> planes = seq_kv_planes(slots_[cur_slot_], layout_);
    if (mtp_) {
        const std::vector<KvPlane> head = mtp_->stash_planes(cur_slot_, rows);
        planes.insert(planes.end(), head.begin(), head.end());
    }
    return planes;
}

// The saved h and the tracker's integers behind the recurrent state
void Runner::stash_head_part(backend::HostSnap& out) const {
    const backend::HeadStashShape head = head_shape();
    if (!head.present()) return;
    out.state.resize(layout_.recurrent + head.fixed());
    mtp_->stash_saved(cur_slot_, out.state.data() + layout_.recurrent, stream_.get());
    cuda_check(cudaStreamSynchronize(stream_.get()), "stash head state sync");
}

void Runner::stash(backend::HostSnap& out) const {
    const SeqState& s = slots_[cur_slot_];
    stash_seq_head(s, layout_, out, stream_.get());
    stash_head_part(out);
    out.kv.resize(static_cast<size_t>(s.snap_pos) * (layout_.kv_row() + head_shape().row()));
    kv_planes_read(stash_planes(s.snap_pos), static_cast<size_t>(s.snap_pos), out.kv.data(), stream_.get());
    if (mtp_)
        backend::zero_unwritten_head_rows(out.kv.data(), static_cast<size_t>(s.snap_pos), layout_.kv_row(),
                                          head_shape(), mtp_->saved_valid(cur_slot_));
}

void Runner::stash_head(backend::HostSnap& out) const {
    stash_seq_head(slots_[cur_slot_], layout_, out, stream_.get());
    stash_head_part(out);
}

std::vector<size_t> Runner::stash_plane_bytes() const {
    return backend::planes_with_head(kv_widths(layout_), head_shape());
}

const uint8_t* Runner::stash_kv_rows(size_t plane, size_t row0, size_t rows, uint8_t* scratch) const {
    kv_plane_read(stash_planes(slots_[cur_slot_].snap_pos).at(plane), row0, rows, scratch, stream_.get());
    if (mtp_ && plane >= kv_widths(layout_).size())  // a plane of the head
        backend::zero_unwritten_rows(scratch, row0, rows, stash_plane_bytes().at(plane), mtp_->saved_valid(cur_slot_));
    return scratch;
}

size_t Runner::stash_bytes() const {
    const SeqState& s = slots_[cur_slot_];
    if (!s.has_saved) return 0;
    return backend::stash_bytes_with(layout_.recurrent, static_cast<size_t>(s.snap_pos), layout_.kv_row(), 0,
                                     head_shape());
}

void Runner::unstash(const backend::HostSnap& in) {
    const bool fits = snap_fits(in);
    if (fits) {
        ensure_kv_capacity(cur_slot_, in.pos);
        if (mtp_) mtp_->ensure_kv(cur_slot_, in.pos, stream_.get());
    }
    unstash_seq(slots_[cur_slot_], layout_, in, {max_ctx_, head_shape()}, stream_.get());
    fw_nb_[cur_slot_] = 0;
    if (!mtp_) return;
    const bool with_head =
        backend::classify_snapshot(in.state.size(), in.kv_size(), static_cast<size_t>(in.pos), layout_.recurrent,
                                   layout_.kv_row(), head_shape()) == backend::HeadIn::kHead;
    if (with_head) {
        const std::vector<KvPlane> head = mtp_->stash_planes(cur_slot_, in.pos);
        kv_planes_write(head, static_cast<size_t>(in.pos),
                        in.kv_data() + static_cast<size_t>(in.pos) * layout_.kv_row(), stream_.get(),
                        in.kv_view != nullptr);
        mtp_->unstash_saved(cur_slot_, in.state.data() + layout_.recurrent, in.pos, stream_.get());
    } else {
        mtp_->on_unstash(cur_slot_, stream_.get());
    }
    stream_.sync();
}

bool Runner::snap_fits(const backend::HostSnap& in) const {
    return snap_fits_seq(layout_, in, {max_ctx_, head_shape()});
}

void Runner::use_slot(int s) {
    if (s < 0 || s >= seqs()) throw std::logic_error("CUDA backend: slot index out of range");
    life_.ensure(s, [&](int k) { return alloc_slot_storage(k); });
    cur_slot_ = s;
}

// The recurrent states, the KV of the first step and the MTP head of slot s: what one more conversation costs
size_t Runner::alloc_slot_storage(int s) {
    try {
        slots_[s] = make_seq(h_, layout_, max_ctx_, stream_.get(), kv_pages_.get(), static_cast<size_t>(s));
        size_t bytes = 3 * layout_.recurrent + slot_kv_bytes(s);
        if (mtp_) bytes += mtp_->alloc_slot(s, stream_.get());
        stream_.sync();
        return bytes;
    } catch (...) {  // out of memory: nothing stays held by the half-made slot
        free_slot_storage(s);
        (void)cudaGetLastError();
        throw;
    }
}

void Runner::free_slot_storage(int s) {
    (void)cudaStreamSynchronize(stream_.get());  // non-throwing: safe when called from catch (...)
    invalidate_slot_graphs(s);
    for (int m = 0; m < backend::BMAX - 1 && !graphs_replay_.empty(); ++m)
        graphs_replay_[static_cast<size_t>(s) * (backend::BMAX - 1) + m].reset();
    if (mtp_) mtp_->free_slot(s);
    release_seq_kv(slots_[s]);
    slots_[s] = SeqState{};
    fw_nb_[s] = 0;
}

void Runner::require_ready_slot(int s) const {
    if (!life_.active(s)) throw std::logic_error("CUDA backend: forward on a slot without storage");
    if (slots_[s].pending_nb != 0) throw std::logic_error("CUDA backend: forward without commit");
}

bool Runner::any_pending_pass() const {
    for (const SeqState& s : slots_)
        if (s.pending_nb != 0) return true;
    return false;
}

bool Runner::deactivate_slot(int s) {
    if (!life_.release(s, any_pending_pass(), [&](int k) { free_slot_storage(k); })) return false;
    if (cur_slot_ == s) cur_slot_ = 0;
    return true;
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

namespace tona::cuda {

// Pages move only with every kernel and copy finished: the compute stream, the side stream and the copy stream
void Runner::quiesce_for_pages() {
    stream_.sync();
    side_stream_.sync();
    if (offload_) offload_->sync_copies();
}

}  // namespace tona::cuda
