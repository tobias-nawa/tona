// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// NhRunner constructor, CUDA Graph capture helpers, fast Mamba-2 rollback, and sequence lifecycle for nemotron_h_moe.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "backends/cuda/kernels/dequant_q8.h"
#include "backends/cuda/kernels/mamba2.h"
#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/kv_pieces.h"
#include "backends/cuda/models/nemotron_h/nh_runner.h"
#include "backends/cuda/vmm/pool_helpers.h"
#include "base/env.h"
#include "base/stall.h"

namespace tona::cuda {

namespace {

template <typename Fn>
void nh_launch_or_capture(CudaGraphExec& g, cudaStream_t st, Fn&& fn) {
    launch_or_capture_graph(g, st, std::forward<Fn>(fn), cudaStreamCaptureModeThreadLocal);
}

}  // namespace

// Last layer (exclusive) of graph part p: 2, 8, 32, then all. One graph of the whole pass (~1170 nodes) held the
// host ~1.2 ms in cudaGraphLaunch before the GPU started; small first parts let the GPU start after a few layers
// while the host launches the rest (research/measurements/2026-11-29-cuda-w20c-3090ti.md).
uint32_t NhRunner::part_end(int p) const {
    return p + 1 >= kGraphParts ? h_.n_layer : std::min<uint32_t>(h_.n_layer, 2u << (2 * p));
}

void NhRunner::exec_resident(int slot_idx, int nb) {
    if (!use_graphs_) {
        encode_pass_resident(slot_idx, nb, 0, h_.n_layer);
        return;
    }
    uint32_t l0 = 0;
    for (int p = 0; p < kGraphParts; ++p) {
        const uint32_t l1 = part_end(p);
        if (l1 <= l0 && p + 1 < kGraphParts) continue;
        CudaGraphExec& g = graphs_[(static_cast<size_t>(slot_idx) * backend::BMAX + (nb - 1)) * kGraphParts + p];
        nh_launch_or_capture(g, stream_.get(), [&] { encode_pass_resident(slot_idx, nb, l0, l1); });
        l0 = l1;
    }
}

void NhRunner::launch_norm_q8(const float* norm_w, int nb, cudaStream_t st) {
    const int d = static_cast<int>(h_.d);
    if (d >= 32 && (d % 32) == 0) {
        kern::launch_rmsnorm_q8({sc_.R.as<float>(), norm_w, sc_.xn.as<float>(), sc_.xq.as<int8_t>(),
                                 sc_.xmeta.as<kern::Q8Meta>(), d, h_.rms_eps},
                                nb, st);
        return;
    }
    kern::k_rmsnorm<<<nb, 256, 0, st>>>(sc_.R.as<float>(), norm_w, sc_.xn.as<float>(), d, h_.rms_eps);
}

void NhRunner::exec_block_pre(int slot_idx, uint32_t l, int nb) {
    auto fn = [&] {
        cudaStream_t st = stream_.get();
        const NhDevLayer& dl = w_.layers()[l];
        launch_norm_q8(dl.attn_norm.as<float>(), nb, st);
        if (dl.kind == BoltBlockKind::Mamba2) {
            encode_mamba(slot_idx, l, mamba_idx_map_[l], nb);
        } else if (dl.kind == BoltBlockKind::Attention) {
            encode_attn(slot_idx, l, attn_idx_map_[l], nb);
        } else {
            encode_moe_pre(l, nb);
        }
    };
    if (!use_graphs_) {
        fn();
        return;
    }
    const size_t idx = (static_cast<size_t>(slot_idx) * backend::BMAX + (nb - 1)) * h_.n_layer + l;
    nh_launch_or_capture(graphs_blk_[idx], stream_.get(), fn);
}

void NhRunner::exec_moe_sh(int moe_idx, uint32_t l, int nb) {
    if (!use_graphs_) {
        encode_moe_sh(l, nb, stream_.get());
        return;
    }
    const size_t nm = w_.moe_blocks().size();
    const size_t idx = static_cast<size_t>(nb - 1) * nm + static_cast<size_t>(moe_idx);
    nh_launch_or_capture(graphs_sh_[idx], stream_.get(), [&] { encode_moe_sh(l, nb, stream_.get()); });
}

void NhRunner::exec_moe_hit(int moe_idx, uint32_t l, int nb) {
    const int full_work = nb * static_cast<int>(w_.layers()[l].moe.n_used);
    const size_t nm = w_.moe_blocks().size();
    const size_t idx = static_cast<size_t>(nb - 1) * nm + static_cast<size_t>(moe_idx);
    nh_launch_or_capture(graphs_hit_[idx], stream_.get(), [&] {
        encode_moe_offload_gpu(l, nb, full_work);
        launch_moe_finish(l, nb, true, false);
    });
}

NhRunner::NhRunner(const DeviceInfo& dev, const NhWeights& w, const NemotronHMoeModel& m, int64_t max_ctx, int seqs,
                   const NhKvOptions& kv)
    : dev_(dev), w_(w), h_(m.hp()), layout_(compute_nh_seq_layout(h_, m.layers(), kv.int8)), max_ctx_(max_ctx) {
    layout_.kv_hot = kv.hot;
    nh_check_shapes(h_, w_.plan(), layout_);
    use_graphs_ = (env::integer("TONA_CUDA_GRAPH", 1) != 0);
    split_hits_ = (env::integer("TONA_CUDA_SPLIT_HITS", 1) != 0);
    lookahead_ = (env::integer("TONA_CUDA_LOOKAHEAD", 0) != 0);
    sh_fork_ = (env::integer("TONA_CUDA_SH_FORK", 1) != 0);
    sh_late_ = (env::integer("TONA_CUDA_SH_LATE", 1) != 0);
    lat_fork_ = (env::integer("TONA_CUDA_LAT_FORK", 1) != 0);
    router_fused_ = static_cast<int>(env::integer("TONA_CUDA_ROUTER_FUSED", 2));
    barrier_.alloc(std::max<size_t>(128, h_.n_layer) * sizeof(unsigned));
    cuda_check(cudaMemset(barrier_.raw(), 0, barrier_.bytes()), "nh barrier init");

    mamba_idx_map_.assign(h_.n_layer, 0);
    attn_idx_map_.assign(h_.n_layer, 0);
    uint32_t mi = 0, ai = 0;
    uint32_t max_nkv = 1;
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        if (m.layers()[l].kind == BoltBlockKind::Mamba2) {
            mamba_idx_map_[l] = mi++;
        } else if (m.layers()[l].kind == BoltBlockKind::Attention) {
            attn_idx_map_[l] = ai++;
            max_nkv = std::max(max_nkv, m.layers()[l].n_kv);
        }
    }

    sc_ = alloc_nh_scratch(h_,
                           {static_cast<int>(h_.n_expert_max), static_cast<int>(w_.plan().max_n_used),
                            static_cast<int>(w_.plan().max_expert_ff), static_cast<int>(max_nkv),
                            sizeof(kern::StepParams), sizeof(kern::Q8Meta)},
                           stream_.get());
    life_.init(seqs);
    slots_.resize(seqs);
    init_kv_pages();
    slots_[0] = make_nh_seq(h_, layout_, max_ctx_, stream_.get(), kv_pages_.get(), 0);

    if (w_.resident()) {
        graphs_.resize(static_cast<size_t>(seqs) * backend::BMAX * kGraphParts);
    } else {
        offload_ = std::make_unique<NhOffloadEngine>(w_, h_);
        graphs_blk_.resize(static_cast<size_t>(seqs) * backend::BMAX * h_.n_layer);
        graphs_sh_.resize(static_cast<size_t>(backend::BMAX) * w_.moe_blocks().size());
        graphs_hit_.resize(static_cast<size_t>(backend::BMAX) * w_.moe_blocks().size());
    }
    const Mamba2Dims md = h_.mamba2();
    if (layout_.n_mamba > 0) {
        pend_xbc_.alloc(static_cast<size_t>(seqs) * layout_.n_mamba * backend::BMAX * md.conv_dim() * sizeof(float));
        pend_dt_.alloc(static_cast<size_t>(seqs) * layout_.n_mamba * backend::BMAX * md.heads * sizeof(float));
    }
    h_logits_.alloc(static_cast<size_t>(seqs) * backend::BMAX * h_.vocab * sizeof(float));
    h_nan_.alloc(sizeof(int));
    *h_nan_.as<int>() = 0;

    alloc_bytes_ =
        sc_.total_bytes + (offload_ ? offload_->allocated_bytes() : 0) + pend_xbc_.bytes() + pend_dt_.bytes();
    life_.set_base_bytes(slot_bytes(0));
    stream_.sync();
}

void NhRunner::replay_recurrent(int slot_idx, int m) {
    cudaStream_t st = stream_.get();
    NhSeqState& s = slots_[slot_idx];
    copy_nh_recurrent(s.backup, s.live, st);
    const Mamba2Dims md = h_.mamba2();
    const int inner = static_cast<int>(md.inner);
    const int conv_dim = static_cast<int>(md.conv_dim());
    const int heads = static_cast<int>(md.heads);
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        if (w_.layers()[l].kind != BoltBlockKind::Mamba2) continue;
        const uint32_t mi = mamba_idx_map_[l];
        const NhDevMamba& sm = w_.layers()[l].ssm;
        const int64_t sl_off = static_cast<int64_t>(slot_idx) * layout_.n_mamba + mi;
        const float* px = pend_xbc_.as<float>() + sl_off * backend::BMAX * conv_dim;
        const float* pd = pend_dt_.as<float>() + sl_off * backend::BMAX * heads;
        kern::MambaConvArgs ca{px,
                               sm.conv1d.as<float>(),
                               sm.conv1d_bias.as<float>(),
                               s.live.conv[mi],
                               sc_.conv_out.as<float>(),
                               0,
                               conv_dim,
                               conv_dim,
                               static_cast<int>(md.conv),
                               m,
                               sm.in_scale};
        kern::k_mamba_conv_silu<<<(conv_dim + 255) / 256, 256, 0, st>>>(ca);
        kern::MambaScanArgs sa{sc_.conv_out.as<float>(),
                               pd,
                               sm.dt_bias.as<float>(),
                               sm.a.as<float>(),
                               sm.dskip.as<float>(),
                               s.live.ssm[mi],
                               nullptr,
                               inner,
                               heads,
                               static_cast<int>(h_.ssm_head_dim()),
                               static_cast<int>(md.state),
                               static_cast<int>(md.groups),
                               conv_dim,
                               heads,
                               0,
                               m,
                               sm.in_scale};
        kern::launch_mamba_scan(sa, false, st);
    }
}

void NhRunner::commit(int m) {
    NhSeqState& s = slots_[cur_slot_];
    if (m < 1 || m > s.pending_nb) throw std::logic_error("CUDA nemotron_h_moe: commit outside 1..nb");
    if (m < s.pending_nb) replay_recurrent(cur_slot_, m);
    for (int i = 0; i < m; ++i) s.tokens.push_back(s.pending_tokens[i]);
    s.pos += m;
    s.pending_nb = 0;
}

void NhRunner::reset() {
    clear_nh_seq(slots_[cur_slot_], stream_.get());
    try {
        if (shrink_nh_seq_kv(slots_[cur_slot_], layout_, max_ctx_)) invalidate_slot_graphs(cur_slot_);
    } catch (...) {
        invalidate_slot_graphs(cur_slot_);
        throw;
    }
    stream_.sync();
}

void NhRunner::recover() {
    (void)cudaGetLastError();
    if (offload_) offload_->sync_copies();
    for (auto& g : graphs_) g.reset();
    for (auto& g : graphs_blk_) g.reset();
    for (auto& g : graphs_sh_) g.reset();
    for (auto& g : graphs_hit_) g.reset();
    cuda_check(cudaDeviceSynchronize(), "nh recover sync");
    cuda_check(
        cudaMemset(barrier_.raw(), 0, barrier_.bytes()),
        "nh barrier reset");  // a pass cut off at a barrier leaves the counters off a multiple of the block count
    reset();
}

void NhRunner::save_state() {
    NhSeqState& s = slots_[cur_slot_];
    if (s.pending_nb != 0) throw std::logic_error("CUDA nemotron_h_moe: save_state with uncommitted pass");
    copy_nh_recurrent(s.live, s.saved, stream_.get());
    stream_.sync();
    s.has_saved = true;
    s.snap_pos = s.pos;
    s.snap_tokens = s.tokens;
}

void NhRunner::load_state() {
    NhSeqState& s = slots_[cur_slot_];
    if (!s.has_saved) throw std::logic_error("CUDA nemotron_h_moe: load_state without save_state");
    copy_nh_recurrent(s.saved, s.live, stream_.get());
    stream_.sync();
    s.pos = s.snap_pos;
    s.tokens = s.snap_tokens;
    s.pending_nb = 0;
}

void NhRunner::stash(backend::HostSnap& out) const { stash_nh_seq(slots_[cur_slot_], h_, layout_, out, stream_.get()); }

void NhRunner::stash_head(backend::HostSnap& out) const {
    stash_nh_seq_head(slots_[cur_slot_], h_, layout_, out, stream_.get());
}

std::vector<size_t> NhRunner::stash_plane_bytes() const { return kv_widths(layout_); }

const uint8_t* NhRunner::stash_kv_rows(size_t plane, size_t row0, size_t rows, uint8_t* scratch) const {
    kv_plane_read(nh_kv_planes(slots_[cur_slot_], layout_).at(plane), row0, rows, scratch, stream_.get());
    return scratch;
}

size_t NhRunner::stash_bytes() const {
    const NhSeqState& s = slots_[cur_slot_];
    if (!s.has_saved) return 0;
    return layout_.recurrent + static_cast<size_t>(s.snap_pos) * layout_.kv_row_bytes;
}

void NhRunner::unstash(const backend::HostSnap& in) {
    if (snap_fits(in)) ensure_kv_capacity(cur_slot_, in.pos);
    unstash_nh_seq(slots_[cur_slot_], h_, layout_, in, max_ctx_, stream_.get());
}

bool NhRunner::snap_fits(const backend::HostSnap& in) const { return snap_fits_nh_seq(h_, layout_, in, max_ctx_); }

void NhRunner::use_slot(int s) {
    if (s < 0 || s >= seqs()) throw std::logic_error("CUDA nemotron_h_moe: slot out of range");
    life_.ensure(s, [&](int k) { return alloc_slot_storage(k); });
    cur_slot_ = s;
}

// Three recurrent states and, when KV does not live on SlotPool pages, the hot-cell KV of one conversation
size_t NhRunner::slot_bytes(int s) const {
    const size_t kv =
        kv_pages_ ? 0 : static_cast<size_t>(std::min(slots_[s].kv_cap, slots_[s].kv_hot)) * layout_.kv_row_bytes;
    return 3 * layout_.recurrent + kv;
}

void NhRunner::invalidate_slot_graphs(int s) {
    for (size_t i = 0; i < static_cast<size_t>(backend::BMAX) * kGraphParts && !graphs_.empty(); ++i)
        graphs_[static_cast<size_t>(s) * backend::BMAX * kGraphParts + i].reset();
    for (size_t i = 0; i < static_cast<size_t>(backend::BMAX) * h_.n_layer && !graphs_blk_.empty(); ++i)
        graphs_blk_[static_cast<size_t>(s) * backend::BMAX * h_.n_layer + i].reset();
}

bool NhRunner::ensure_kv_capacity(int s, int64_t needed_pos) {
    try {
        if (!ensure_nh_seq_kv(slots_[s], layout_, needed_pos, max_ctx_, stream_.get())) return false;
    } catch (...) {
        invalidate_slot_graphs(s);
        throw;
    }
    invalidate_slot_graphs(s);
    return true;
}

bool NhRunner::kv_reserve(int64_t positions) {
    const int s = cur_slot_;
    const bool ok = backend::kv_try_reserve([&] { return positions <= slots_[s].kv_cap; },
                                            [&] { ensure_kv_capacity(s, positions); });
    if (!ok) (void)cudaGetLastError();  // the failed cudaMalloc must not surface in the next pass
    return ok;
}

bool NhRunner::kv_fits(int s, int64_t positions) const {
    if (s < 0 || s >= seqs()) return true;
    const bool cold = !life_.active(s);  // a parked chat that comes back needs its rows at once, not the first step
    const NhSeqState& st = slots_[s];
    const size_t non_kv = cold ? 3 * layout_.recurrent : 0;
    if (kv_pages_) {
        SlotPool* pool = w_.slot_pool_mut();
        if (!pool) return false;
        const int64_t new_cells =
            paged_kv_target_cells(cold ? 0 : st.kv_cap, layout_.kv_hot, max_ctx_, kv_step_init_env(), positions);
        if (!kv_pages_delta_fits(*pool, cold ? nullptr : st.kv_ranges, layout_.kv_k_cell, layout_.kv_v_cell, new_cells))
            return false;
        return backend::kv_bytes_fit(non_kv, [] { return device_free_vram(); });
    }
    const size_t k_cell = layout_.n_attn > 0 ? layout_.kv_k_cell[0] : 0;
    const size_t v_cell = layout_.n_attn > 0 ? layout_.kv_v_cell[0] : 0;
    const backend::KvGrowTerms t{cold ? 0 : st.kv_cap,
                                 layout_.kv_hot,
                                 max_ctx_,
                                 kv_step_init_env(),
                                 static_cast<int>(layout_.n_attn),
                                 k_cell,
                                 v_cell};
    const size_t need = backend::kv_grow_vram_bytes(t, positions) + non_kv;
    return backend::kv_bytes_fit(need, [] { return device_free_vram(); });
}

void NhRunner::init_kv_pages() {
    SlotPool* pool = w_.slot_pool_mut();
    if (pool == nullptr) return;
    kv_pages_ = std::make_unique<KvPages>(
        *pool, [this] { quiesce_for_pages(); },
        [this](size_t l, int n) {
            if (offload_) offload_->resize_cache(static_cast<int>(l), n);
        });
}

void NhRunner::quiesce_for_pages() {
    stream_.sync();
    side_stream_.sync();
    lat_stream_.sync();
    if (offload_) offload_->sync_copies();
}

size_t NhRunner::alloc_slot_storage(int s) {
    try {
        slots_[s] = make_nh_seq(h_, layout_, max_ctx_, stream_.get(), kv_pages_.get(), static_cast<size_t>(s));
        stream_.sync();
        return slot_bytes(s);
    } catch (...) {  // out of memory: nothing stays held by the half-made slot
        free_slot_storage(s);
        (void)cudaGetLastError();
        throw;
    }
}

void NhRunner::free_slot_storage(int s) {
    (void)cudaStreamSynchronize(stream_.get());  // non-throwing: safe when called from catch (...)
    invalidate_slot_graphs(s);
    release_nh_seq_kv(slots_[s]);
    slots_[s] = NhSeqState{};
}

bool NhRunner::any_pending_pass() const {
    for (const NhSeqState& s : slots_)
        if (s.pending_nb != 0) return true;
    return false;
}

bool NhRunner::deactivate_slot(int s) {
    if (!life_.release(s, any_pending_pass(), [&](int k) { free_slot_storage(k); })) return false;
    if (cur_slot_ == s) cur_slot_ = 0;
    return true;
}

void NhRunner::check_sync_timeout(cudaError_t err) {
    if (err == cudaSuccess) return;
    if (err == cudaErrorLaunchTimeout) {
        const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        if (watchdog_.record_timeout(now)) {
            std::fprintf(stderr, "CUDA nemotron_h_moe: repeated timeout within 60 s; exiting with EXIT_GPU_STALLED\n");
            std::exit(backend::EXIT_GPU_STALLED);
        }
    }
    cuda_check(err, "nh cudaStreamSynchronize");
}

void NhRunner::run_slot(int slot_idx, const int32_t* tokens, int nb, float* host_logits, bool backup) {
    NhSeqState& s = slots_[slot_idx];
    if (s.pos + nb > max_ctx_) throw std::runtime_error("CUDA nemotron_h_moe: context length exceeded");
    ensure_kv_capacity(slot_idx, s.pos + nb);
    for (int i = 0; i < nb; ++i) {
        if (tokens[i] < 0 || tokens[i] >= static_cast<int32_t>(h_.vocab)) {
            throw std::runtime_error("CUDA nemotron_h_moe: token outside vocabulary");
        }
    }
    cudaStream_t st = stream_.get();
    if (backup && nb > 1) copy_nh_recurrent(s.live, s.backup, st);
    kern::StepParams sp{};
    for (int i = 0; i < nb; ++i) sp.tokens[i] = tokens[i];
    sp.pos = static_cast<int32_t>(s.pos);
    sp.nb = nb;
    cuda_check(cudaMemcpyAsync(sc_.step.raw(), &sp, sizeof(sp), cudaMemcpyHostToDevice, st), "nh upload step");
    if (w_.resident()) {
        exec_resident(slot_idx, nb);
    } else {
        run_pass_offload(slot_idx, nb);
    }
    if (host_logits) {
        cuda_check(cudaMemcpyAsync(host_logits, sc_.logits.raw(), static_cast<size_t>(nb) * h_.vocab * sizeof(float),
                                   cudaMemcpyDeviceToHost, st),
                   "nh copy logits");
    }
    cuda_check(cudaMemcpyAsync(h_nan_.as<int>(), sc_.nan_rows.raw(), sizeof(int), cudaMemcpyDeviceToHost, st),
               "nh copy nan");
    check_sync_timeout(cudaStreamSynchronize(st));
    nan_rows_ = *h_nan_.as<int>();
}

const float* NhRunner::forward(const int* slots, const int* n, int k, const int32_t* tok, bool backup) {
    if (k < 1 || k > seqs()) throw std::logic_error("CUDA nemotron_h_moe: invalid slot count");
    for (int i = 0; i < k; ++i) {
        if (slots[i] < 0 || slots[i] >= seqs()) throw std::logic_error("CUDA nemotron_h_moe: slot out of range");
        if (!life_.active(slots[i])) throw std::logic_error("CUDA nemotron_h_moe: forward on a slot without storage");
        if (slots_[slots[i]].pending_nb != 0) throw std::logic_error("CUDA nemotron_h_moe: forward without commit");
        if (n[i] < 1 || n[i] > backend::BMAX) throw std::logic_error("CUDA nemotron_h_moe: width outside 1..8");
    }
    size_t row = 0;
    for (int i = 0; i < k; ++i) {
        const int sidx = slots[i];
        NhSeqState& s = slots_[sidx];
        run_slot(sidx, tok, n[i], h_logits_.as<float>() + row * h_.vocab, backup);
        s.pending_nb = n[i];
        for (int t = 0; t < n[i]; ++t) s.pending_tokens[t] = tok[t];
        tok += n[i];
        row += static_cast<size_t>(n[i]);
    }
    return h_logits_.as<float>();
}

}  // namespace tona::cuda
