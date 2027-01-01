// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Per-sequence state allocation, save/load, and host stash/unstash for Kolibri 1.1 on CUDA.
#include "backends/cuda/models/kolibri1/state.h"

#include <algorithm>
#include <stdexcept>

#include "backends/cuda/kv/kv_pieces.h"
#include "backends/cuda/kv/kv_realloc.h"
#include "core/memory/snap_layout.h"

namespace tona::cuda::kolibri {

size_t KolibriSeqState::alloc(const Kolibri1Hparams& h, const KolibriSeqLayout& sl, int64_t ctx, cudaStream_t st) {
    max_ctx = ctx;
    state_live.alloc(sl.state_bytes);
    state_saved.alloc(sl.state_bytes);
    kv_cap = backend::kv_step_init(ctx, kv_step_init_env());
    kv_buf.alloc(static_cast<size_t>(kv_cap) * sl.kv_row_bytes);

    ring.assign(h.n_layer, nullptr);
    kv.assign(h.n_layer, nullptr);
    blk_sum.assign(h.n_layer, nullptr);
    raw_k0.assign(h.n_layer, nullptr);
    own_layers.clear();

    uint8_t* sp = state_live.as<uint8_t>();
    size_t s_off = 0;
    for (uint32_t l = 0; l < h.n_layer; ++l) {
        if (!h.is_window[l]) continue;
        ring[l] = reinterpret_cast<__half*>(sp + s_off);
        s_off += sl.ring_one;
    }
    for (uint32_t l = 0; l < h.n_layer; ++l) {
        if (h.is_window[l] || !h.owns_kv(l)) continue;
        own_layers.push_back(l);
        raw_k0[l] = reinterpret_cast<float*>(sp + s_off);
        s_off += sl.raw_one;
        blk_sum[l] = sp + s_off;
        s_off += sl.blk_sum_one;
    }
    for (uint32_t l = 0; l < h.n_layer; ++l) {
        if (h.is_window[l] || h.owns_kv(l)) continue;
        const uint32_t src = h.kv_source[l];
        blk_sum[l] = blk_sum[src];
        raw_k0[l] = raw_k0[src];
    }
    bind_kv(h, sl);
    reset(st);
    return state_live.bytes() + state_saved.bytes() + kv_buf.bytes();
}

// The pointer of each layer into kv_buf: the owning layers lie one after the other, kv_cap positions each; the layers
// that share a cache point at their source
void KolibriSeqState::bind_kv(const Kolibri1Hparams& h, const KolibriSeqLayout& sl) {
    uint8_t* kp = kv_buf.as<uint8_t>();
    const size_t kv_layer_bytes = static_cast<size_t>(kv_cap) * sl.kv_own_row;
    for (size_t i = 0; i < own_layers.size(); ++i) kv[own_layers[i]] = kp + i * kv_layer_bytes;
    for (uint32_t l = 0; l < h.n_layer; ++l) {
        if (h.is_window[l] || h.owns_kv(l)) continue;
        kv[l] = kv[h.kv_source[l]];
    }
}

bool KolibriSeqState::ensure_kv(const Kolibri1Hparams& h, const KolibriSeqLayout& sl, int64_t needed_pos,
                                cudaStream_t st) {
    if (needed_pos <= kv_cap || own_layers.empty()) return false;
    const int64_t new_cap = backend::kv_next_step(kv_cap, needed_pos, max_ctx, kv_step_init_env());
    if (new_cap <= kv_cap) return false;
    const int64_t live_pos = std::min(kv_cap, backend::live_kv_pos({pos, snap_pos, has_saved}));
    const size_t old_stride = static_cast<size_t>(kv_cap) * sl.kv_own_row;
    const size_t new_stride = static_cast<size_t>(new_cap) * sl.kv_own_row;
    DevBuf next(new_stride * own_layers.size());  // throws before anything changed
    for (size_t i = 0; i < own_layers.size(); ++i) {
        cuda_check(cudaMemcpyAsync(next.as<uint8_t>() + i * new_stride, kv_buf.as<uint8_t>() + i * old_stride,
                                   static_cast<size_t>(live_pos) * sl.kv_own_row, cudaMemcpyDeviceToDevice, st),
                   "kolibri grow kv");
    }
    cuda_check(cudaStreamSynchronize(st), "kolibri grow kv sync");
    kv_buf = std::move(next);
    kv_cap = new_cap;
    bind_kv(h, sl);
    return true;
}

// Only reset() may call this: it has cleared the saved point, the pass and the tokens, so no cell is live.
bool KolibriSeqState::shrink_kv(const Kolibri1Hparams& h, const KolibriSeqLayout& sl) {
    const int64_t init_cap = backend::kv_step_init(max_ctx, kv_step_init_env());
    if (own_layers.empty() || kv_cap == init_cap) return false;
    DevBuf next(static_cast<size_t>(init_cap) * sl.kv_row_bytes);  // throws before anything changed
    kv_buf = std::move(next);
    kv_cap = init_cap;
    bind_kv(h, sl);
    return true;
}

void KolibriSeqState::reset(cudaStream_t st) {
    state_live.zero(st);
    pos = 0;
    tokens.clear();
    pending.clear();
    has_saved = false;
    snap_pos = 0;
    snap_tokens.clear();
}

void KolibriSeqState::save_state(cudaStream_t st) {
    if (!pending.empty()) throw std::logic_error("CUDA kolibri1: save_state with uncommitted pass");
    cuda_check(cudaMemcpyAsync(state_saved.raw(), state_live.raw(), state_live.bytes(), cudaMemcpyDeviceToDevice, st),
               "kolibri save_state");
    snap_pos = pos;
    snap_tokens = tokens;
    has_saved = true;
}

void KolibriSeqState::load_state(cudaStream_t st) {
    if (!has_saved) throw std::runtime_error("CUDA kolibri1: load_state without save_state");
    cuda_check(cudaMemcpyAsync(state_live.raw(), state_saved.raw(), state_live.bytes(), cudaMemcpyDeviceToDevice, st),
               "kolibri load_state");
    pos = snap_pos;
    tokens = snap_tokens;
    pending.clear();
}

size_t KolibriSeqState::stash_bytes(const KolibriSeqLayout& sl) const {
    if (!has_saved) return 0;
    return state_saved.bytes() + static_cast<size_t>(snap_pos) * sl.kv_row_bytes;
}

// One plane per KV-owning layer: its cells of positions [0, max_ctx) in the buffer, one NVFP4 row of K and V each
std::vector<KvPlane> KolibriSeqState::kv_planes(const KolibriSeqLayout& sl) const {
    const size_t stride = static_cast<size_t>(kv_cap) * sl.kv_own_row;
    std::vector<KvPlane> v;
    for (size_t i = 0; i < own_layers.size(); ++i)
        v.push_back({kv_buf.as<uint8_t>() + i * stride, nullptr, sl.kv_own_row, SIZE_MAX});
    return v;
}

void KolibriSeqState::stash_head(backend::HostSnap& out, cudaStream_t st) const {
    if (!has_saved) throw std::runtime_error("CUDA kolibri1: stash without save_state");
    out.pos = snap_pos;
    out.tokens = snap_tokens;
    out.state.resize(state_saved.bytes());
    out.kv.clear();
    out.pool.clear();
    out.dring.clear();
    cuda_check(cudaMemcpyAsync(out.state.data(), state_saved.raw(), state_saved.bytes(), cudaMemcpyDeviceToHost, st),
               "kolibri stash state");
    cuda_check(cudaStreamSynchronize(st), "kolibri stash sync");
}

void KolibriSeqState::stash(const KolibriSeqLayout& sl, backend::HostSnap& out, cudaStream_t st) const {
    stash_head(out, st);
    out.kv.resize(static_cast<size_t>(snap_pos) * sl.kv_row_bytes);
    kv_planes_read(kv_planes(sl), static_cast<size_t>(snap_pos), out.kv.data(), st);
}

bool KolibriSeqState::snap_fits(const KolibriSeqLayout& sl, const backend::HostSnap& in) const {
    if (!backend::snap_pos_ok(in, max_ctx)) return false;
    if (in.state.size() != state_saved.bytes()) return false;
    const size_t kv_total = static_cast<size_t>(in.pos) * sl.kv_row_bytes;
    return backend::snap_kv_pool_ok(in, kv_total, 0) && in.dring.empty();
}

void KolibriSeqState::unstash(const KolibriSeqLayout& sl, const backend::HostSnap& in, cudaStream_t st) {
    if (!snap_fits(sl, in)) throw std::runtime_error("CUDA kolibri1: unstash snapshot does not match slot");
    cuda_check(cudaMemcpyAsync(state_saved.raw(), in.state.data(), in.state.size(), cudaMemcpyHostToDevice, st),
               "kolibri unstash state");
    kv_planes_write(kv_planes(sl), static_cast<size_t>(in.pos), in.kv_data(), st, in.kv_view != nullptr);
    snap_pos = in.pos;
    snap_tokens = in.tokens;
    has_saved = true;
    load_state(st);
}

}  // namespace tona::cuda::kolibri
