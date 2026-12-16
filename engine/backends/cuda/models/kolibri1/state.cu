// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Per-sequence state allocation, save/load, and host stash/unstash for Kolibri 1.1 on CUDA.
#include <stdexcept>

#include "backends/cuda/models/kolibri1/state.h"
#include "core/memory/snap_layout.h"

namespace tona::cuda::kolibri {

size_t KolibriSeqState::alloc(const Kolibri1Hparams& h, const KolibriSeqLayout& sl, int64_t ctx, cudaStream_t st) {
    max_ctx = ctx;
    state_live.alloc(sl.state_bytes);
    state_saved.alloc(sl.state_bytes);
    kv_buf.alloc(sl.kv_total_bytes);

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
    uint8_t* kp = kv_buf.as<uint8_t>();
    const size_t kv_layer_bytes = static_cast<size_t>(ctx) * sl.kv_own_row;
    size_t k_off = 0;
    for (uint32_t l = 0; l < h.n_layer; ++l) {
        if (h.is_window[l] || !h.owns_kv(l)) continue;
        own_layers.push_back(l);
        raw_k0[l] = reinterpret_cast<float*>(sp + s_off);
        s_off += sl.raw_one;
        blk_sum[l] = sp + s_off;
        s_off += sl.blk_sum_one;
        kv[l] = kp + k_off;
        k_off += kv_layer_bytes;
    }
    for (uint32_t l = 0; l < h.n_layer; ++l) {
        if (h.is_window[l] || h.owns_kv(l)) continue;
        const uint32_t src = h.kv_source[l];
        kv[l] = kv[src];
        blk_sum[l] = blk_sum[src];
        raw_k0[l] = raw_k0[src];
    }
    reset(st);
    return state_live.bytes() + state_saved.bytes() + kv_buf.bytes();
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

void KolibriSeqState::stash(const KolibriSeqLayout& sl, backend::HostSnap& out, cudaStream_t st) const {
    if (!has_saved) throw std::runtime_error("CUDA kolibri1: stash without save_state");
    out.pos = snap_pos;
    out.tokens = snap_tokens;
    out.state.resize(state_saved.bytes());
    out.kv.resize(static_cast<size_t>(snap_pos) * sl.kv_row_bytes);
    out.pool.clear();
    out.dring.clear();
    cuda_check(cudaMemcpyAsync(out.state.data(), state_saved.raw(), state_saved.bytes(), cudaMemcpyDeviceToHost, st),
               "kolibri stash state");
    const size_t per_layer = static_cast<size_t>(snap_pos) * sl.kv_own_row;
    const size_t kv_layer_stride = static_cast<size_t>(max_ctx) * sl.kv_own_row;
    const uint8_t* kp = kv_buf.as<uint8_t>();
    for (size_t i = 0; i < own_layers.size(); ++i) {
        if (per_layer == 0) break;
        cuda_check(cudaMemcpyAsync(out.kv.data() + i * per_layer, kp + i * kv_layer_stride, per_layer,
                                   cudaMemcpyDeviceToHost, st),
                   "kolibri stash kv");
    }
    cuda_check(cudaStreamSynchronize(st), "kolibri stash sync");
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
    const size_t per_layer = static_cast<size_t>(in.pos) * sl.kv_own_row;
    const size_t kv_layer_stride = static_cast<size_t>(max_ctx) * sl.kv_own_row;
    uint8_t* kp = kv_buf.as<uint8_t>();
    for (size_t i = 0; i < own_layers.size(); ++i) {
        if (per_layer == 0) break;
        cuda_check(cudaMemcpyAsync(kp + i * kv_layer_stride, in.kv.data() + i * per_layer, per_layer,
                                   cudaMemcpyHostToDevice, st),
                   "kolibri unstash kv");
    }
    snap_pos = in.pos;
    snap_tokens = in.tokens;
    has_saved = true;
    load_state(st);
}

}  // namespace tona::cuda::kolibri
