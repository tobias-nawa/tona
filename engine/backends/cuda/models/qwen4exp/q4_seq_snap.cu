// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Stash and restore of a Qwen4Exp sequence: recurrent state, the KV cells of the QSA layers (VRAM part and pinned host
// part, one snapshot layout) and the indexer pools.
#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "backends/cuda/models/qwen4exp/q4_seq.h"
#include "core/memory/snap_layout.h"

namespace tona::cuda {

void stash_q4_seq(const Q4SeqState& s, const Hparams& h, const Q4SeqLayout& l, backend::HostSnap& out,
                  cudaStream_t st) {
    if (!s.has_saved) throw std::runtime_error("CUDA q4 stash: no save_state() active");
    out.pos = s.snap_pos;
    out.tokens = s.snap_tokens;
    out.commit = 0;
    out.parity = 0;
    out.dring.clear();
    out.state.resize(l.recurrent);
    if (l.recurrent > 0) {
        cuda_check(cudaMemcpyAsync(out.state.data(), s.saved.blob.raw(), l.recurrent, cudaMemcpyDeviceToHost, st),
                   "q4 stash state");
    }
    // One layer in the snapshot: the K plane, then the V plane (int8 rows: K holds the whole row, V is empty)
    const size_t cells = static_cast<size_t>(s.snap_pos);
    const size_t hot_cells = static_cast<size_t>(std::min(s.snap_pos, s.kv_hot));
    const size_t k_one = cells * l.kv_k_one(), v_one = cells * l.kv_v_one(), layer = k_one + v_one;
    const size_t k_hot = hot_cells * l.kv_k_one(), v_hot = hot_cells * l.kv_v_one();
    out.kv.resize(static_cast<size_t>(l.n_qsa) * layer);
    uint8_t* kv_dst = out.kv.data();
    const size_t pool_one = backend::snap_pool_bytes(s.snap_pos, h.idx_block, h.idx_dim);
    out.pool.resize(static_cast<size_t>(l.n_qsa) * pool_one);
    uint8_t* p_dst = out.pool.data();
    for (uint32_t i = 0; i < l.n_qsa; ++i, kv_dst += layer) {
        if (k_hot > 0)
            cuda_check(cudaMemcpyAsync(kv_dst, s.kv_k[i].raw(), k_hot, cudaMemcpyDeviceToHost, st), "q4 stash k");
        if (v_hot > 0)
            cuda_check(cudaMemcpyAsync(kv_dst + k_one, s.kv_v[i].raw(), v_hot, cudaMemcpyDeviceToHost, st),
                       "q4 stash v");
        if (pool_one > 0) {
            cuda_check(cudaMemcpyAsync(p_dst, s.idx_pool[i].raw(), pool_one, cudaMemcpyDeviceToHost, st),
                       "q4 stash pool");
            p_dst += pool_one;
        }
    }
    cuda_check(cudaStreamSynchronize(st), "q4 stash sync");
    if (cells > hot_cells) {  // the cold cells are in host memory: the kernels wrote them through the link
        kv_dst = out.kv.data();
        for (uint32_t i = 0; i < l.n_qsa; ++i, kv_dst += layer) {
            std::memcpy(kv_dst + k_hot, s.kv_k_cold[i].as<uint8_t>(), k_one - k_hot);
            if (v_one > v_hot) std::memcpy(kv_dst + k_one + v_hot, s.kv_v_cold[i].as<uint8_t>(), v_one - v_hot);
        }
    }
}

bool snap_fits_q4_seq(const Hparams& h, const Q4SeqLayout& l, const backend::HostSnap& in, int64_t max_ctx) {
    if (!backend::snap_pos_ok(in, max_ctx)) return false;
    if (in.state.size() != l.recurrent) return false;
    const size_t kv_tot = static_cast<size_t>(in.pos) * l.kv_row();
    const size_t pool_tot = static_cast<size_t>(l.n_qsa) * backend::snap_pool_bytes(in.pos, h.idx_block, h.idx_dim);
    return backend::snap_kv_pool_ok(in, kv_tot, pool_tot) && in.dring.empty();
}

void unstash_q4_seq(Q4SeqState& s, const Hparams& h, const Q4SeqLayout& l, const backend::HostSnap& in, int64_t max_ctx,
                    cudaStream_t st) {
    if (!snap_fits_q4_seq(h, l, in, max_ctx)) throw std::runtime_error("CUDA q4 unstash: snapshot mismatch");
    if (l.recurrent > 0) {
        cuda_check(cudaMemcpyAsync(s.saved.blob.raw(), in.state.data(), l.recurrent, cudaMemcpyHostToDevice, st),
                   "q4 unstash state");
        copy_q4_recurrent(s.saved, s.live, st);
    }
    const size_t cells = static_cast<size_t>(in.pos);
    const size_t hot_cells = static_cast<size_t>(std::min(in.pos, s.kv_hot));
    const size_t k_one = cells * l.kv_k_one(), v_one = cells * l.kv_v_one(), layer = k_one + v_one;
    const size_t k_hot = hot_cells * l.kv_k_one(), v_hot = hot_cells * l.kv_v_one();
    const uint8_t* kv_src = in.kv.data();
    const size_t pool_one = backend::snap_pool_bytes(in.pos, h.idx_block, h.idx_dim);
    const uint8_t* p_src = in.pool.data();
    for (uint32_t i = 0; i < l.n_qsa; ++i, kv_src += layer) {
        if (k_hot > 0)
            cuda_check(cudaMemcpyAsync(s.kv_k[i].raw(), kv_src, k_hot, cudaMemcpyHostToDevice, st), "q4 unstash k");
        if (v_hot > 0)
            cuda_check(cudaMemcpyAsync(s.kv_v[i].raw(), kv_src + k_one, v_hot, cudaMemcpyHostToDevice, st),
                       "q4 unstash v");
        if (pool_one > 0) {
            cuda_check(cudaMemcpyAsync(s.idx_pool[i].raw(), p_src, pool_one, cudaMemcpyHostToDevice, st),
                       "q4 unstash pool");
            p_src += pool_one;
        }
    }
    if (cells > hot_cells) {  // nothing of this slot is in flight: the stream drained at the last pass
        cuda_check(cudaStreamSynchronize(st), "q4 unstash cold sync");
        kv_src = in.kv.data();
        for (uint32_t i = 0; i < l.n_qsa; ++i, kv_src += layer) {
            std::memcpy(s.kv_k_cold[i].as<uint8_t>(), kv_src + k_hot, k_one - k_hot);
            if (v_one > v_hot) std::memcpy(s.kv_v_cold[i].as<uint8_t>(), kv_src + k_one + v_hot, v_one - v_hot);
        }
    }
    cuda_check(cudaStreamSynchronize(st), "q4 unstash sync");
    s.pos = in.pos;
    s.tokens = in.tokens;
    s.has_saved = true;
    s.snap_pos = in.pos;
    s.snap_tokens = in.tokens;
    s.pending_nb = 0;
}

}  // namespace tona::cuda
