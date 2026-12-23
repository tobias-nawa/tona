// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/kernels/prefill_ops.h"
#include "backends/cuda/kernels/q4_ops.h"
#include "backends/cuda/models/qwen4exp/q4_prefill.h"
#include "backends/cuda/token_check.h"
#include "base/env.h"

namespace tona::cuda {

// The prefill runs in sweeps of up to sweep_chunks() chunks. Within a sweep the layers are the outer loop: a layer runs
// over every chunk before the next layer starts, so the experts of a layer are copied once for the whole sweep instead
// of once per chunk. Every chunk meets the same operations in the same order per layer as chunk by chunk, so the
// numbers do not change (docs: research/measurements/2026-12-01-cuda-prefill-copies.md).
void Q4PrefillEngine::run(const Q4PrefillReq& req, cudaStream_t st) {
    if (req.n <= 0) return;
    Q4SeqState& seq = *req.seq;
    if (seq.pending_nb != 0) throw std::logic_error("CUDA q4 prefill: uncommitted pass");
    check_token_ids(req.tokens, req.n, h_.vocab, "CUDA q4 prefill");
    if (req.offload) {
        if (borrowed_) {
            req.offload->evict_tail_layers(w_.borrow_layers());
        } else {
            req.offload->sync_copies();
        }
    }
    if (req.nll) req.nll->assign(req.n > 1 ? req.n - 1 : 0, 0.0f);
    ring_begin(req);
    struct RingGuard {
        Q4PrefillEngine* self;
        cudaStream_t st;
        bool active = true;
        void end() {
            if (!active) return;
            active = false;
            self->ring_end(st, true);
        }
        ~RingGuard() {
            if (active) self->ring_end(st, false);
        }
    } ring_guard{this, st};
    const int per = static_cast<int>(sweep_chunks()) * chunk_size_;
    for (int s0 = 0; s0 < req.n; s0 += per) {
        // Inside a sweep the tokens are ahead of seq.pos, so the boundary between sweeps is the consistent one
        stop_prefill_if_asked(req.stop, st, "q4 pf abort sync");
        run_sweep(req, s0, st);
    }
    ring_guard.end();
}

void Q4PrefillEngine::run_sweep(const Q4PrefillReq& req, int s0, cudaStream_t st) {
    Q4SeqState& seq = *req.seq;
    const int d = static_cast<int>(h_.d);
    const int hc = static_cast<int>(h_.n_hc);
    const int T = chunk_size_;
    sw_.s0 = s0;
    sw_.span = std::min(static_cast<int>(sweep_chunks()) * T, req.n - s0);
    sw_.n_chunks = (sw_.span + T - 1) / T;
    sw_.base_pos = seq.pos;
    sw_.r_stride = static_cast<size_t>(T) * hc * d;
    sw_.ple_done.assign(static_cast<size_t>(sw_.n_chunks), 0);
    // The tokens are in mapped host memory: no copy that would queue behind the ring's large ones. The kernels of the
    // earlier sweep read them until they are done.
    if (s0 > 0) cuda_check(cudaStreamSynchronize(st), "q4 pf sweep sync");
    std::copy(req.tokens + s0, req.tokens + s0 + sw_.span, h_toks_.as<int32_t>());
    for (int c = 0; c < sw_.n_chunks; ++c) {
        const int nt = std::min(T, sw_.span - c * T);
        m_.R = m_.R0 + c * sw_.r_stride;
        kern::k_embed_batch<<<dim3((d + 255) / 256, nt), 256, 0, st>>>(
            {w_.tok_embd().ptr(), w_.tok_embd().type, w_.tok_embd().row_bytes, d, m_.toks + c * T, nt, m_.mixed});
        kern::k_bcast_hc<<<dim3((d + 255) / 256, nt), 256, 0, st>>>(m_.mixed, m_.R, d, hc, nt);
    }
    sweep_end_step_ = step_ + h_.n_layer - 1;
    const bool pipe = pipelined_ && sw_.n_chunks > 1 && !env::integer("TONA_PF_DEBUG_SEQ", 0);
    for (uint32_t l = 0; l < h_.n_layer; ++l, ++step_) sweep_layer(req, l, pipe, st);
    bind_lane(-1);
    for (int c = 0; c < sw_.n_chunks; ++c) {
        if (sw_.ple_done[static_cast<size_t>(c)]) continue;
        const int nt = std::min(T, sw_.span - c * T);
        seq.tokens.insert(seq.tokens.end(), req.tokens + s0 + c * T, req.tokens + s0 + c * T + nt);
    }
    sweep_tail(req, s0, sw_.n_chunks, sw_.base_pos, st);
}

// Layer l over all chunks of the sweep. A(c) is a chunk's attention half and routing, B(c) its experts: A(c+1) is
// queued before the host waits for the routing of c, so the GPU does not idle while the host builds the expert lists. A
// layer whose host experts exceed a ring buffer stages them once for all chunks (moe_tail)
void Q4PrefillEngine::sweep_layer(const Q4PrefillReq& req, uint32_t l, bool pipe, cudaStream_t st) {
    ring_step(st);
    const bool tail = pipe && (!ring_on_ || ring_.oversize(l)) && !env::integer("TONA_CUDA_PF_NOTAIL", 0);
    if (tail) tail_prefetch(l, req.offload);
    for (int c = 0; c < sw_.n_chunks; ++c) {
        sweep_attn(req, l, c, st);
        if (env::integer("TONA_PF_DEBUG_SYNC", 0)) cuda_check(cudaStreamSynchronize(st), "dbg");
        if (tail) continue;
        if (!pipe)
            moe_chunk(req, l, c, st);
        else if (c > 0)
            moe_chunk(req, l, c - 1, st);
    }
    if (tail)
        moe_tail(req, l, st);
    else if (pipe)
        moe_chunk(req, l, sw_.n_chunks - 1, st);
}

// Chunk c of a sweep, layer l: the attention half and the routing
void Q4PrefillEngine::sweep_attn(const Q4PrefillReq& req, uint32_t l, int c, cudaStream_t st) {
    Q4SeqState& seq = *req.seq;
    const int T = chunk_size_;
    const int nt = std::min(T, sw_.span - c * T);
    bind_lane(c);
    m_.R = m_.R0 + c * sw_.r_stride;
    if (l == h_.ple_layer) {
        run_ple_layer(seq, req.tokens + sw_.s0 + c * T, nt, st);
        // the host buffer of the PLE input is reused by the next chunk: wait for its copy
        cuda_check(cudaStreamSynchronize(st), "q4 pf ple sync");
        // the prefix of the next chunk's PLE history includes this chunk
        seq.tokens.insert(seq.tokens.end(), req.tokens + sw_.s0 + c * T, req.tokens + sw_.s0 + c * T + nt);
        sw_.ple_done[static_cast<size_t>(c)] = 1;
    }
    run_gr(w_.layers()[l].gr_attn, m_.R, m_.inject, nt, st);
    if (w_.layers()[l].is_qsa) {
        run_qsa_layer(seq, l, qsa_idx_map_[l], nt, sw_.base_pos + static_cast<int64_t>(c) * T, st);
    } else {
        run_deltanet_layer(seq, l, dn_idx_map_[l], nt, st);
    }
    run_gr(w_.layers()[l].gr_ffn, m_.R, m_.inject, nt, st);
    moe_route(w_.layers()[l].moe, nt, st);
}

// Chunk c of a sweep, layer l: the experts
void Q4PrefillEngine::moe_chunk(const Q4PrefillReq& req, uint32_t l, int c, cudaStream_t st) {
    bind_lane(c);
    m_.R = m_.R0 + c * sw_.r_stride;
    ring_last_chunk_ = (c == sw_.n_chunks - 1);
    const int nt = std::min(chunk_size_, sw_.span - c * chunk_size_);
    moe_experts(l, nt, req.offload, st);
    if (env::integer("TONA_PF_DEBUG_HASH", 0)) debug_hash(l, c, nt, st);
}

// Diagnostic: FNV-1a hash of the residual streams of chunk c after layer l, to find the first layer where two
// schedules differ
void Q4PrefillEngine::debug_hash(uint32_t l, int c, int nt, cudaStream_t st) {
    const size_t n = static_cast<size_t>(nt) * h_.n_hc * h_.d;
    std::vector<uint32_t> v(n);
    cuda_check(cudaMemcpyAsync(v.data(), m_.R, n * sizeof(uint32_t), cudaMemcpyDeviceToHost, st), "dbg hash copy");
    cuda_check(cudaStreamSynchronize(st), "dbg hash sync");
    uint64_t h = 1469598103934665603ULL;
    for (uint32_t x : v) h = (h ^ x) * 1099511628211ULL;
    std::fprintf(stderr, "HASH s%d l%u c%d %016llx\n", sw_.s0, l, c, static_cast<unsigned long long>(h));
}

// After the layers: the MTP KV and the NLL of every chunk of the sweep, from its residual streams
void Q4PrefillEngine::sweep_tail(const Q4PrefillReq& req, int s0, int n_chunks, int64_t base_pos, cudaStream_t st) {
    Q4SeqState& seq = *req.seq;
    const int T = chunk_size_;
    const size_t r_stride = static_cast<size_t>(T) * h_.n_hc * h_.d;
    for (int c = 0; c < n_chunks; ++c) {
        const int off = s0 + c * T;
        const int nt = std::min(T, req.n - off);
        m_.R = m_.R0 + c * r_stride;
        if (req.mtp)
            run_mtp_kv_batch(req.slot, m_.toks + c * T, nt, base_pos + static_cast<int64_t>(c) * T, *req.mtp, st);
        if (req.nll) compute_chunk_nll(nt, off, req.n, req.tokens, *req.nll, st);
        seq.pos += nt;
    }
}

}  // namespace tona::cuda
