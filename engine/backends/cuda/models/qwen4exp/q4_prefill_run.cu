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
    seq.has_image |= check_prompt_ids(req);
    stage_.reset(st);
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
    backend::PrefillYieldState ys = req.yield ? backend::make_yield_state(*req.yield) : backend::PrefillYieldState{};
    const int per = static_cast<int>(sweep_chunks()) * chunk_size_;
    for (int s0 = 0; s0 < req.n; s0 += per) {
        // Inside a sweep the tokens are ahead of seq.pos, so the boundary between sweeps is the consistent one
        stop_prefill_if_asked(req.stop, st, "q4 pf abort sync");
        run_sweep(req, s0, ys, st);
        yield_after_sweep(req, ys, s0 + per < req.n, st);
    }
    ring_guard.end();
    tap_.done();
    cur_axes_ = cur_pool_axes_ = nullptr;
    if (req.rows && !req.rows->rope.empty()) seq.rope_delta = backend::rope_delta_after(req.rows->rope, seq.pos);
}

// True when the prompt has image rows. A virtual id is a row of the image encoder, never an index into the table.
bool Q4PrefillEngine::check_prompt_ids(const Q4PrefillReq& req) const {
    bool images = false;
    for (int i = 0; i < req.n; ++i) {
        const bool virt = req.rows && backend::is_virtual_token(req.tokens[i]);
        if (!virt) check_token_ids(req.tokens + i, 1, h_.vocab, "CUDA q4 prefill");
        images |= virt;
    }
    return images;
}

void Q4PrefillEngine::embed_image_rows(const Q4PrefillReq& req, int c, int nt, cudaStream_t st) {
    const size_t row_bytes = static_cast<size_t>(h_.d) * sizeof(float);
    const int32_t* chunk = req.tokens + sw_.s0 + c * chunk_size_;
    for (int i = 0; i < nt; ++i) {
        if (!backend::is_virtual_token(chunk[i])) continue;
        // Pageable source: the copy is staged before the call returns, so the row may be replaced afterwards
        cuda_check(cudaMemcpyAsync(m_.mixed + static_cast<size_t>(i) * h_.d, backend::image_row(req.rows, chunk[i]),
                                   row_bytes, cudaMemcpyHostToDevice, st),
                   "q4 pf image row");
    }
}

// The M-RoPE axes of the tokens [base_pos, base_pos + span) of the sweep, and for every token that completes a block of
// the indexer pool the axes of the first member of that block (zeros for the others)
void Q4PrefillEngine::upload_sweep_axes(const Q4PrefillReq& req, cudaStream_t st) {
    cur_axes_ = cur_pool_axes_ = nullptr;
    if (!req.rows || req.rows->rope.empty()) return;
    const std::vector<backend::RopePos>& rope = req.rows->rope;
    if (sw_.base_pos + sw_.span > static_cast<int64_t>(rope.size()))
        throw std::runtime_error("CUDA q4 prefill: the M-RoPE positions do not cover the prompt");
    const size_t cap = sweep_chunks() * static_cast<size_t>(chunk_size_) * 3 * sizeof(int32_t);
    if (axes_dev_.bytes() == 0) axes_dev_.alloc(cap), pool_axes_dev_.alloc(cap);
    std::vector<int32_t> ax(static_cast<size_t>(sw_.span) * 3), pax(ax.size(), 0);
    for (int j = 0; j < sw_.span; ++j) {
        const int64_t pos = sw_.base_pos + j;
        const backend::RopePos& p = rope[static_cast<size_t>(pos)];
        ax[static_cast<size_t>(j) * 3] = p.t, ax[static_cast<size_t>(j) * 3 + 1] = p.h;
        ax[static_cast<size_t>(j) * 3 + 2] = p.w;
        if ((pos + 1) % h_.idx_block != 0) continue;
        const backend::RopePos& q = rope[static_cast<size_t>(pos + 1 - h_.idx_block)];
        pax[static_cast<size_t>(j) * 3] = q.t, pax[static_cast<size_t>(j) * 3 + 1] = q.h;
        pax[static_cast<size_t>(j) * 3 + 2] = q.w;
    }
    cuda_check(cudaMemcpyAsync(axes_dev_.raw(), ax.data(), ax.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st),
               "q4 pf axes");
    cuda_check(
        cudaMemcpyAsync(pool_axes_dev_.raw(), pax.data(), pax.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st),
        "q4 pf pool axes");
}

void Q4PrefillEngine::run_sweep(const Q4PrefillReq& req, int s0, backend::PrefillYieldState& ys, cudaStream_t st) {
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
    if (req.rows)  // the table lookup of a virtual id reads row 0; embed_image_rows replaces the row
        std::replace_if(h_toks_.as<int32_t>(), h_toks_.as<int32_t>() + sw_.span, backend::is_virtual_token, 0);
    upload_sweep_axes(req, st);
    for (int c = 0; c < sw_.n_chunks; ++c) {
        const int nt = std::min(T, sw_.span - c * T);
        m_.R = m_.R0 + c * sw_.r_stride;
        kern::k_embed_batch<<<dim3((d + 255) / 256, nt), 256, 0, st>>>(
            {w_.tok_embd().ptr(), w_.tok_embd().type, w_.tok_embd().row_bytes, d, m_.toks + c * T, nt, m_.mixed});
        if (req.rows) embed_image_rows(req, c, nt, st);
        kern::k_bcast_hc<<<dim3((d + 255) / 256, nt), 256, 0, st>>>(m_.mixed, m_.R, d, hc, nt);
    }
    sweep_end_step_ = step_ + h_.n_layer - 1;
    const bool pipe = pipelined_ && sw_.n_chunks > 1 && !env::integer("TONA_PF_DEBUG_SEQ", 0);
    for (uint32_t l = 0; l < h_.n_layer; ++l, ++step_) {
        sweep_layer(req, l, pipe, st);
        yield_after_layer(req, ys, l, st);
    }
    bind_lane(-1);
    stage_.barrier(st);  // every cold cell this sweep wrote is in the host buffer before the position moves on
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
    const bool staged_layer = w_.layers()[l].is_qsa;
    if (staged_layer) stage_.begin(*req.seq, qsa_idx_map_[l], sw_.base_pos, sw_.span, st);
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
    tap_sweep_layer(l, st);
    if (staged_layer) stage_.end(*req.seq, qsa_idx_map_[l], st);
}

// TONA_TAP_OUT (test): after layer l every chunk of the sweep holds its final residual streams in its slice of R0
void Q4PrefillEngine::tap_sweep_layer(uint32_t l, cudaStream_t st) {
    if (!tap_.on()) return;
    const int width = static_cast<int>(h_.n_hc * h_.d);
    for (int c = 0; c < sw_.n_chunks; ++c) {
        const int nt = std::min(chunk_size_, sw_.span - c * chunk_size_);
        tap_layer_rows(tap_, static_cast<int>(l),
                       {sw_.base_pos + static_cast<int64_t>(c) * chunk_size_, nt, width, m_.R0 + c * sw_.r_stride}, st);
    }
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
    cur_axes_ = cur_pool_axes_ = nullptr;
    if (axes_dev_.bytes() > 0 && req.rows && !req.rows->rope.empty()) {
        cur_axes_ = axes_dev_.as<int32_t>() + static_cast<size_t>(c) * T * 3;
        cur_pool_axes_ = pool_axes_dev_.as<int32_t>() + static_cast<size_t>(c) * T * 3;
    }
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
