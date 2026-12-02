#include <algorithm>
#include <stdexcept>
#include <vector>

#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/kernels/prefill_ops.h"
#include "backends/cuda/kernels/q4_ops.h"
#include "backends/cuda/q4_prefill.h"

namespace tona::cuda {

// The prefill runs in sweeps of up to sweep_chunks() chunks. Within a sweep the layers are the outer loop: a layer runs
// over every chunk before the next layer starts, so the experts of a layer are copied once for the whole sweep instead
// of once per chunk. Every chunk meets the same operations in the same order per layer as chunk by chunk, so the
// numbers do not change (docs: research/measurements/2026-12-01-cuda-prefill-copies.md).
void Q4PrefillEngine::run(const Q4PrefillReq& req, cudaStream_t st) {
    if (req.n <= 0) return;
    Q4SeqState& seq = *req.seq;
    if (seq.pending_nb != 0) throw std::logic_error("CUDA q4 prefill: uncommitted pass");
    if (req.offload) {
        if (borrowed_) {
            req.offload->evict_tail_layers(w_.borrow_layers());
        } else {
            req.offload->sync_copies();
        }
    }
    if (req.nll) req.nll->assign(req.n > 1 ? req.n - 1 : 0, 0.0f);
    ring_begin(req);
    const int per = static_cast<int>(sweep_chunks()) * chunk_size_;
    for (int s0 = 0; s0 < req.n; s0 += per) run_sweep(req, s0, st);
    ring_end(st);
}

void Q4PrefillEngine::run_sweep(const Q4PrefillReq& req, int s0, cudaStream_t st) {
    Q4SeqState& seq = *req.seq;
    const int d = static_cast<int>(h_.d);
    const int hc = static_cast<int>(h_.n_hc);
    const int T = chunk_size_;
    const int span = std::min(static_cast<int>(sweep_chunks()) * T, req.n - s0);
    const int n_chunks = (span + T - 1) / T;
    const int64_t base_pos = seq.pos;
    const size_t r_stride = static_cast<size_t>(T) * hc * d;
    // The tokens are in mapped host memory: no copy that would queue behind the ring's large ones. The kernels of the
    // earlier sweep read them until they are done.
    if (s0 > 0) cuda_check(cudaStreamSynchronize(st), "q4 pf sweep sync");
    std::copy(req.tokens + s0, req.tokens + s0 + span, h_toks_.as<int32_t>());
    std::vector<char> ple_done(static_cast<size_t>(n_chunks), 0);
    for (int c = 0; c < n_chunks; ++c) {
        const int nt = std::min(T, span - c * T);
        m_.R = m_.R0 + c * r_stride;
        kern::k_embed_batch<<<dim3((d + 255) / 256, nt), 256, 0, st>>>(
            {w_.tok_embd().ptr(), w_.tok_embd().type, w_.tok_embd().row_bytes, d, m_.toks + c * T, nt, m_.mixed});
        kern::k_bcast_hc<<<dim3((d + 255) / 256, nt), 256, 0, st>>>(m_.mixed, m_.R, d, hc, nt);
    }
    sweep_end_step_ = step_ + h_.n_layer - 1;
    for (uint32_t l = 0; l < h_.n_layer; ++l, ++step_) {
        ring_step(st);
        for (int c = 0; c < n_chunks; ++c) {
            const int nt = std::min(T, span - c * T);
            m_.R = m_.R0 + c * r_stride;
            ring_last_chunk_ = (c == n_chunks - 1);
            if (l == h_.ple_layer) {
                run_ple_layer(seq, req.tokens + s0 + c * T, nt, st);
                // the prefix of the next chunk's PLE history includes this chunk
                seq.tokens.insert(seq.tokens.end(), req.tokens + s0 + c * T, req.tokens + s0 + c * T + nt);
                ple_done[static_cast<size_t>(c)] = 1;
            }
            run_gr(w_.layers()[l].gr_attn, m_.R, m_.inject, nt, st);
            if (w_.layers()[l].is_qsa) {
                run_qsa_layer(seq, l, qsa_idx_map_[l], nt, base_pos + static_cast<int64_t>(c) * T, st);
            } else {
                run_deltanet_layer(seq, l, dn_idx_map_[l], nt, st);
            }
            run_gr(w_.layers()[l].gr_ffn, m_.R, m_.inject, nt, st);
            run_moe_layer(l, nt, req.offload, st);
        }
    }
    for (int c = 0; c < n_chunks; ++c) {
        if (ple_done[static_cast<size_t>(c)]) continue;
        const int nt = std::min(T, span - c * T);
        seq.tokens.insert(seq.tokens.end(), req.tokens + s0 + c * T, req.tokens + s0 + c * T + nt);
    }
    sweep_tail(req, s0, n_chunks, base_pos, st);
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
        if (req.mtp) {
            // the MTP KV batch reads its tokens at m_.toks
            int32_t* saved = m_.toks;
            m_.toks = saved + c * T;
            run_mtp_kv_batch(req.slot, nt, base_pos + static_cast<int64_t>(c) * T, *req.mtp, st);
            m_.toks = saved;
        }
        if (req.nll) compute_chunk_nll(nt, off, req.n, req.tokens, *req.nll, st);
        seq.pos += nt;
    }
}

}  // namespace tona::cuda
