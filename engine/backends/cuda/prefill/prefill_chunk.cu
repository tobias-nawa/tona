// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Per-chunk helpers of the batched prefill (prefill.cu): the MTP head's K and V of the chunk, the NLL of its tokens,
// and the image rows and M-RoPE axes of a prompt with images.
#include <algorithm>
#include <stdexcept>
#include <vector>

#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/kernels/prefill_ops.h"
#include "backends/cuda/prefill/prefill.h"
#include "backends/cuda/token_check.h"
#include "core/host_logits.h"

namespace tona::cuda {

void PrefillEngine::run_mtp_kv_batch(int slot, int n_tok, int64_t pos0, MtpEngine& mtp, cudaStream_t st) {
    // The head's KV grows in steps; a batch writes without the growth of the single passes, so the caller made room
    if (mtp.slot_kv_cap(slot) < pos0 + n_tok)
        throw std::logic_error("CUDA prefill: the MTP head's KV is too small for the batch");
    const DevMtp& dm = w_.mtp();
    const DevAttn& at = dm.layer.attn;
    const int d = static_cast<int>(h_.d);
    const int nh = static_cast<int>(h_.n_head);
    const int nkv = static_cast<int>(h_.n_head_kv);
    const int hd = static_cast<int>(h_.head_dim);

    kern::MtpInBatchArgs ia{w_.tok_embd().ptr(),
                            w_.tok_embd().type,
                            w_.tok_embd().row_bytes,
                            dm.enorm.as<float>(),
                            dm.hnorm.as<float>(),
                            m_.H,
                            mtp.prefill_h0(slot, pos0),
                            m_.toks,
                            m_.xn_f32,
                            m_.a_f16,
                            d,
                            n_tok,
                            h_.rms_eps};
    kern::launch_mtp_in_batch(ia, st);
    gemm_mat(dm.eh_proj, m_.a_f16, m_.y0, n_tok, st);
    kern::launch_rmsnorm_to_f16({m_.y0, dm.layer.attn_norm.as<float>(), m_.xn_f16, nullptr, d, h_.rms_eps}, n_tok, st);
    float* mtp_k = reinterpret_cast<float*>(m_.moe_acc);
    float* mtp_v = mtp_k + static_cast<int64_t>(n_tok) * nkv * hd;
    gemm_mat(at.k, m_.xn_f16, mtp_k, n_tok, st);
    gemm_mat(at.v, m_.xn_f16, mtp_v, n_tok, st);

    kern::StepParams sp{};
    sp.pos = static_cast<int32_t>(pos0);
    sp.nb = n_tok;
    cuda_check(cudaMemcpyAsync(m_.step, &sp, sizeof(sp), cudaMemcpyHostToDevice, st), "pf mtp step");
    kern::AttnPrepArgs pa{nullptr,
                          mtp_k,
                          mtp_v,
                          nullptr,
                          at.k_norm.as<float>(),
                          w_.rope_inv_freq(),
                          static_cast<const kern::StepParams*>(m_.step),
                          nullptr,
                          nullptr,
                          mtp.slot_kv_k(slot),
                          mtp.slot_kv_v(slot),
                          nh,
                          nkv,
                          hd,
                          static_cast<int>(h_.rope_dims),
                          w_.rope_mscale(),
                          h_.rms_eps};
    pa.kv_row8 = mtp.slot_kv_row8();
    kern::launch_attn_prep_kv(pa, n_tok, st);
    mtp.finish_prefill_kv(slot, pos0 + n_tok, m_.H + static_cast<int64_t>(n_tok - 1) * d, st);
}

// A virtual id is a row of the image encoder, never an index into the table (core/image_rows.h)
void PrefillEngine::check_prompt_ids(const PrefillReq& req) const {
    for (int i = 0; i < req.n; ++i) {
        if (!(req.rows && backend::is_virtual_token(req.tokens[i])))
            check_token_ids(req.tokens + i, 1, h_.vocab, "CUDA prefill");
    }
}

// The embeddings of the chunk [off, off + nt) in m_.H, and its M-RoPE axes in cur_axes_. The table lookup of a virtual
// id reads row 0 and embed_image_rows replaces the row.
void PrefillEngine::embed_chunk(const PrefillReq& req, int off, int nt, int64_t pos0, cudaStream_t st) {
    const int d = static_cast<int>(h_.d);
    const int32_t* chunk_toks = req.tokens + off;
    if (req.rows) {
        host_toks_.assign(chunk_toks, chunk_toks + nt);
        for (int32_t& t : host_toks_) t = backend::is_virtual_token(t) ? 0 : t;
        chunk_toks = host_toks_.data();
    }
    cuda_check(
        cudaMemcpyAsync(m_.toks, chunk_toks, static_cast<size_t>(nt) * sizeof(int32_t), cudaMemcpyHostToDevice, st),
        "pf toks");
    kern::launch_embed_batch({w_.tok_embd().ptr(), w_.tok_embd().type, w_.tok_embd().row_bytes, d, m_.toks, nt, m_.H},
                             st);
    cur_axes_ = nullptr;
    if (req.rows) {
        embed_image_rows(req, off, nt, st);
        cur_axes_ = upload_axes(req.rows, pos0, nt, st);
    }
}

void PrefillEngine::embed_image_rows(const PrefillReq& req, int off, int nt, cudaStream_t st) {
    const size_t row_bytes = static_cast<size_t>(h_.d) * sizeof(float);
    for (int i = 0; i < nt; ++i) {
        const int32_t id = req.tokens[off + i];
        if (!backend::is_virtual_token(id)) continue;
        // Pageable source: the copy is staged before the call returns, so the row may be replaced afterwards
        cuda_check(cudaMemcpyAsync(m_.H + static_cast<size_t>(i) * h_.d, backend::image_row(req.rows, id), row_bytes,
                                   cudaMemcpyHostToDevice, st),
                   "pf image row");
    }
}

// The (t, h, w) of the chunk's tokens [pos0, pos0 + nt): rows->rope holds one entry per prompt token from token 0
const int32_t* PrefillEngine::upload_axes(const backend::ImageRows* rows, int64_t pos0, int nt, cudaStream_t st) {
    if (rows->rope.empty()) return nullptr;
    if (pos0 < 0 || pos0 + nt > static_cast<int64_t>(rows->rope.size()))
        throw std::runtime_error("CUDA prefill: the M-RoPE positions do not cover the prompt");
    if (axes_dev_.bytes() == 0) axes_dev_.alloc(static_cast<size_t>(chunk_size_) * 3 * sizeof(int32_t));
    std::vector<int32_t> host(static_cast<size_t>(nt) * 3);
    for (int i = 0; i < nt; ++i) {
        const backend::RopePos& p = rows->rope[static_cast<size_t>(pos0) + i];
        host[static_cast<size_t>(i) * 3] = p.t, host[static_cast<size_t>(i) * 3 + 1] = p.h;
        host[static_cast<size_t>(i) * 3 + 2] = p.w;
    }
    cuda_check(cudaMemcpyAsync(axes_dev_.raw(), host.data(), host.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st),
               "pf axes");
    return axes_dev_.as<int32_t>();
}

}  // namespace tona::cuda
