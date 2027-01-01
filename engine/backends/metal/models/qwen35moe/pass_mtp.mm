// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The MTP layer as a pass, in the reference's order (engine/backends/hip/models/qwen35moe/mtp.cpp): x = [enorm(e) |
// hnorm(h)], eh_proj into the layer's own residual stream, then the layer as a target layer (gated attention with its
// own K and V, the MoE with its shared expert), shared_head_norm and the truncated LM head of the target. The layer
// swaps its residual stream in, so the target's R (its h for the next fill) stays untouched.
#include <algorithm>
#include <stdexcept>
#include <utility>

#include "backends/metal/kernels/params.h"
#include "backends/metal/models/qwen35moe/pass.h"

namespace tona::metal::q35 {

namespace {

MTLSize n1(uint64_t n) { return MTLSizeMake(n, 1, 1); }

}  // namespace

void Pass::mtp(id<MTLComputeCommandEncoder> enc, State& st, const MtpIn& in) {
    const Qwen35Mtp& M = m_.mtp();
    const Qwen35Layer& L = M.layer;
    const uint32_t D = h_.d;
    if (mtp_kv_ < 0 || in.nb < 1 || in.nb > (in.prefill ? mtp_part() : BMAX) || in.pos + in.nb > max_ctx_ ||
        (in.prefill && !in.kv_only))
        throw std::logic_error("Metal: MTP pass out of range");
    gemm_ = in.prefill;
    write_positions({in.pos, in.nb, 0, in.rope_delta, in.image_rows});
    Dispatch d{enc, dev_};
    std::swap(R_, mb_.R);
    // The norm of an h of zeros is zeros: an entry without a known h gets [enorm(e) | 0], as in the reference
    const NormParams np{D, D, 2 * D, 0, 1, 1, h_.rms_eps, 1.0f};
    d.run("rms_rows", {mb_.e, mb_.x, w_.vec(M.enorm)}, np, n1(in.nb), n1(256));
    d.run("rms_rows", {mb_.hin, mb_.x.at((uint64_t)D * 4), w_.vec(M.hnorm)}, np, n1(in.nb), n1(256));
    mv(d, w_.mat(M.eh_proj), mb_.x, R_, in.nb);
    norm(d, L.attn_norm, xn_, in.nb);
    const PassIn pin{nullptr, in.nb, in.pos, Buf{}, in.prefill};
    if (in.kv_only) {
        attention_kv(d, L.attn, mtp_kv_, st, pin);
        std::swap(R_, mb_.R);
        return;
    }
    attention(d, L, mtp_kv_, st, pin);
    add(d, in.nb);
    norm(d, L.post_attn_norm, xn_, in.nb);
    moe(d, L.moe, in.nb);
    add(d, in.nb);
    norm(d, M.shared_head_norm, xn_, in.nb);
    mv(d, mb_.head, xn_.at((uint64_t)(in.nb - 1) * D * 4), mb_.logits, 1);
    if (mb_.pick_out.b) {
        const uint32_t rows = mb_.head.rows, per = std::max<uint32_t>(1024, (rows + 255) / 256);
        const PickParams p{rows, per, (rows + per - 1) / per};
        d.run("mtp_pick", {mb_.logits, mb_.rows, mb_.pick_part, mb_.pick_out, mb_.pick_done}, p, n1(p.groups), n1(256));
    }
    std::swap(R_, mb_.R);
}

}  // namespace tona::metal::q35
