// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#include "backends/cuda/kv_pieces.h"
#include "backends/cuda/kv_realloc.h"
#include "backends/cuda/seq.h"
#include "base/env.h"
#include "core/image_rows.h"
#include "core/memory/kv_dynamic.h"
#include "core/memory/snap_layout.h"

namespace tona::cuda {

namespace {

DevBuf alloc_counted(size_t bytes, size_t& total) {
    DevBuf b(bytes);
    total += bytes;
    return b;
}

Recurrent alloc_recurrent(const SeqLayout& l) {
    Recurrent r;
    r.blob.alloc(l.recurrent);
    r.dn_state.resize(l.n_dn, nullptr);
    r.dn_conv.resize(l.n_dn, nullptr);
    uint8_t* p = r.blob.as<uint8_t>();
    for (uint32_t i = 0; i < l.n_dn; ++i) {
        r.dn_state[i] = reinterpret_cast<float*>(p);
        p += l.dn_state_one;
        r.dn_conv[i] = reinterpret_cast<float*>(p);
        p += l.dn_conv_one;
    }
    return r;
}

void alloc_kv_cold(SeqState& s, const SeqLayout& l, int64_t max_ctx) {
    alloc_kv_cold_layers(s.kv_k_cold, s.kv_v_cold, std::vector<size_t>(l.n_attn, l.kv_k_one()),
                         std::vector<size_t>(l.n_attn, l.kv_v_one()), max_ctx - s.kv_hot);
}

}  // namespace

Scratch alloc_scratch(const Qwen35Hparams& h, int attn_splits, size_t step_bytes, size_t meta_bytes, cudaStream_t st) {
    Scratch sc;
    size_t& tot = sc.total_bytes;
    const size_t B = backend::BMAX;
    const size_t d = h.d;
    const size_t kd = static_cast<size_t>(h.dn_k_heads) * h.dn_head_dim;
    const size_t vd = static_cast<size_t>(h.dn_v_heads) * h.dn_head_dim;
    const size_t ch = 2 * kd + vd;
    const size_t aq = static_cast<size_t>(h.n_head) * h.head_dim;
    const size_t akv = static_cast<size_t>(h.n_head_kv) * h.head_dim;
    const size_t max_q = std::max({B * d, B * vd, B * aq, B * h.n_expert_used * h.expert_ff, B * h.shexp_ff});

    sc.step = alloc_counted(step_bytes, tot);
    sc.nan_rows = alloc_counted(sizeof(int), tot);
    sc.nan_rows.zero(st);
    sc.r = alloc_counted(B * d * sizeof(float), tot);
    sc.xnorm = alloc_counted(B * d * sizeof(float), tot);
    sc.y = alloc_counted(B * d * sizeof(float), tot);
    sc.xq = alloc_counted(std::max<size_t>(32, max_q), tot);
    sc.xmeta = alloc_counted(std::max<size_t>(1, max_q / 32) * meta_bytes, tot);

    sc.qkv = alloc_counted(B * ch * sizeof(float), tot);
    sc.conv = alloc_counted(B * ch * sizeof(float), tot);
    sc.dn_q = alloc_counted(B * kd * sizeof(float), tot);
    sc.dn_k = alloc_counted(B * kd * sizeof(float), tot);
    sc.dn_v = alloc_counted(B * vd * sizeof(float), tot);
    sc.dn_z = alloc_counted(B * vd * sizeof(float), tot);
    sc.dn_beta = alloc_counted(B * h.dn_v_heads * sizeof(float), tot);
    sc.dn_alpha = alloc_counted(B * h.dn_v_heads * sizeof(float), tot);
    sc.dn_out = alloc_counted(B * vd * sizeof(float), tot);

    sc.qfull = alloc_counted(B * 2 * aq * sizeof(float), tot);
    sc.q = alloc_counted(B * aq * sizeof(float), tot);
    sc.gate = alloc_counted(B * aq * sizeof(float), tot);
    sc.k = alloc_counted(B * akv * sizeof(float), tot);
    sc.v = alloc_counted(B * akv * sizeof(float), tot);
    sc.attn_out = alloc_counted(B * aq * sizeof(float), tot);
    sc.part_o = alloc_counted(B * h.n_head * attn_splits * h.head_dim * sizeof(float), tot);
    sc.part_ml = alloc_counted(B * h.n_head * attn_splits * 2 * sizeof(float), tot);

    sc.router = alloc_counted(B * h.n_expert * sizeof(float), tot);
    sc.exp_ids = alloc_counted(B * h.n_expert_used * sizeof(int), tot);
    sc.exp_w = alloc_counted(B * h.n_expert_used * sizeof(float), tot);
    sc.exp_g = alloc_counted(B * h.n_expert_used * h.expert_ff * sizeof(float), tot);
    sc.exp_u = alloc_counted(B * h.n_expert_used * h.expert_ff * sizeof(float), tot);
    sc.exp_act = alloc_counted(B * h.n_expert_used * h.expert_ff * sizeof(float), tot);
    sc.exp_down = alloc_counted(B * h.n_expert_used * d * sizeof(float), tot);
    // Quantized expert activations apart from xq, which the gate and up kernels of a later work range still read
    sc.exp_aq = alloc_counted(std::max<size_t>(32, B * h.n_expert_used * h.expert_ff), tot);
    sc.exp_am = alloc_counted(std::max<size_t>(1, (B * h.n_expert_used * h.expert_ff) / 32) * meta_bytes, tot);
    sc.sh_g = alloc_counted(B * h.shexp_ff * sizeof(float), tot);
    sc.sh_u = alloc_counted(B * h.shexp_ff * sizeof(float), tot);
    sc.sh_act = alloc_counted(B * h.shexp_ff * sizeof(float), tot);
    sc.sh_xq = alloc_counted(std::max<size_t>(32, B * h.shexp_ff), tot);
    sc.sh_xmeta = alloc_counted(std::max<size_t>(1, (B * h.shexp_ff) / 32) * meta_bytes, tot);
    sc.sh_down = alloc_counted(B * d * sizeof(float), tot);
    sc.logits = alloc_counted(B * h.vocab * sizeof(float), tot);
    return sc;
}

SeqState make_seq(const Qwen35Hparams& h, const SeqLayout& l, int64_t max_ctx, cudaStream_t st, KvPages* pages,
                  size_t slot) {
    (void)h;
    SeqState s;
    s.live = alloc_recurrent(l);
    s.backup = alloc_recurrent(l);
    s.saved = alloc_recurrent(l);
    s.kv_k.resize(l.n_attn);
    s.kv_v.resize(l.n_attn);
    s.kv_cap = backend::kv_step_init(max_ctx, kv_step_init_env());
    s.kv_hot = std::max<int64_t>(0, l.kv_hot);
    s.kv_row8 = l.kv_row8;
    const size_t cells = static_cast<size_t>(std::min(s.kv_cap, s.kv_hot));
    const bool use_pages = pages != nullptr && l.n_attn > 0 && s.kv_hot > 0;
    if (use_pages && !kv_pages_make(s, l, max_ctx, pages, slot)) {
        std::fprintf(stderr, "CUDA seq: VMM page pool cannot map initial KV cache for slot %zu\n", slot);
        throw std::runtime_error("CUDA seq: VMM page pool cannot map initial KV cache");
    }
    for (uint32_t i = 0; i < l.n_attn && !use_pages; ++i) {
        s.kv_k[i].alloc(cells * l.kv_k_one());
        s.kv_v[i].alloc(cells * l.kv_v_one());
    }
    if (s.kv_hot < max_ctx) alloc_kv_cold(s, l, max_ctx);
    clear_seq(s, st);
    return s;
}

bool ensure_seq_kv(SeqState& s, const SeqLayout& l, int64_t needed_pos, int64_t max_ctx, cudaStream_t st) {
    if (needed_pos <= s.kv_cap || l.n_attn == 0) return false;
    const int64_t new_cap = backend::kv_next_step(s.kv_cap, needed_pos, max_ctx, kv_step_init_env());
    if (new_cap <= s.kv_cap) return false;
    if (s.kv_pages != nullptr) return kv_pages_grow(s, l, new_cap);  // no copy: the same memory, more pages
    const int64_t live_pos = std::min(s.kv_cap, backend::live_kv_pos({s.pos, s.snap_pos, s.has_saved}));
    const size_t cells = static_cast<size_t>(std::min(new_cap, s.kv_hot));
    const size_t live = static_cast<size_t>(std::clamp<int64_t>(live_pos, 0, s.kv_hot));
    const KvGrowSpec spec{l.n_attn,           new_cap, cells * l.kv_k_one(), live * l.kv_k_one(), cells * l.kv_v_one(),
                          live * l.kv_v_one()};
    const bool vram_grows = !s.kv_k.empty() && s.kv_k[0].bytes() < spec.new_bytes;
    grow_kv_layers(
        s.kv_k, s.kv_v, s.kv_cap, spec, [](size_t bytes) { return DevBuf(bytes); },
        [st](DevBuf& dst, const DevBuf& src, size_t bytes, bool is_k) {
            cuda_check(cudaMemcpyAsync(dst.raw(), src.raw(), bytes, cudaMemcpyDeviceToDevice, st),
                       is_k ? "grow kv_k" : "grow kv_v");
            cuda_check(cudaStreamSynchronize(st), "grow kv sync");
        });
    return vram_grows;
}

// Only reset() may call this: it has cleared the saved point, the pass and the tokens, so no cell is live.
bool shrink_seq_kv(SeqState& s, const SeqLayout& l, int64_t max_ctx, cudaStream_t st) {
    (void)st;
    if (l.n_attn == 0) return false;
    const int64_t init_cap = backend::kv_step_init(max_ctx, kv_step_init_env());
    if (s.kv_pages != nullptr) {
        if (s.kv_cap == init_cap) return false;
        kv_pages_shrink(s, l, init_cap);
        return true;
    }
    const size_t cells = static_cast<size_t>(std::min(init_cap, s.kv_hot));
    const KvShrinkSpec spec{init_cap, cells * l.kv_k_one(), cells * l.kv_v_one()};
    return shrink_kv_layers(s.kv_k, s.kv_v, s.kv_cap, spec, [](size_t bytes) { return DevBuf(bytes); });
}

void clear_seq(SeqState& s, cudaStream_t st) {
    s.live.blob.zero(st);
    s.backup.blob.zero(st);
    s.saved.blob.zero(st);
    s.pos = 0;
    s.tokens.clear();
    s.has_saved = false;
    s.snap_pos = 0;
    s.snap_tokens.clear();
    s.rope_delta = s.snap_rope_delta = 0;
    s.has_image = s.snap_has_image = false;
    s.pending_nb = 0;
}

void copy_recurrent(const Recurrent& from, Recurrent& to, cudaStream_t st) {
    if (from.blob.bytes() == 0) return;
    cuda_check(cudaMemcpyAsync(to.blob.raw(), from.blob.raw(), from.blob.bytes(), cudaMemcpyDeviceToDevice, st),
               "copy_recurrent");
}

std::vector<KvPlane> seq_kv_planes(const SeqState& s, const SeqLayout& l) {
    return kv_planes_of(s, l.n_attn, [&](size_t) { return l.kv_k_one(); }, [&](size_t) { return l.kv_v_one(); });
}

void stash_seq_head(const SeqState& s, const SeqLayout& l, backend::HostSnap& out, cudaStream_t st) {
    if (!s.has_saved) throw std::runtime_error("CUDA stash: no save_state() active");
    out.pos = s.snap_pos;
    out.tokens = s.snap_tokens;
    out.rope_delta = s.snap_rope_delta;
    out.commit = 0;
    out.parity = 0;
    out.kv.clear();
    out.pool.clear();
    out.dring.clear();
    out.state.resize(l.recurrent);
    if (l.recurrent > 0) {
        cuda_check(cudaMemcpyAsync(out.state.data(), s.saved.blob.raw(), l.recurrent, cudaMemcpyDeviceToHost, st),
                   "stash state");
        cuda_check(cudaStreamSynchronize(st), "stash state sync");
    }
}

// One layer in the snapshot: the K plane, then the V plane (int8 rows: K holds the whole row, V is empty)
void stash_seq(const SeqState& s, const SeqLayout& l, backend::HostSnap& out, cudaStream_t st) {
    stash_seq_head(s, l, out, st);
    out.kv.resize(static_cast<size_t>(s.snap_pos) * l.kv_row());
    kv_planes_read(seq_kv_planes(s, l), static_cast<size_t>(s.snap_pos), out.kv.data(), st);
}

bool snap_fits_seq(const SeqLayout& l, const backend::HostSnap& in, const backend::SnapLimits& lim) {
    if (!backend::snap_pos_ok(in, lim.max_ctx)) return false;
    const auto kind = backend::classify_snapshot(in.state.size(), in.kv_size(), static_cast<size_t>(in.pos),
                                                 l.recurrent, l.kv_row(), lim.head);
    return kind != backend::HeadIn::kInvalid && in.pool.empty() && in.dring.empty();
}

void unstash_seq(SeqState& s, const SeqLayout& l, const backend::HostSnap& in, const backend::SnapLimits& lim,
                 cudaStream_t st) {
    if (!snap_fits_seq(l, in, lim)) throw std::runtime_error("CUDA unstash: snapshot does not fit this model/ctx");
    if (l.recurrent > 0) {
        cuda_check(cudaMemcpyAsync(s.saved.blob.raw(), in.state.data(), l.recurrent, cudaMemcpyHostToDevice, st),
                   "unstash saved");
        copy_recurrent(s.saved, s.live, st);
    }
    kv_planes_write(seq_kv_planes(s, l), static_cast<size_t>(in.pos), in.kv_data(), st, in.kv_view != nullptr);
    cuda_check(cudaStreamSynchronize(st), "unstash sync");
    s.pos = in.pos;
    s.tokens = in.tokens;
    s.has_saved = true;
    s.snap_pos = in.pos;
    s.snap_tokens = in.tokens;
    s.rope_delta = s.snap_rope_delta = in.rope_delta;
    s.has_image = s.snap_has_image = std::any_of(in.tokens.begin(), in.tokens.end(), backend::is_virtual_token);
    s.pending_nb = 0;
}

}  // namespace tona::cuda
