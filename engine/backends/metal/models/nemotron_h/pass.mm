// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/metal/models/nemotron_h/pass.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "backends/metal/embed_image.h"
#include "backends/metal/guards.h"
#include "backends/metal/kernels/params.h"
#include "backends/metal/kv_q8.h"
#include "backends/metal/models/nemotron_h/dflash_hparams.h"
#include "backends/metal/models/nemotron_h/shape_check.h"
#include "backends/metal/slot_kv.h"
#include "backends/metal/switches.h"
#include "models/nemotron_h/slot_state.h"

namespace tona::metal::nh {

namespace {

MTLSize n1(uint64_t n) { return MTLSizeMake(n, 1, 1); }
uint64_t ceil_div(uint64_t a, uint64_t b) { return (a + b - 1) / b; }

}  // namespace

Pass::Pass(Device& dev, Weights& w, const NemotronHMoeModel& m, int64_t max_ctx, int cap)
    : dev_(dev), w_(w), m_(m), h_(m.hp()), max_ctx_(max_ctx), cap_(std::max(cap, BMAX)) {
    check_shapes(m.hp(), m.layers());
    const NemotronHparams& h = h_;
    const Mamba2Dims D = h.mamba2();
    in_dim_ = (uint32_t)D.in_proj_dim(), conv_dim_ = (uint32_t)D.conv_dim();
    uint32_t used = 0, experts = 0, kv_max = 0;
    for (const NemotronLayer& L : m.layers()) {
        used = std::max(used, L.n_used), experts = std::max(experts, L.n_expert);
        ff_max_ = std::max(ff_max_, L.expert_ff);
        if (L.kind == BoltBlockKind::Attention) kv_max = std::max(kv_max, L.n_kv);
    }
    mvc_ = {false, mma_from_env(), mma_tokens_from_env(), mv5_from_env(), mvg_split_from_env(), h.vocab, used};
    const uint64_t d = h.d, nq = (uint64_t)h.n_head * h.head_dim;
    auto per_token = [&](uint64_t n) { return dev.floats(n * cap_); };
    R_ = per_token(d), xn_ = per_token(d), y_ = per_token(d);
    zx_ = per_token(in_dim_), xbc_ = per_token(conv_dim_), ys_ = per_token(h.ssm_inner);
    // +16 tail-tile slack rows for 8x8/16x8 simdgroup prefill loads
    q_ = dev.floats(nq * (uint64_t)(cap_ + 16)), o_ = dev.floats(nq * (uint64_t)(cap_ + 16));
    moe_group_fast_ = moe_group_fast_from_env();
    kv_fp16_ = kv_fp16_from_env();
    if (kv_max > 0) {
        const uint64_t kv_rows = kv_fp16_ ? (uint64_t)cap_ : (uint64_t)BMAX;
        k_tmp_ = dev.floats(kv_rows * kv_max * h.head_dim);
        v_tmp_ = dev.floats(kv_rows * kv_max * h.head_dim);
        kv8_ = kv_q8_from_env(kv_fp16_, "Bolt");
    }
    rlogits_ = per_token(experts), ids_ = per_token(used), ew_ = per_token(used);
    lat_ = per_token(h.latent), u_ = per_token((uint64_t)used * ff_max_), eout_ = per_token((uint64_t)used * h.latent);
    mixed_ = per_token(h.latent), su_ = per_token(h.shexp_ff), so_ = per_token(d);
    tok_ = per_token(1), nan_ = dev.floats(1);
    goff_ = dev.floats(experts + 1), perm_ = per_token(used), glist_ = per_token(used);
    attn_group_ = attn_group_from_env();
    attn_multi_ = attn_multi_from_env();
    attn_lazy_ = attn_lazy_from_env();
    attn_mb_ = attn_mb_from_env(4, 4);
    fuse_add_ = fuse_add_from_env();
    prefill_tiled_ = prefill_tiled_from_env();
    attn_sizer_ = AttnSliceSizer(attn_slice_from_env());
    parts_cap_ = (uint32_t)ceil_div(max_ctx, ATTN_PART);
    // ATTN_GPARTS per token of a pass for attend_gpart, or the old kernel's parts of one token; only the old kernel's
    // grow with the context, and a size that grows only past a floor would hide from the trial builds of auto_ctx.h
    const uint64_t parts = attn_group_ || kv_fp16_ ? (uint64_t)BMAX * ATTN_GPARTS
                                                   : std::max<uint64_t>(parts_cap_, (uint64_t)BMAX * ATTN_GPARTS);
    attn_part_ = dev.floats((uint64_t)h.n_head * parts * (h.head_dim + 2));
    int n_ssm = 0, n_attn = 0;
    for (const NemotronLayer& L : m.layers())
        slot_of_layer_.push_back(L.kind == BoltBlockKind::Attention ? n_attn++
                                 : L.kind == BoltBlockKind::Mamba2  ? n_ssm++
                                                                    : -1);
    feat_idx_.assign(h_.n_layer, -1);
}

void Pass::enable_feat_tap(const std::vector<int64_t>& feat_layers, int max_tap_rows) {
    check_dflash_target_layers(feat_layers, h_.n_layer);
    feat_idx_.assign(h_.n_layer, -1);
    for (size_t i = 0; i < feat_layers.size(); i++) feat_idx_[(size_t)feat_layers[i]] = (int)i;
    n_feat_ = (uint32_t)feat_layers.size();
    feat_ = dev_.floats((uint64_t)std::max(max_tap_rows, BMAX) * n_feat_ * h_.d);
    if (feat_.b) std::memset(feat_.b.contents, 0, feat_.b.length);
}

uint64_t Pass::kv_plane_bytes(uint64_t nkv, int64_t cells) const {
    const uint64_t n = (uint64_t)std::max<int64_t>(cells, 0);
    return 4 * (kv8_ ? kv_q8_plane_floats(n, nkv) : kv_fp16_ ? (n * nkv + 1) / 2 : n * nkv);
}

uint64_t Pass::kv_planes_bytes(int64_t cells) const {
    uint64_t b = 0;
    for (const NemotronLayer& L : m_.layers())
        if (L.kind == BoltBlockKind::Attention) b += 2 * kv_plane_bytes((uint64_t)L.n_kv * h_.head_dim, cells);
    return b;
}

State Pass::make_state(int64_t cap) {
    const NemotronHparams& h = h_;
    const tona::nemotron_h::SlotFloats sf =
        tona::nemotron_h::slot_floats(h, BMAX);  // what the setup counts for a further conversation
    State s;
    s.kv_cap = cap;
    for (const NemotronLayer& L : m_.layers()) {
        if (L.kind == BoltBlockKind::Attention) {
            const uint64_t floats = kv_plane_bytes((uint64_t)L.n_kv * h.head_dim, cap) / 4;
            s.kv_k.push_back(dev_.floats(floats));
            s.kv_v.push_back(dev_.floats(floats));
            continue;
        }
        if (L.kind != BoltBlockKind::Mamba2) continue;
        for (Recurrent* r : {&s.live, &s.backup, &s.saved}) {
            r->state.push_back(dev_.floats(sf.state));
            r->win.push_back(dev_.floats(sf.win));
        }
        s.keep_zx.push_back(dev_.floats(sf.keep_zx));
    }
    return s;
}

void Pass::grow_kv(State& st, int64_t cap, int64_t live) {
    if (cap <= st.kv_cap) return;
    const int64_t keep = std::clamp<int64_t>(live, 0, st.kv_cap);
    size_t i = 0;
    for (const NemotronLayer& L : m_.layers()) {
        if (L.kind != BoltBlockKind::Attention) continue;
        const uint64_t nkv = (uint64_t)L.n_kv * h_.head_dim;
        slot_kv_regrow(dev_, st.kv_k[i], kv_plane_bytes(nkv, cap), kv_plane_bytes(nkv, keep));
        slot_kv_regrow(dev_, st.kv_v[i], kv_plane_bytes(nkv, cap), kv_plane_bytes(nkv, keep));
        i++;
    }
    st.kv_cap = cap;
}

void Pass::shrink_kv(State& st, int64_t cap) {
    if (st.kv_cap <= cap) return;
    size_t i = 0;
    for (const NemotronLayer& L : m_.layers()) {
        if (L.kind != BoltBlockKind::Attention) continue;
        const uint64_t floats = kv_plane_bytes((uint64_t)L.n_kv * h_.head_dim, cap) / 4;
        for (Buf* b : {&st.kv_k[i], &st.kv_v[i]}) {
            dev_.release(*b);
            *b = dev_.floats(floats);
        }
        i++;
    }
    st.kv_cap = cap;
}

void Pass::begin(id<MTLComputeCommandEncoder> enc, const PassIn& in) {
    if (in.nb < 1 || in.nb > (in.prefill ? cap_ : BMAX)) throw std::logic_error("Metal: pass width out of range");
    if (in.n_batch > 0) {
        for (int j = 0; j < in.n_batch; j++)
            if (in.batch[j].pos + in.batch[j].nb > max_ctx_) throw std::runtime_error("Metal: context full");
    } else if (in.pos + in.nb > max_ctx_) {
        throw std::runtime_error("Metal: context full");
    }
    gemm_ = in.prefill;
    pending_add_ = PendingAdd::None;
    pending_scale_ = {};
    nan_.i32()[0] = 0;
    if (in.image_rows && has_virtual_tokens(in.tokens, in.nb)) {
        fill_mixed_embeddings({m_.tok_embd(), h_.vocab, h_.d}, in.tokens, in.nb, in.image_rows, R_.f32());
        return;
    }
    validate_tokens(in.tokens, in.nb, h_.vocab);
    for (int t = 0; t < in.nb; t++) tok_.i32()[t] = in.tokens[t];
    Dispatch d{enc, dev_};
    const Mat te = w_.mat(m_.tok_embd());
    d.run("gather_" + te.kernel_type, {te.w, tok_, R_}, GatherParams{h_.d, te.row_bytes, 1},
          MTLSizeMake(ceil_div(h_.d / 8, 64), in.nb, 1), MTLSizeMake(64, 1, 1));
}

void Pass::layer(id<MTLComputeCommandEncoder> enc, State& st, const PassIn& in, uint32_t l) {
    Dispatch d{enc, dev_};
    const NemotronLayer& L = m_.layers()[l];
    if (in.feat_n > 0 && feat_idx_[l] >= 0) {
        flush_add(d, in.nb);
        const Buf dst = in.feat_out.b ? in.feat_out : feat_;
        const DFlashTapParams tp{h_.d, n_feat_, (uint32_t)feat_idx_[l], (uint32_t)in.feat_n, (uint32_t)in.feat_t0};
        d.run("dflash_tap", {R_, dst}, tp, MTLSizeMake(ceil_div(h_.d, 256), in.feat_n, 1), n1(256));
        norm(d, L.attn_norm, in.nb);
    } else {
        norm_with_add(d, L.attn_norm, in.nb);
    }
    switch (L.kind) {
        case BoltBlockKind::Mamba2:
            mamba2(d, L, slot_of_layer_[l], st, in);
            break;
        case BoltBlockKind::Attention:
            attention(d, L, slot_of_layer_[l], st, in);
            break;
        case BoltBlockKind::Moe:
            moe(d, L, in.nb);
            break;
    }
    if (!fuse_add_) add(d, R_, y_, h_.d * in.nb);
}

// The final norm always runs, so that head() can read it after a prefill without logits
void Pass::finish(id<MTLComputeCommandEncoder> enc, const PassIn& in) {
    Dispatch d{enc, dev_};
    norm_with_add(d, m_.output_norm(), in.nb);
    if (in.logits.b) mv(d, w_.mat(m_.output()), xn_, in.logits, in.nb);
}

void Pass::head(id<MTLComputeCommandEncoder> enc, int t0, int n, const Buf& logits) {
    Dispatch d{enc, dev_};
    mv(d, w_.mat(m_.output()), xn_.at((uint64_t)t0 * h_.d * 4), logits, n);
}

MvConfig Pass::mv_config() const {
    MvConfig c = mvc_;
    c.gemm = gemm_;
    return c;
}

void Pass::mv(Dispatch& d, const Mat& w, const Buf& x, const Buf& y, int nb) { metal::mv(d, mv_config(), w, x, y, nb); }

// An NVFP4 projection's F32 scale on its output; a projection of another type has none
void Pass::scaled(Dispatch& d, T scale, const Buf& y, uint32_t n) {
    if (!scale) return;
    if (n % 4 == 0 && y.off % 16 == 0) {
        const uint32_t n4 = n / 4;
        d.run("mul_scalar_v4", {y, w_.vec(scale)}, u32(n4), n1(ceil_div(n4, 256)), n1(256));
    } else {
        d.run("mul_scalar", {y, w_.vec(scale)}, u32(n), n1(ceil_div(n, 256)), n1(256));
    }
}

void Pass::norm(Dispatch& d, T w, int nb) {
    const uint32_t n = h_.d;
    d.run("rms_rows", {R_, xn_, w_.vec(w)}, NormParams{n, n, n, n, 1, 1, h_.rms_eps, 1.0f}, n1(nb), n1(256));
}

void Pass::norm_with_add(Dispatch& d, T w, int nb) {
    const uint32_t n = h_.d;
    const NormParams np{n, n, n, n, 1, 1, h_.rms_eps, 1.0f};
    const PendingAdd p = pending_add_;
    pending_add_ = PendingAdd::None;
    if (p == PendingAdd::AddY)
        d.run("add_rms_rows", {R_, y_, xn_, w_.vec(w)}, np, n1(nb), n1(256));
    else if (p == PendingAdd::AddYSo)
        d.run("add2_rms_rows", {R_, y_, so_, xn_, w_.vec(w)}, np, n1(nb), n1(256));
    else if (p == PendingAdd::AddYScaled)
        d.run("add_scaled_rms_rows", {R_, y_, w_.vec(pending_scale_), xn_, w_.vec(w)}, np, n1(nb), n1(256));
    else
        d.run("rms_rows", {R_, xn_, w_.vec(w)}, np, n1(nb), n1(256));
}

void Pass::flush_add(Dispatch& d, int nb) {
    const PendingAdd p = pending_add_;
    pending_add_ = PendingAdd::None;
    const uint32_t n = h_.d * (uint32_t)nb;
    if (p == PendingAdd::AddY) {
        add(d, R_, y_, n);
    } else if (p == PendingAdd::AddYSo) {
        const uint32_t n4 = n / 4;
        if (n % 4 == 0)
            d.run("add2_rows_v4", {R_, y_, so_}, u32(n4), n1(ceil_div(n4, 256)), n1(256));
        else
            add(d, y_, so_, n), add(d, R_, y_, n);
    } else if (p == PendingAdd::AddYScaled) {
        const uint32_t n4 = n / 4;
        if (n % 4 == 0)
            d.run("add_scaled_rows_v4", {R_, y_, w_.vec(pending_scale_)}, u32(n4), n1(ceil_div(n4, 256)), n1(256));
        else
            scaled(d, pending_scale_, y_, n), add(d, R_, y_, n);
    }
}

void Pass::add(Dispatch& d, const Buf& to, const Buf& from, uint32_t n) {
    if (n % 4 == 0 && to.off % 16 == 0 && from.off % 16 == 0) {
        const uint32_t n4 = n / 4;
        d.run("add_rows_v4", {to, from}, u32(n4), n1(ceil_div(n4, 256)), n1(256));
    } else {
        d.run("add_rows", {to, from}, u32(n), n1(ceil_div(n, 256)), n1(256));
    }
}

void Pass::relu_sq(Dispatch& d, const Buf& x, uint32_t n) {
    if (n % 4 == 0 && x.off % 16 == 0) {
        const uint32_t n4 = n / 4;
        d.run("relu_sq_v4", {x}, u32(n4), n1(ceil_div(n4, 256)), n1(256));
    } else {
        d.run("relu_sq", {x}, u32(n), n1(ceil_div(n, 256)), n1(256));
    }
}

void Pass::copy_f32(Dispatch& d, const Buf& src, const Buf& dst, uint32_t n) {
    if (n % 4 == 0 && src.off % 16 == 0 && dst.off % 16 == 0) {
        const uint32_t n4 = n / 4;
        d.run("copy_f32_v4", {src, dst}, u32(n4), n1(ceil_div(n4, 256)), n1(256));
    } else {
        d.run("copy_f32", {src, dst}, u32(n), n1(ceil_div(n, 256)), n1(256));
    }
}

void Pass::copy_floats(id<MTLComputeCommandEncoder> enc, const Buf& src, const Buf& dst, uint32_t n) {
    Dispatch d{enc, dev_};
    copy_f32(d, src, dst, n);
}

}  // namespace tona::metal::nh
