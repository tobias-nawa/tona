// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The three block kinds of a nemotron_h_moe pass: Mamba-2, attention and the latent MoE (pass.h)
#include <algorithm>
#include <cmath>

#include "backends/metal/host_math.h"
#include "backends/metal/kernels/params.h"
#include "backends/metal/kv_q8.h"
#include "backends/metal/models/nemotron_h/pass.h"

namespace tona::metal::nh {

namespace {

MTLSize n1(uint64_t n) { return MTLSizeMake(n, 1, 1); }
uint64_t ceil_div(uint64_t a, uint64_t b) { return (a + b - 1) / b; }

}  // namespace

// A decode pass writes its in_proj rows into st.keep_zx, so commit(m < nb) can replay conv and scan (replay_ssm)
void Pass::mamba2(Dispatch& d, const NemotronLayer& L, int i, State& st, const PassIn& in) {
    const Mamba2Weights& w = L.ssm;
    const int nb = in.nb;
    const bool keep = !gemm_ && nb <= BMAX && in.n_batch == 0;
    const Buf zx = keep ? st.keep_zx[i] : zx_;
    mv(d, w_.mat(w.in_proj), xn_, zx, nb);
    scaled(d, w.in_scale, zx, in_dim_ * nb);
    if (in.n_batch == 0) {
        ssm_recur(d, w, i, st.live, in.split_backup ? st.backup : st.live, {zx, ys_, nb});
    } else {
        for (int j = 0; j < in.n_batch; j++) {
            const BatchSlot& b = in.batch[j];
            const Buf sz = zx_.at((uint64_t)b.row0 * in_dim_ * 4);
            if (b.nb > 1) copy_f32(d, sz, b.st->keep_zx[i], (uint32_t)b.nb * in_dim_);
            Recurrent& dst = (in.split_backup && b.nb > 1) ? b.st->backup : b.st->live;
            ssm_recur(d, w, i, b.st->live, dst, {sz, ys_.at((uint64_t)b.row0 * h_.ssm_inner * 4), b.nb});
        }
    }
    const M2Params p{in_dim_,      h_.ssm_inner,  conv_dim_,   h_.ssm_heads, h_.ssm_head_dim(),
                     h_.ssm_state, h_.ssm_groups, h_.ssm_conv, (uint32_t)nb, h_.rms_eps};
    d.run("m2_gate_norm", {ys_, zx, w_.vec(w.norm)}, p, MTLSizeMake(h_.ssm_groups, nb, 1), n1(256));
    mv(d, w_.mat(w.out_proj), ys_, y_, nb);
    if (fuse_add_) {
        pending_add_ = w.out_scale ? PendingAdd::AddYScaled : PendingAdd::AddY;
        pending_scale_ = w.out_scale;
    } else {
        scaled(d, w.out_scale, y_, h_.d * nb);
    }
}

void Pass::ssm_recur(Dispatch& d, const Mamba2Weights& w, int i, const Recurrent& r_in, Recurrent& r_out,
                     const SsmIn& in) {
    const M2Params p{in_dim_,      h_.ssm_inner,  conv_dim_,   h_.ssm_heads,    h_.ssm_head_dim(),
                     h_.ssm_state, h_.ssm_groups, h_.ssm_conv, (uint32_t)in.nb, h_.rms_eps};
    d.run("m2_conv", {in.zx, r_in.win[i], r_out.win[i], w_.vec(w.conv1d), w_.vec(w.conv1d_bias), xbc_}, p,
          n1(ceil_div(conv_dim_, 256)), n1(256));
    const uint32_t full = ((uint32_t)in.nb / 16u) * 16u;
    if (gemm_ && mvc_.mma && full >= 32u && h_.ssm_state == 128u && h_.ssm_head_dim() % 64u == 0u) {
        M2Params ps = p;
        ps.nb = full;
        d.run("m2_ssd_prefill",
              {r_in.state[i], r_out.state[i], xbc_, in.zx, w_.vec(w.dt_bias), w_.vec(w.a), w_.vec(w.dskip), in.out}, ps,
              MTLSizeMake(h_.ssm_head_dim() / 64u, h_.ssm_heads, 1), n1(256));
        if (full < (uint32_t)in.nb) {
            M2Params pt = p;
            pt.nb = (uint32_t)in.nb - full;
            d.run("m2_scan",
                  {r_out.state[i], r_out.state[i], xbc_.at((uint64_t)full * conv_dim_ * 4),
                   in.zx.at((uint64_t)full * in_dim_ * 4), w_.vec(w.dt_bias), w_.vec(w.a), w_.vec(w.dskip),
                   in.out.at((uint64_t)full * h_.ssm_inner * 4)},
                  pt, MTLSizeMake(h_.ssm_head_dim() / 8, h_.ssm_heads, 1), n1(256));
        }
        return;
    }
    d.run("m2_scan",
          {r_in.state[i], r_out.state[i], xbc_, in.zx, w_.vec(w.dt_bias), w_.vec(w.a), w_.vec(w.dskip), in.out}, p,
          MTLSizeMake(h_.ssm_head_dim() / 8, h_.ssm_heads, 1), n1(256));
}

void Pass::replay_ssm(id<MTLComputeCommandEncoder> enc, State& st, int m) {
    Dispatch d{enc, dev_};
    gemm_ = false;
    for (uint32_t l = 0; l < h_.n_layer; l++) {
        const NemotronLayer& L = m_.layers()[l];
        if (L.kind != BoltBlockKind::Mamba2) continue;
        const int i = slot_of_layer_[l];
        ssm_recur(d, L.ssm, i, st.live, st.live, {st.keep_zx[i], ys_, m});
    }
}

void Pass::attention_kv(Dispatch& d, const NemotronLayer& L, int i, State& st, const PassIn& in) {
    const GatedAttentionWeights& w = L.attn;
    const uint32_t row = L.n_kv * h_.head_dim, nb = in.nb;
    if (kv_fp16_) {
        mv(d, w_.mat(w.k), xn_, k_tmp_, nb);
        mv(d, w_.mat(w.v), xn_, v_tmp_, nb);
        auto pack = [&](State& dst, int64_t pos, int row0, int cnt) {
            if (kv8_) {
                const M3Kv8Params p{L.n_kv, h_.head_dim, (uint32_t)cnt, (uint32_t)pos};
                kv_q8_commit(d, k_tmp_.at((uint64_t)row0 * row * 4), dst.kv_k[i], p);
                kv_q8_commit(d, v_tmp_.at((uint64_t)row0 * row * 4), dst.kv_v[i], p);
                return;
            }
            const uint32_t n4 = ((uint32_t)cnt * row) / 4;
            d.run("f32_to_f16_v4", {k_tmp_.at((uint64_t)row0 * row * 4), dst.kv_k[i].at((uint64_t)pos * row * 2)},
                  u32(n4), n1(ceil_div(n4, 256)), n1(256));
            d.run("f32_to_f16_v4", {v_tmp_.at((uint64_t)row0 * row * 4), dst.kv_v[i].at((uint64_t)pos * row * 2)},
                  u32(n4), n1(ceil_div(n4, 256)), n1(256));
        };
        if (in.n_batch == 0) return pack(st, in.pos, 0, nb);
        for (int j = 0; j < in.n_batch; j++) pack(*in.batch[j].st, in.batch[j].pos, in.batch[j].row0, in.batch[j].nb);
        return;
    }
    if (in.n_batch == 0) {
        const uint64_t at = (uint64_t)in.pos * row * 4;
        mv(d, w_.mat(w.k), xn_, st.kv_k[i].at(at), nb);
        mv(d, w_.mat(w.v), xn_, st.kv_v[i].at(at), nb);
        return;
    }
    mv(d, w_.mat(w.k), xn_, k_tmp_, nb);
    mv(d, w_.mat(w.v), xn_, v_tmp_, nb);
    for (int j = 0; j < in.n_batch; j++) {
        const BatchSlot& b = in.batch[j];
        const uint32_t n = (uint32_t)b.nb * row;
        copy_f32(d, k_tmp_.at((uint64_t)b.row0 * row * 4), b.st->kv_k[i].at((uint64_t)b.pos * row * 4), n);
        copy_f32(d, v_tmp_.at((uint64_t)b.row0 * row * 4), b.st->kv_v[i].at((uint64_t)b.pos * row * 4), n);
    }
}

void Pass::attend_decode_one(Dispatch& d, uint32_t nkv, int i, const AttnSlice& s) {
    const uint32_t hd = h_.head_dim, nh = h_.n_head, nq = nh * hd;
    const float scale = 1.0f / std::sqrt((float)hd);
    if (attn_group_ || kv_fp16_) {
        const AttnGParams p{nh, nkv, hd, (uint32_t)(s.pos + 1), ATTN_GPARTS, (uint32_t)s.nb, nq, scale};
        const std::string base = gpart_kernel("attend_gpart_plain", kv8_, kv_fp16_, attn_lazy_);
        if (attn_multi_ && s.nb > 1) {
            const uint64_t p_stride = (uint64_t)nh * ATTN_GPARTS * (hd + 2) * 4;
            for (int t0 = 0, B = 1; t0 < s.nb; t0 += B) {
                const uint32_t n0 = (uint32_t)(s.pos + t0 + 1), ps = attn_gpart_size(n0);
                B = 1;
                const int lim = std::min(attn_mb_, s.nb - t0);
                while (B < lim && attn_gpart_size(n0 + (uint32_t)B) == ps) B++;
                const AttnGParams sub{nh, nkv, hd, n0, ATTN_GPARTS, (uint32_t)B, nq, scale};
                const Buf qt = s.q.at((uint64_t)t0 * nq * 4), pt = attn_part_.at((uint64_t)t0 * p_stride);
                const std::string kn = B == 1 ? base : base + "_m" + std::to_string(B);
                d.run(kn, {qt, s.st->kv_k[i], s.st->kv_v[i], pt}, sub, MTLSizeMake(attn_gparts_of(sub), nkv, 1),
                      n1(32ull * (nh / nkv)));
            }
        } else {
            d.run(base, {s.q, s.st->kv_k[i], s.st->kv_v[i], attn_part_}, p, MTLSizeMake(attn_gparts_of(p), nkv, s.nb),
                  n1(32ull * (nh / nkv)));
        }
        d.run("attend_gjoin_plain", {s.q, attn_part_, s.out}, p, MTLSizeMake(nh, s.nb, 1), n1(256));
        return;
    }
    for (int t = 0; t < s.nb; t++) {
        const AttnDParams p{nh, nkv, hd, (uint32_t)(s.pos + t + 1), parts_cap_, scale};
        const Buf qt = s.q.at((uint64_t)t * nq * 4);
        d.run("attend_dpart_plain", {qt, s.st->kv_k[i], s.st->kv_v[i], attn_part_}, p,
              MTLSizeMake(ceil_div(p.ncells, ATTN_PART), nh, 1), n1(256));
        d.run("attend_djoin_plain", {qt, attn_part_, s.out.at((uint64_t)t * nq * 4)}, p, n1(nh), n1(256));
    }
}

void Pass::attend_decode(Dispatch& d, uint32_t nkv, int i, State& st, const PassIn& in) {
    if (in.n_batch == 0) return attend_decode_one(d, nkv, i, {&st, in.pos, in.nb, q_, o_});
    const uint64_t nq = (uint64_t)h_.n_head * h_.head_dim;
    for (int j = 0; j < in.n_batch; j++) {
        const BatchSlot& b = in.batch[j];
        attend_decode_one(d, nkv, i,
                          {b.st, b.pos, b.nb, q_.at((uint64_t)b.row0 * nq * 4), o_.at((uint64_t)b.row0 * nq * 4)});
    }
}

// K and V of the nb tokens join the cache first, then Q attends over every position up to its own
void Pass::attention(Dispatch& d, const NemotronLayer& L, int i, State& st, const PassIn& in) {
    const GatedAttentionWeights& w = L.attn;
    const uint32_t hd = h_.head_dim, nkv = L.n_kv, nh = h_.n_head, nq = nh * hd, nb = in.nb;
    const float scale = 1.0f / std::sqrt((float)hd);
    attention_kv(d, L, i, st, in);
    mv(d, w_.mat(w.q), xn_, q_, nb);
    if (gemm_ && (prefill_tiled_ || kv_fp16_)) {
        const uint32_t group = nh / nkv;
        AttnPParams p{nh, nkv, hd, nq, nq, (uint32_t)in.pos, 0, nb, scale};
        const std::string kn = kv8_       ? "attend_prefill_128_q8"
                               : kv_fp16_ ? "attend_prefill_128_f16"
                                          : "attend_prefill_128";
        for_each_attn_slice(
            attn_sizer_, (uint64_t)in.pos, nb,
            [&](const char* n, uint64_t ap, uint32_t at) { attend_pos = ap, attend_tok = at, part(d, n); },
            [&](uint32_t t, uint32_t sl) {
                p.t_base = t;
                d.run(kn, {q_, st.kv_k[i], st.kv_v[i], o_}, p, MTLSizeMake(ceil_div(sl, 8), nkv, ceil_div(group, 8)),
                      n1(256));
            });
    } else if (gemm_) {
        for_each_attn_slice(
            attn_sizer_, (uint64_t)in.pos, nb,
            [&](const char* n, uint64_t ap, uint32_t at) { attend_pos = ap, attend_tok = at, part(d, n); },
            [&](uint32_t t, uint32_t sl) {
                const AttnFParams p{nh, nkv, hd, (uint32_t)in.pos, t, nb, scale};
                d.run("attend_flat", {q_, st.kv_k[i], st.kv_v[i], o_}, p, MTLSizeMake(sl, nkv, 1),
                      n1(uint64_t{32} * (nh / nkv)));
            });
    } else {
        attend_decode(d, nkv, i, st, in);
    }
    mv(d, w_.mat(w.o), o_, y_, nb);
    if (fuse_add_) pending_add_ = PendingAdd::AddY;
}

// Latent MoE: the router and the shared expert read the full-width input, the routed experts its projection into
// the latent space, whose weighted sum is projected back (NemotronHOracle::moe)
void Pass::moe(Dispatch& d, const NemotronLayer& L, int nb) {
    const MoeWeights& w = L.moe;
    mv(d, w_.mat(w.router), xn_, rlogits_, nb);
    const uint32_t rtg = L.n_expert <= 256 ? 256u : 1024u;
    d.run("route_sig", {rlogits_, w_.vec(w.router_bias), ids_, ew_, nan_},
          RouteSParams{L.n_expert, L.n_used, h_.expert_scale}, n1(nb), n1(rtg));
    mv(d, w_.mat(w.latent_down), xn_, lat_, nb);
    part(d, "experts");
    experts(d, L, nb);
    mv(d, w_.mat(w.latent_up), mixed_, y_, nb);
    mv(d, w_.mat(w.shexp_up), xn_, su_, nb);
    relu_sq(d, su_, h_.shexp_ff * nb);
    mv(d, w_.mat(w.shexp_down), su_, so_, nb);
    if (fuse_add_)
        pending_add_ = PendingAdd::AddYSo;
    else
        add(d, y_, so_, h_.d * nb);
}

// One slot per (token, chosen expert) as the Ornith pass, with relu^2 between up and down and no gate
void Pass::experts(Dispatch& d, const NemotronLayer& L, int nb) {
    const MoeWeights& w = L.moe;
    const uint32_t used = L.n_used, slots = used * nb, lat = h_.latent;
    const bool grouped = gemm_ || nb > 1;  // a single token has one slot per expert
    const uint32_t gsplit = gemm_ ? gemm_moe_split(slots, L.n_expert) : 0u;
    if (grouped)
        d.run(moe_group_fast_ ? "moe_group_fast" : "moe_group", {ids_, goff_, perm_, glist_},
              GroupParams{L.n_expert, slots, gemm_ ? gsplit : mvc_.mvg_split}, n1(1), n1(1024));
    const Groups g{goff_, perm_, glist_};
    MvConfig c = mv_config();
    c.n_used = used, c.gemm_split = gsplit;
    mv_experts(d, c, w_.mat(w.up_exps), lat_, u_, {{slots, ids_, lat, used, grouped, {}}, g});
    relu_sq(d, u_, slots * L.expert_ff);
    mv_experts(d, c, w_.mat(w.down_exps), u_, eout_, {{slots, ids_, L.expert_ff, 1, grouped, {}}, g});
    if (lat % 4 == 0) {
        const uint32_t n4 = (lat / 4) * (uint32_t)nb;
        d.run("moe_wsum_v4", {eout_, ew_, mixed_}, SumParams{lat, used, (uint32_t)nb}, n1(ceil_div(n4, 256)), n1(256));
    } else {
        d.run("moe_wsum", {eout_, ew_, mixed_}, SumParams{lat, used, (uint32_t)nb},
              n1(ceil_div((uint64_t)lat * nb, 256)), n1(256));
    }
}

}  // namespace tona::metal::nh
