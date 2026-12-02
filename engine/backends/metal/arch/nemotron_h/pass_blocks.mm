// The three block kinds of a nemotron_h_moe pass: Mamba-2, attention and the latent MoE (pass.h)
#include <algorithm>
#include <cmath>

#include "backends/metal/arch/nemotron_h/pass.h"
#include "backends/metal/kernels/params.h"

namespace tona::metal::nh {

namespace {

MTLSize n1(uint64_t n) { return MTLSizeMake(n, 1, 1); }
uint64_t ceil_div(uint64_t a, uint64_t b) { return (a + b - 1) / b; }

}  // namespace

// A decode pass writes its in_proj rows into st.keep_zx, so commit(m < nb) can replay conv and scan (replay_ssm)
void Pass::mamba2(Dispatch& d, const NemotronLayer& L, int i, State& st, int nb) {
    const Mamba2Weights& w = L.ssm;
    const Buf zx = !gemm_ && nb <= BMAX ? st.keep_zx[i] : zx_;
    mv(d, w_.mat(w.in_proj), xn_, zx, nb);
    scaled(d, w.in_scale, zx, in_dim_ * nb);
    ssm_recur(d, w, i, st.live, zx, nb);
    const M2Params p{in_dim_,      h_.ssm_inner,  conv_dim_,   h_.ssm_heads, h_.ssm_head_dim(),
                     h_.ssm_state, h_.ssm_groups, h_.ssm_conv, (uint32_t)nb, h_.rms_eps};
    d.run("m2_gate_norm", {ys_, zx, w_.vec(w.norm)}, p, MTLSizeMake(h_.ssm_groups, nb, 1), n1(256));
    mv(d, w_.mat(w.out_proj), ys_, y_, nb);
    scaled(d, w.out_scale, y_, h_.d * nb);
}

void Pass::ssm_recur(Dispatch& d, const Mamba2Weights& w, int i, Recurrent& r, const Buf& zx, int nb) {
    const M2Params p{in_dim_,      h_.ssm_inner,  conv_dim_,   h_.ssm_heads, h_.ssm_head_dim(),
                     h_.ssm_state, h_.ssm_groups, h_.ssm_conv, (uint32_t)nb, h_.rms_eps};
    d.run("m2_conv", {zx, r.win[i], w_.vec(w.conv1d), w_.vec(w.conv1d_bias), xbc_}, p, n1(ceil_div(conv_dim_, 256)),
          n1(256));
    d.run("m2_scan", {r.state[i], xbc_, zx, w_.vec(w.dt_bias), w_.vec(w.a), w_.vec(w.dskip), ys_}, p,
          MTLSizeMake(h_.ssm_head_dim() / 8, h_.ssm_heads, 1), n1(256));
}

void Pass::replay_ssm(id<MTLComputeCommandEncoder> enc, State& st, int m) {
    Dispatch d{enc, dev_};
    gemm_ = false;
    for (uint32_t l = 0; l < h_.n_layer; l++) {
        const NemotronLayer& L = m_.layers()[l];
        if (L.kind != BoltBlockKind::Mamba2) continue;
        const int i = slot_of_layer_[l];
        ssm_recur(d, L.ssm, i, st.live, st.keep_zx[i], m);
    }
}

// K and V of the nb tokens join the cache first, then Q attends over every position up to its own
void Pass::attention(Dispatch& d, const NemotronLayer& L, int i, State& st, const PassIn& in) {
    const GatedAttentionWeights& w = L.attn;
    const uint32_t hd = h_.head_dim, nkv = L.n_kv, nh = h_.n_head, nq = nh * hd, nb = in.nb;
    const float scale = 1.0f / std::sqrt((float)hd);
    const uint64_t at = (uint64_t)in.pos * nkv * hd * 4;
    mv(d, w_.mat(w.k), xn_, st.kv_k[i].at(at), nb);
    mv(d, w_.mat(w.v), xn_, st.kv_v[i].at(at), nb);
    mv(d, w_.mat(w.q), xn_, q_, nb);
    part(d, "attend");
    if (gemm_ && prefill_tiled_) {
        const uint32_t group = nh / nkv;
        AttnPParams p{nh, nkv, hd, nq, nq, (uint32_t)in.pos, 0, nb, scale};
        for (uint32_t t = 0; t < nb; t += ATTN_SLICE) {
            if (t > 0) part(d, "attend");
            p.t_base = t;
            d.run("attend_prefill_128", {q_, st.kv_k[i], st.kv_v[i], o_}, p,
                  MTLSizeMake(ceil_div(std::min(ATTN_SLICE, nb - t), 8), nkv, ceil_div(group, 8)), n1(256));
        }
    } else if (gemm_) {
        for (uint32_t t = 0; t < nb; t += ATTN_SLICE) {
            if (t > 0) part(d, "attend");
            const AttnFParams p{nh, nkv, hd, (uint32_t)in.pos, t, nb, scale};
            d.run("attend_flat", {q_, st.kv_k[i], st.kv_v[i], o_}, p, MTLSizeMake(std::min(ATTN_SLICE, nb - t), nkv, 1),
                  n1(uint64_t{32} * (nh / nkv)));
        }
    } else if (attn_group_) {
        // All tokens and Q heads of a KV head per part (kernels/attend_group.metal)
        const AttnGParams p{nh, nkv, hd, (uint32_t)(in.pos + 1), ATTN_GPARTS, nb, nq, scale};
        d.run("attend_gpart_plain", {q_, st.kv_k[i], st.kv_v[i], attn_part_}, p,
              MTLSizeMake(attn_gparts_of(p), nkv, nb), n1(32ull * (nh / nkv)));
        d.run("attend_gjoin_plain", {q_, attn_part_, o_}, p, MTLSizeMake(nh, nb, 1), n1(256));
    } else {
        // Per token over its positions 0 .. pos + t, split into parts of ATTN_PART (kernels/dense.metal)
        for (uint32_t t = 0; t < nb; t++) {
            const AttnDParams p{nh, nkv, hd, (uint32_t)(in.pos + t + 1), parts_cap_, scale};
            const Buf qt = q_.at((uint64_t)t * nq * 4);
            d.run("attend_dpart_plain", {qt, st.kv_k[i], st.kv_v[i], attn_part_}, p,
                  MTLSizeMake(ceil_div(p.ncells, ATTN_PART), nh, 1), n1(256));
            d.run("attend_djoin_plain", {qt, attn_part_, o_.at((uint64_t)t * nq * 4)}, p, n1(nh), n1(256));
        }
    }
    mv(d, w_.mat(w.o), o_, y_, nb);
}

// Latent MoE: the router and the shared expert read the full-width input, the routed experts its projection into
// the latent space, whose weighted sum is projected back (NemotronHOracle::moe)
void Pass::moe(Dispatch& d, const NemotronLayer& L, int nb) {
    const MoeWeights& w = L.moe;
    mv(d, w_.mat(w.router), xn_, rlogits_, nb);
    d.run("route_sig", {rlogits_, w_.vec(w.router_bias), ids_, ew_, nan_},
          RouteSParams{L.n_expert, L.n_used, h_.expert_scale}, n1(nb), n1(1024));
    mv(d, w_.mat(w.latent_down), xn_, lat_, nb);
    part(d, "experts");
    experts(d, L, nb);
    mv(d, w_.mat(w.latent_up), mixed_, y_, nb);
    mv(d, w_.mat(w.shexp_up), xn_, su_, nb);
    const uint32_t ns = h_.shexp_ff * nb;
    d.run("relu_sq", {su_}, ns, n1(ceil_div(ns, 256)), n1(256));
    mv(d, w_.mat(w.shexp_down), su_, so_, nb);
    add(d, y_, so_, h_.d * nb);
}

// One slot per (token, chosen expert) as the Ornith pass, with relu^2 between up and down and no gate
void Pass::experts(Dispatch& d, const NemotronLayer& L, int nb) {
    const MoeWeights& w = L.moe;
    const uint32_t used = L.n_used, slots = used * nb, lat = h_.latent;
    const bool grouped = gemm_ || nb > 1;  // a single token has one slot per expert
    if (grouped)
        d.run("moe_group", {ids_, goff_, perm_, glist_}, GroupParams{L.n_expert, slots, gemm_ ? 0u : mvc_.mvg_split},
              n1(1), n1(1024));
    const Groups g{goff_, perm_, glist_};
    MvConfig c = mv_config();
    c.n_used = used;
    mv_experts(d, c, w_.mat(w.up_exps), lat_, u_, {{slots, ids_, lat, used, grouped, {}}, g});
    const uint32_t n = slots * L.expert_ff;
    d.run("relu_sq", {u_}, n, n1(ceil_div(n, 256)), n1(256));
    mv_experts(d, c, w_.mat(w.down_exps), u_, eout_, {{slots, ids_, L.expert_ff, 1, grouped, {}}, g});
    d.run("moe_wsum", {eout_, ew_, mixed_}, SumParams{lat, used, (uint32_t)nb}, n1(ceil_div((uint64_t)lat * nb, 256)),
          n1(256));
}

}  // namespace tona::metal::nh
