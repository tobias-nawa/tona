#include "backends/metal/arch/qwen35moe/pass.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "backends/metal/host_math.h"
#include "backends/metal/kernels/params.h"
#include "backends/metal/pass.h"

namespace tona::metal::q35 {

namespace {

MTLSize n1(uint64_t n) { return MTLSizeMake(n, 1, 1); }
uint64_t ceil_div(uint64_t a, uint64_t b) { return (a + b - 1) / b; }

void check_shapes(const Qwen35Hparams& h) {
    if (h.dn_head_dim != 128) throw std::runtime_error("Metal: DeltaNet head dim must be 128");
    if (h.n_expert > 1024) throw std::runtime_error("Metal: more than 1024 experts");
    // attend_t (kernels/qsa_prefill.metal) holds head dim 256; attend_dpart reads float4 rows of whole simdgroups
    if (h.head_dim != 256) throw std::runtime_error("Metal: qwen35moe attention needs head dim 256");
    if (h.n_head % h.n_head_kv) throw std::runtime_error("Metal: Q heads not a multiple of the KV heads");
}

// Dense causal attention through attend_t: blocks of 8 cells, every block selected (one bitmap row for all tokens)
constexpr uint32_t DENSE_BLOCK = 8;

}  // namespace

Pass::Pass(Device& dev, Weights& w, const Qwen35MoeModel& m, int64_t max_ctx, int cap, bool mtp)
    : dev_(dev), w_(w), m_(m), h_(m.hp()), max_ctx_(max_ctx), cap_(std::max(cap, BMAX)) {
    const Qwen35Hparams& h = h_;
    check_shapes(h);
    const DeltaNetDims D = h.deltanet();
    const uint64_t d = h.d, vd = D.v_dim(), ch = 2 * D.k_dim() + vd, nq = (uint64_t)h.n_head * h.head_dim;
    const uint64_t used = h.n_expert_used;
    mvc_ = {false,   mma_from_env(), mma_tokens_from_env(), mv5_from_env(), mvg_split_from_env(),
            h.vocab, h.n_expert_used};
    auto per_token = [&](uint64_t n) { return dev.floats(n * cap_); };
    R_ = per_token(d), xn_ = per_token(d), y_ = per_token(d);
    qkv_ = per_token(ch), z_ = per_token(vd), alpha_ = per_token(h.dn_v_heads), beta_ = per_token(h.dn_v_heads);
    conv_ = per_token(ch), o_ = per_token(std::max(vd, nq)), qfull_ = per_token(2 * nq);
    rlogits_ = per_token(h.n_expert), ids_ = per_token(used), ew_ = per_token(used);
    g_ = per_token(used * h.expert_ff), u_ = per_token(used * h.expert_ff), eout_ = per_token(used * d);
    sg_ = per_token(h.shexp_ff), su_ = per_token(h.shexp_ff), so_ = per_token(d), gd_ = per_token(1);
    tok_ = per_token(1), cs_pos_ = per_token(h.rope_dims), nan_ = dev.floats(1);
    goff_ = dev.floats(h.n_expert + 1), perm_ = per_token(used), glist_ = per_token(used);
    attn_group_ = attn_group_from_env();
    prefill_tiled_ = prefill_tiled_from_env();
    parts_cap_ = (uint32_t)ceil_div(max_ctx, ATTN_PART);
    // The old kernel's parts of one token, or ATTN_GPARTS per token of a pass for attend_gpart
    attn_part_ = dev.floats((uint64_t)h.n_head * std::max<uint64_t>(parts_cap_, (uint64_t)BMAX * ATTN_GPARTS) *
                            (h.head_dim + 2));
    bits_ = dev.floats(max_ctx / DENSE_BLOCK / 32 + 2);
    std::memset(bits_.b.contents, 0xff, bits_.b.length);
    int n_dn = 0, n_attn = 0;
    for (uint32_t l = 0; l < h.n_layer; l++) slot_of_layer_.push_back(h.is_attn(l) ? n_attn++ : n_dn++);
    if (!mtp) return;
    mtp_kv_ = n_attn;
    mb_.e = per_token(d), mb_.hin = per_token(d), mb_.x = per_token(2 * d), mb_.R = per_token(d);
}

State Pass::make_state() {
    const Qwen35Hparams& h = h_;
    const DeltaNetDims D = h.deltanet();
    const uint64_t ch = 2 * D.k_dim() + D.v_dim(), nkv = (uint64_t)h.n_head_kv * h.head_dim;
    State s;
    for (uint32_t l = 0; l < h.n_layer; l++) {
        if (h.is_attn(l)) {
            // Slack for the prefill tiles: attend_t reads K and V in windows of 8 cells (seq.mm)
            s.kv_k.push_back(dev_.floats((max_ctx_ + 8) * nkv));
            s.kv_v.push_back(dev_.floats((max_ctx_ + 8) * nkv));
            continue;
        }
        for (Recurrent* r : {&s.live, &s.backup, &s.saved}) {
            r->state.push_back(dev_.floats((uint64_t)h.dn_v_heads * 128 * 128));
            r->win.push_back(dev_.floats((uint64_t)(h.dn_conv - 1) * ch));
        }
        s.keep_qkv.push_back(dev_.floats((uint64_t)BMAX * ch));
        s.keep_alpha.push_back(dev_.floats((uint64_t)BMAX * h.dn_v_heads));
        s.keep_beta.push_back(dev_.floats((uint64_t)BMAX * h.dn_v_heads));
    }
    if (mtp_kv_ >= 0) {
        s.kv_k.push_back(dev_.floats((max_ctx_ + 8) * nkv));
        s.kv_v.push_back(dev_.floats((max_ctx_ + 8) * nkv));
    }
    return s;
}

void Pass::write_positions(int64_t pos, int nb) {
    for (int t = 0; t < nb; t++) {
        const auto cs = rope_table(h_.rope_dims, pos + t, h_.rope_base);
        std::copy(cs.begin(), cs.end(), cs_pos_.f32() + (size_t)t * h_.rope_dims);
    }
    nan_.i32()[0] = 0;
}

void Pass::begin(id<MTLComputeCommandEncoder> enc, const PassIn& in) {
    if (in.nb < 1 || in.nb > (in.prefill ? cap_ : BMAX)) throw std::logic_error("Metal: pass width out of range");
    if (in.pos + in.nb > max_ctx_) throw std::runtime_error("Metal: context full");
    gemm_ = in.prefill;
    for (int t = 0; t < in.nb; t++) tok_.i32()[t] = in.tokens[t];
    write_positions(in.pos, in.nb);
    Dispatch d{enc, dev_};
    const Mat te = w_.mat(m_.tok_embd());
    d.run("gather_" + te.kernel_type, {te.w, tok_, R_}, GatherParams{h_.d, te.row_bytes, 1},
          MTLSizeMake(ceil_div(h_.d / 8, 64), in.nb, 1), MTLSizeMake(64, 1, 1));
}

void Pass::layer(id<MTLComputeCommandEncoder> enc, State& st, const PassIn& in, uint32_t l) {
    Dispatch d{enc, dev_};
    const Qwen35Layer& L = m_.layers()[l];
    norm(d, L.attn_norm, xn_, in.nb);
    if (h_.is_attn(l))
        attention(d, L, slot_of_layer_[l], st, in);
    else
        deltanet(d, L, slot_of_layer_[l], st, in.nb);
    add(d, in.nb);
    norm(d, L.post_attn_norm, xn_, in.nb);
    moe(d, L.moe, in.nb);
    add(d, in.nb);
}

// The final norm always runs, so that head() can read it after a prefill without logits
void Pass::finish(id<MTLComputeCommandEncoder> enc, const PassIn& in) {
    Dispatch d{enc, dev_};
    norm(d, m_.output_norm(), xn_, in.nb);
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

void Pass::norm(Dispatch& d, T w, const Buf& out, int nb) {
    const uint32_t n = h_.d;
    d.run("rms_rows", {R_, out, w_.vec(w)}, NormParams{n, n, n, n, 1, 1, h_.rms_eps, 1.0f}, n1(nb), n1(256));
}

void Pass::add(Dispatch& d, int nb) {
    const uint32_t n = h_.d * nb;
    d.run("add_rows", {R_, y_}, n, n1(ceil_div(n, 256)), n1(256));
}

// A decode pass keeps the recurrence's inputs per layer (st.keep_*), so commit(m < nb) can replay it (replay_dn)
void Pass::deltanet(Dispatch& d, const Qwen35Layer& L, int i, State& st, int nb) {
    const DeltaNetDims D = h_.deltanet();
    const uint32_t nv = h_.dn_v_heads;
    const bool keep = !gemm_ && nb <= BMAX;
    const DnIn in{keep ? st.keep_qkv[i] : qkv_, keep ? st.keep_alpha[i] : alpha_, keep ? st.keep_beta[i] : beta_, nb};
    const DnParams p{(uint32_t)(2 * D.k_dim() + D.v_dim()), h_.dn_conv, h_.dn_k_heads, nv, (uint32_t)nb, h_.rms_eps};
    mv(d, w_.mat(L.dn.qkv), xn_, in.qkv, nb);
    mv(d, w_.mat(L.dn.gate), xn_, z_, nb);
    mv(d, w_.mat(L.dn.beta), xn_, in.beta, nb);
    mv(d, w_.mat(L.dn.alpha), xn_, in.alpha, nb);
    dn_recur(d, L.dn, i, st.live, in);
    d.run("dn_out_silu", {o_, z_, w_.vec(L.dn.ssm_norm)}, p, n1((uint64_t)nv * nb), n1(256));
    mv(d, w_.mat(L.dn.ssm_out), o_, y_, nb);
}

void Pass::dn_recur(Dispatch& d, const DeltaNetWeights& w, int i, Recurrent& r, const DnIn& in) {
    const DeltaNetDims D = h_.deltanet();
    const uint32_t nv = h_.dn_v_heads;
    const DnParams p{(uint32_t)(2 * D.k_dim() + D.v_dim()), h_.dn_conv, h_.dn_k_heads, nv, (uint32_t)in.nb, h_.rms_eps};
    d.run("dn_conv", {in.qkv, r.win[i], w_.vec(w.conv1d), conv_}, p, n1(ceil_div(p.ch, 256)), n1(256));
    d.run("dn_l2", {conv_}, p, n1(2ull * h_.dn_k_heads * in.nb), n1(256));
    d.run("dn_step", {r.state[i], conv_, in.alpha, in.beta, w_.vec(w.dt_bias), w_.vec(w.a), o_}, p,
          MTLSizeMake(4, nv, 1), n1(128));
}

void Pass::replay_dn(id<MTLComputeCommandEncoder> enc, State& st, int m) {
    Dispatch d{enc, dev_};
    gemm_ = false;
    for (uint32_t l = 0; l < h_.n_layer; l++) {
        if (h_.is_attn(l)) continue;
        const int i = slot_of_layer_[l];
        dn_recur(d, m_.layers()[l].dn, i, st.live, DnIn{st.keep_qkv[i], st.keep_alpha[i], st.keep_beta[i], m});
    }
}

// K and V of the nb tokens join the cache first, then Q with its gate attends over every position up to its own
void Pass::attention(Dispatch& d, const Qwen35Layer& L, int i, State& st, const PassIn& in) {
    const GatedAttentionWeights& w = L.attn;
    const uint32_t hd = h_.head_dim, nq = h_.n_head * hd, nb = in.nb;
    attention_kv(d, w, i, st, in);
    mv(d, w_.mat(w.q), xn_, qfull_, nb);
    d.run("norm_rope", {qfull_, w_.vec(w.q_norm), cs_pos_},
          NormRopeParams{hd, 2 * hd, h_.rope_dims, h_.n_head, 2 * nq, h_.rms_eps}, n1((uint64_t)h_.n_head * nb),
          n1(256));
    part(d, "attend");
    if (gemm_)
        attend_prefill(d, i, st, in);
    else
        attend_decode(d, i, st, in);
    mv(d, w_.mat(w.o), o_, y_, nb);
}

void Pass::attention_kv(Dispatch& d, const GatedAttentionWeights& w, int i, State& st, const PassIn& in) {
    const uint32_t hd = h_.head_dim, nkv = h_.n_head_kv, nb = in.nb;
    const uint64_t at = (uint64_t)in.pos * nkv * hd * 4;
    mv(d, w_.mat(w.k), xn_, st.kv_k[i].at(at), nb);
    d.run("norm_rope", {st.kv_k[i].at(at), w_.vec(w.k_norm), cs_pos_},
          NormRopeParams{hd, hd, h_.rope_dims, nkv, nkv * hd, h_.rms_eps}, n1((uint64_t)nkv * nb), n1(256));
    mv(d, w_.mat(w.v), xn_, st.kv_v[i].at(at), nb);
}

// Per token over its positions 0 .. pos + t, split into parts of ATTN_PART (flash-decoding, as attend_part)
void Pass::attend_decode(Dispatch& d, int i, State& st, const PassIn& in) {
    const uint32_t hd = h_.head_dim, nq = h_.n_head * hd;
    if (attn_group_) {  // all tokens and Q heads of a KV head per part (kernels/attend_group.metal)
        const uint32_t c0 = (uint32_t)(in.pos + 1), nb = (uint32_t)in.nb;
        const AttnGParams p{h_.n_head, h_.n_head_kv, hd, c0, ATTN_GPARTS, nb, 2 * nq, 1.0f / std::sqrt((float)hd)};
        d.run("attend_gpart", {qfull_, st.kv_k[i], st.kv_v[i], attn_part_}, p,
              MTLSizeMake(attn_gparts_of(p), h_.n_head_kv, in.nb), n1(32ull * (h_.n_head / h_.n_head_kv)));
        d.run("attend_gjoin", {qfull_, attn_part_, o_}, p, MTLSizeMake(h_.n_head, in.nb, 1), n1(256));
        return;
    }
    for (int t = 0; t < in.nb; t++) {
        const AttnDParams p{
            h_.n_head, h_.n_head_kv, hd, (uint32_t)(in.pos + t + 1), parts_cap_, 1.0f / std::sqrt((float)hd)};
        const Buf qt = qfull_.at((uint64_t)t * 2 * nq * 4);
        d.run("attend_dpart", {qt, st.kv_k[i], st.kv_v[i], attn_part_}, p,
              MTLSizeMake(ceil_div(p.ncells, ATTN_PART), h_.n_head, 1), n1(256));
        d.run("attend_djoin", {qt, attn_part_, o_.at((uint64_t)t * nq * 4)}, p, n1(h_.n_head), n1(256));
    }
}

// Tiled dense causal prefill attention (attend_prefill_256_g), or fallback attend_t when TONA_METAL_PREFILL_TILED=0
void Pass::attend_prefill(Dispatch& d, int i, State& st, const PassIn& in) {
    const uint32_t hd = h_.head_dim, nq = h_.n_head * hd, group = h_.n_head / h_.n_head_kv;
    if (prefill_tiled_) {
        AttnPParams p{
            h_.n_head, h_.n_head_kv, hd, 2 * nq, nq, (uint32_t)in.pos, 0, (uint32_t)in.nb, 1.0f / std::sqrt((float)hd)};
        for (uint32_t t = 0; t < (uint32_t)in.nb; t += ATTN_SLICE) {
            if (t > 0) part(d, "attend");
            p.t_base = t;
            d.run("attend_prefill_256_g", {qfull_, st.kv_k[i], st.kv_v[i], o_}, p,
                  MTLSizeMake(ceil_div(std::min<uint32_t>(ATTN_SLICE, in.nb - t), 8), h_.n_head_kv, ceil_div(group, 8)),
                  n1(512));
        }
        return;
    }
    AttnTParams p{h_.n_head,
                  h_.n_head_kv,
                  hd,
                  2 * nq,
                  nq,
                  DENSE_BLOCK,
                  (uint32_t)in.pos,
                  (uint32_t)in.nb,
                  0,
                  0,
                  1.0f / std::sqrt((float)hd)};
    for (uint32_t t = 0; t < (uint32_t)in.nb; t += ATTN_SLICE) {
        if (t > 0) part(d, "attend");
        p.t_base = t;
        d.run("attend_t", {qfull_, st.kv_k[i], st.kv_v[i], bits_, o_}, p,
              MTLSizeMake(ceil_div(std::min<uint32_t>(ATTN_SLICE, in.nb - t), 8), h_.n_head_kv, group), n1(128));
    }
}

// Routed experts, one slot per (token, chosen expert), then the shared expert and the weighted sum (as the Coder's
// Pass::moe without the arena: Ornith's 21.7 GB fit the working set)
void Pass::moe(Dispatch& d, const MoeWeights& w, int nb) {
    const Mat router = w_.mat(w.router);
    const uint32_t used = h_.n_expert_used, slots = used * nb, n_expert = router.rows;
    mv(d, router, xn_, rlogits_, nb);
    d.run("route", {rlogits_, ids_, ew_, nan_}, RouteParams{n_expert, used}, n1(nb), n1(1024));
    part(d, "experts");
    const bool grouped = gemm_ || nb > 1;  // a single token has one slot per expert
    if (grouped)
        d.run("moe_group", {ids_, goff_, perm_, glist_}, GroupParams{n_expert, slots, gemm_ ? 0u : mvc_.mvg_split},
              n1(1), n1(1024));
    const Groups g{goff_, perm_, glist_};
    const MvConfig c = mv_config();
    mv_experts(d, c, w_.mat(w.gate_exps), xn_, g_, {{slots, ids_, h_.d, used, grouped, {}}, g});
    mv_experts(d, c, w_.mat(w.up_exps), xn_, u_, {{slots, ids_, h_.d, used, grouped, {}}, g});
    const uint32_t n = slots * h_.expert_ff;
    d.run("swiglu", {g_, u_}, n, n1(ceil_div(n, 256)), n1(256));
    mv_experts(d, c, w_.mat(w.down_exps), g_, eout_, {{slots, ids_, h_.expert_ff, 1, grouped, {}}, g});
    shared_expert(d, w, nb);
    d.run("moe_sum", {eout_, ew_, so_, gd_, y_}, SumParams{h_.d, used, (uint32_t)nb},
          n1(ceil_div((uint64_t)h_.d * nb, 256)), n1(256));
}

void Pass::shared_expert(Dispatch& d, const MoeWeights& w, int nb) {
    mv(d, w_.mat(w.shexp_gate), xn_, sg_, nb);
    mv(d, w_.mat(w.shexp_up), xn_, su_, nb);
    const uint32_t ns = h_.shexp_ff * nb;
    d.run("swiglu", {sg_, su_}, ns, n1(ceil_div(ns, 256)), n1(256));
    mv(d, w_.mat(w.shexp_down), sg_, so_, nb);
    mv(d, w_.mat(w.shexp_gate_inp), xn_, gd_, nb);
}

}  // namespace tona::metal::q35
