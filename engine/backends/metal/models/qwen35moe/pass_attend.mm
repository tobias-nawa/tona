// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Ornith's attention over the cache: decode by parts (kernels/attend_group.metal), prefill by slices
#include <cmath>
#include <string>

#include "backends/metal/attn_slice.h"
#include "backends/metal/kernels/params.h"
#include "backends/metal/kv_q8.h"
#include "backends/metal/models/qwen35moe/pass.h"

namespace tona::metal::q35 {

namespace {

MTLSize n1(uint64_t n) { return MTLSizeMake(n, 1, 1); }
uint64_t ceil_div(uint64_t a, uint64_t b) { return (a + b - 1) / b; }

// Dense causal attention through attend_t: blocks of 8 cells, every block selected (one bitmap row for all tokens)
constexpr uint32_t DENSE_BLOCK = 8;

}  // namespace

void Pass::attend_decode_one(Dispatch& d, int i, const AttnSlice& s) {
    const uint32_t hd = h_.head_dim, nq = h_.n_head * hd;
    const float scale = 1.0f / std::sqrt((float)hd);
    if (attn_group_ || kv_fp16_) {  // all tokens and Q heads of a KV head per part (kernels/attend_group.metal)
        const AttnGParams p{h_.n_head,   h_.n_head_kv,   hd,     (uint32_t)(s.pos + 1),
                            ATTN_GPARTS, (uint32_t)s.nb, 2 * nq, scale};
        const std::string base = gpart_kernel("attend_gpart", kv8_, kv_fp16_, attn_lazy_);
        if (attn_multi_ && s.nb > 1) {
            const uint64_t p_stride = (uint64_t)h_.n_head * ATTN_GPARTS * (hd + 2) * 4;
            for (int t0 = 0, B = 1; t0 < s.nb; t0 += B) {
                const uint32_t n0 = (uint32_t)(s.pos + t0 + 1), ps = attn_gpart_size(n0);
                B = 1;
                const int lim = std::min(attn_mb_, s.nb - t0);
                while (B < lim && attn_gpart_size(n0 + (uint32_t)B) == ps) B++;
                const AttnGParams sub{h_.n_head, h_.n_head_kv, hd, n0, ATTN_GPARTS, (uint32_t)B, 2 * nq, scale};
                const Buf qt = s.q.at((uint64_t)t0 * 2 * nq * 4), pt = attn_part_.at((uint64_t)t0 * p_stride);
                const std::string kn = B == 1 ? base : base + "_m" + std::to_string(B);
                d.run(kn, {qt, s.st->kv_k[i], s.st->kv_v[i], pt}, sub,
                      MTLSizeMake(attn_gparts_of(sub), h_.n_head_kv, 1), n1(32ull * (h_.n_head / h_.n_head_kv)));
            }
        } else {
            d.run(base, {s.q, s.st->kv_k[i], s.st->kv_v[i], attn_part_}, p,
                  MTLSizeMake(attn_gparts_of(p), h_.n_head_kv, s.nb), n1(32ull * (h_.n_head / h_.n_head_kv)));
        }
        bar(d);
        d.run("attend_gjoin", {s.q, attn_part_, s.out}, p, MTLSizeMake(h_.n_head, s.nb, 1), n1(256));
        return;
    }
    for (int t = 0; t < s.nb; t++) {
        if (t > 0) bar(d);
        const AttnDParams p{h_.n_head, h_.n_head_kv, hd, (uint32_t)(s.pos + t + 1), parts_cap_, scale};
        const Buf qt = s.q.at((uint64_t)t * 2 * nq * 4);
        d.run("attend_dpart", {qt, s.st->kv_k[i], s.st->kv_v[i], attn_part_}, p,
              MTLSizeMake(ceil_div(p.ncells, ATTN_PART), h_.n_head, 1), n1(256));
        bar(d);
        d.run("attend_djoin", {qt, attn_part_, s.out.at((uint64_t)t * nq * 4)}, p, n1(h_.n_head), n1(256));
    }
}

void Pass::attend_decode(Dispatch& d, int i, State& st, const PassIn& in) {
    if (in.n_batch == 0) return attend_decode_one(d, i, {&st, in.pos, in.nb, qfull_, o_});
    const uint64_t nq = (uint64_t)h_.n_head * h_.head_dim;
    for (int j = 0; j < in.n_batch; j++) {
        if (j > 0) bar(d);
        const BatchSlot& b = in.batch[j];
        attend_decode_one(
            d, i, {b.st, b.pos, b.nb, qfull_.at((uint64_t)b.row0 * 2 * nq * 4), o_.at((uint64_t)b.row0 * nq * 4)});
    }
}

void Pass::attend_prefill(Dispatch& d, int i, State& st, const PassIn& in) {
    const uint32_t hd = h_.head_dim, nq = h_.n_head * hd, group = h_.n_head / h_.n_head_kv;
    if (prefill_tiled_ || kv_fp16_) {
        AttnPParams p{
            h_.n_head, h_.n_head_kv, hd, 2 * nq, nq, (uint32_t)in.pos, 0, (uint32_t)in.nb, 1.0f / std::sqrt((float)hd)};
        const std::string kn = kv8_       ? "attend_prefill_256_g_q8"
                               : kv_fp16_ ? "attend_prefill_256_g_f16"
                                          : "attend_prefill_256_g";
        for_each_attn_slice(
            attn_sizer_, (uint64_t)in.pos, (uint32_t)in.nb,
            [&](const char* n, uint64_t ap, uint32_t at) { attend_pos = ap, attend_tok = at, part(d, n); },
            [&](uint32_t t, uint32_t sl) {
                p.t_base = t;
                d.run(kn, {qfull_, st.kv_k[i], st.kv_v[i], o_}, p,
                      MTLSizeMake(ceil_div(sl, 8), h_.n_head_kv, ceil_div(group, 8)), n1(512));
            });
        return;
    }
    const float inv = 1.0f / std::sqrt((float)hd);
    AttnTParams p{h_.n_head, h_.n_head_kv, hd, 2 * nq, nq, DENSE_BLOCK, (uint32_t)in.pos, (uint32_t)in.nb, 0, 0, inv};
    for_each_attn_slice(
        attn_sizer_, (uint64_t)in.pos, (uint32_t)in.nb,
        [&](const char* n, uint64_t ap, uint32_t at) { attend_pos = ap, attend_tok = at, part(d, n); },
        [&](uint32_t t, uint32_t sl) {
            p.t_base = t;
            d.run("attend_t", {qfull_, st.kv_k[i], st.kv_v[i], bits_, o_}, p,
                  MTLSizeMake(ceil_div(sl, 8), h_.n_head_kv, group), n1(128));
        });
}

}  // namespace tona::metal::q35
