// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/metal/models/qwen4exp/pass.h"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "backends/metal/gpu_gaps.h"
#include "backends/metal/guards.h"
#include "backends/metal/host_math.h"
#include "backends/metal/kernels/params.h"
#include "backends/metal/models/qwen4exp/shape_check.h"
#include "gguf/quant.h"
#include "models/qwen4exp/ple.h"
#include "models/qwen4exp/ple_prefetch.h"

namespace tona::metal {

namespace {

MTLSize n1(uint64_t n) { return MTLSizeMake(n, 1, 1); }
uint64_t ceil_div(uint64_t a, uint64_t b) { return (a + b - 1) / b; }

}  // namespace

Pass::Pass(Device& dev, Weights& w, const Qwen4ExpModel& m, const MtpHead* mtp, int64_t max_ctx, int cap)
    : dev_(dev), w_(w), m_(m), h_(m.hp()), mtp_(mtp), max_ctx_(max_ctx), cap_(std::max(cap, BMAX)) {
    const Hparams& h = h_;
    check_qwen4exp_shapes(h);
    if (mtp) check_qwen4exp_mtp_shapes(h, {mtp->n_expert, mtp->n_used, mtp->rope_base});
    ple_ = w.mat(m.ple_embd());
    const uint64_t d = h.d, hc = h.n_hc, vd = h.dn_v_dim(), ch = 2 * (uint64_t)h.dn_k_dim() + vd;
    const uint64_t nq = (uint64_t)h.n_head * h.head_dim, used = h.n_expert_used;
    cell_cap_ = h.idx_top_k / h.idx_block * h.idx_block + h.idx_block;
    pool_cap_ = (uint32_t)ceil_div(max_ctx / h.idx_block + 1, 32) * 32;
    attn_part_ = dev.floats((uint64_t)h.n_head * ATTN_PARTS * (h.head_dim + 2));
    // Default 2: 27 to 28 tok/s against 23 without and 24 with =1 (2026-11-15-mac-coder-arena.md); 0 turns it off
    const int64_t ahead = w.arena() ? env::integer("TONA_METAL_ARENA_AHEAD", 2) : 0;
    if (ahead > 0) {
        const int64_t max_ahead = std::min<int64_t>(32, h.n_expert);
        ahead_k_ = (uint32_t)std::clamp<int64_t>(env::integer("TONA_METAL_ARENA_AHEAD_K", (int64_t)used), 1, max_ahead);
        ahead_logits_ = dev.floats((uint64_t)BMAX * h.n_expert), ahead_ids_ = dev.floats((uint64_t)BMAX * ahead_k_);
        ahead_ew_ = dev.floats((uint64_t)BMAX * ahead_k_), ahead_nan_ = dev.floats(1);
        if (ahead == 2)
            ahead_hc_ = {dev.floats((uint64_t)BMAX * hc * d), dev.floats((uint64_t)BMAX * h.hc_rank),
                         dev.floats((uint64_t)BMAX * hc * d), dev.floats((uint64_t)BMAX * d)};
    }
    auto per_token = [&](uint64_t n) { return dev.floats(n * cap_); };
    // +16 tail-tile slack rows for 8x8/16x8 simdgroup prefill loads
    auto per_token_tile = [&](uint64_t n) { return dev.floats(n * (uint64_t)(cap_ + 16)); };
    s_ = {per_token(hc * d),
          per_token(hc * d),
          per_token(h.hc_rank),
          per_token(hc * d),
          per_token(d),
          per_token(hc),
          per_token(d),
          per_token(ch),
          per_token(vd),
          per_token(h.dn_v_heads),
          per_token(h.dn_v_heads),
          per_token(ch),
          per_token_tile(std::max(vd, nq)),
          per_token_tile(2 * nq),
          per_token_tile((uint64_t)h.idx_heads * h.idx_dim),
          dev.floats(max_ctx / h.idx_block + 1),
          per_token(cell_cap_),
          per_token(std::max(h.n_expert, mtp ? mtp->n_expert : 0)),
          per_token(used),
          per_token(used),
          per_token(used * h.expert_ff),
          per_token(used * h.expert_ff),
          per_token(used * d),
          per_token(h.shexp_ff),
          per_token(h.shexp_ff),
          per_token(d),
          per_token(1),
          per_token(d),
          per_token(hc * d),
          per_token(d),
          per_token(h.rope_dims),
          per_token(h.rope_dims),
          per_token(1),
          per_token(h.ple_heads),
          dev.floats(1),
          dev.floats(std::max(h.n_expert, mtp ? mtp->n_expert : 0) + 1),
          per_token(used),
          per_token(pool_cap_),
          per_token(pool_cap_ / 32),
          per_token((uint64_t)h.ple_heads * ceil_div(ple_.row_bytes, 4)),
          per_token(used),
          dev.floats((uint64_t)(kv_fp16_ ? cap_ : BMAX) * h.n_head_kv * h.head_dim),
          dev.floats((uint64_t)(kv_fp16_ ? cap_ : BMAX) * h.n_head_kv * h.head_dim),
          per_token(h.idx_dim)};
    int n_dn = 0, n_qsa = 0;
    for (uint32_t l = 0; l < h.n_layer; l++) slot_of_layer_.push_back(h.is_qsa(l) ? n_qsa++ : n_dn++);
    mb_.slot = n_qsa;
    if (mtp) mtp_init(*mtp);
    // A chunk's rows once more: 2048 tokens x 16 heads x 72 bytes (IQ4_NL) = 2.4 MB for Qwen4, allocated before the
    // arena plans its budget, so it counts there
    if (cap_ > BMAX && ple_ahead_from_env())
        ple_ahead_ = std::make_unique<PleAhead>(dev.floats((uint64_t)cap_ * h.ple_heads * ceil_div(ple_.row_bytes, 4)));
}

std::vector<float> Pass::rope_at(int64_t p, int64_t rope_delta, const backend::ImageRows* image_rows) const {
    if (image_rows && p >= 0 && static_cast<size_t>(p) < image_rows->rope.size()) {
        const backend::RopePos& rp = image_rows->rope[static_cast<size_t>(p)];
        return mrope_table(h_.rope_dims, rp.t, rp.h, rp.w, h_.rope_base);
    }
    return rope_table(h_.rope_dims, p + rope_delta, h_.rope_base);
}

// Per token of one slot: RoPE table, the tail of its indexer cells; per completed block: its RoPE table
void Pass::append_positions(const PosSpec& ps) {
    const Hparams& h = h_;
    for (int t = 0; t < ps.nb; t++) {
        const int64_t p = ps.pos + t;
        const auto cs = rope_at(p, ps.rope_delta, ps.image_rows);
        std::copy(cs.begin(), cs.end(), s_.cs_pos.f32() + (size_t)(ps.row0 + t) * h.rope_dims);
        if ((p + 1) % h.idx_block == 0) {
            const int64_t b0 = p + 1 - h.idx_block;
            const auto cb = rope_at(b0, ps.rope_delta, ps.image_rows);
            std::copy(cb.begin(), cb.end(), s_.cs_blk.f32() + blocks_.size() * h.rope_dims);
            blocks_.push_back({ps.slot, b0});
        }
        const QsaCells c = qsa_cells(p, h.idx_block, h.idx_top_k);
        int32_t* cells = s_.cells.i32() + (uint64_t)(ps.row0 + t) * cell_cap_;
        for (int64_t i = 0; i < c.n_tail; i++) cells[c.top_blocks * c.blk + i] = (int32_t)(c.tail0 + i);
    }
}

void Pass::write_positions(const PosSpec& ps) {
    blocks_.clear();
    append_positions(ps);
    s_.nan.i32()[0] = 0;
}

// Per token: its id and n-gram rows, then the positions
void Pass::write_inputs(const PassIn& in, bool mixed) {
    const Hparams& h = h_;
    if (!mixed) validate_tokens(in.tokens, in.nb, h.vocab);
    const double t0 = GpuGaps::enabled() ? GpuGaps::now() : 0;
    backend::PleStats::Copy timed(ple_stats_, in.prefill, in.nb);
    // all rows first, so that the read-ahead can ask for their pages together; row j of token t is row t * heads + j
    std::vector<int32_t> rows((size_t)in.nb * h.ple_heads);
    if (in.n_batch > 0) {
        for (int j = 0; j < in.n_batch; j++) {
            const BatchSlot& b = in.batch[j];
            const size_t hist0 = b.history->size() - b.nb;
            for (int t = 0; t < b.nb; t++) {
                const int g = b.row0 + t;
                s_.tok.i32()[g] = backend::table_id(in.tokens[g]);
                tona::ple::rows_at(h, b.history->data(), (int64_t)hist0 + t, rows.data() + (size_t)g * h.ple_heads);
            }
        }
    } else {
        const size_t hist0 = in.history->size() - in.nb;
        for (int t = 0; t < in.nb; t++) {
            s_.tok.i32()[t] = backend::table_id(in.tokens[t]);
            tona::ple::rows_at(h, in.history->data(), (int64_t)hist0 + t, rows.data() + (size_t)t * h.ple_heads);
        }
    }
    stage_rows(in, rows, timed);
    const double t1 = GpuGaps::enabled() ? GpuGaps::now() : 0;
    blocks_.clear();
    if (in.n_batch > 0)
        for (int j = 0; j < in.n_batch; j++)
            append_positions({j, in.batch[j].pos, in.batch[j].nb, in.batch[j].row0, in.batch[j].rope_delta, nullptr});
    else
        append_positions({0, in.pos, in.nb, 0, in.rope_delta, in.image_rows});
    s_.nan.i32()[0] = 0;
    if (GpuGaps::enabled()) rows_s_ = t1 - t0, positions_s_ = GpuGaps::now() - t1;
}

void Pass::fill_mixed_embeddings(const PassIn& in) {
    const TensorInfo& te = *m_.tok_embd();
    const uint64_t erb = Weights::shape(te).row_bytes;
    const uint64_t d = h_.d, hcd = (uint64_t)h_.n_hc * d;
    for (int t = 0; t < in.nb; t++) {
        float* dst = s_.R.f32() + (size_t)t * hcd;
        if (backend::is_virtual_token(in.tokens[t])) {
            std::memcpy(dst, backend::image_row(in.image_rows, in.tokens[t]), (size_t)d * sizeof(float));
        } else {
            if (in.tokens[t] < 0 || static_cast<uint64_t>(in.tokens[t]) >= h_.vocab)
                throw std::out_of_range("Metal: token outside vocabulary");
            dequantize_row(te.type, te.data + (uint64_t)in.tokens[t] * erb, dst, (int64_t)d);
        }
        for (uint32_t g = 1; g < h_.n_hc; g++) std::memcpy(dst + (size_t)g * d, dst, (size_t)d * sizeof(float));
    }
}

// The pass's n-gram rows into the staging buffer. A prefill chunk may find them copied during the chunk before
// (ple_ahead.h); then it starts the copy of the next chunk's rows.
void Pass::stage_rows(const PassIn& in, const std::vector<int32_t>& rows, backend::PleStats::Copy& timed) {
    const bool ahead = in.prefill && in.n_batch == 0 && ple_ahead_;
    if (!(ahead && ple_ahead_->take(rows, s_.ple_stage))) {
        if (backend::ple_prefetch::enabled())
            timed.failed(backend::ple_prefetch::prefetch(ple_.host, ple_.row_bytes, rows.data(), rows.size()));
        for (size_t at = 0; at < rows.size(); at++)
            std::memcpy((uint8_t*)s_.ple_stage.b.contents + at * ple_.row_bytes,
                        ple_.host + (uint64_t)rows[at] * ple_.row_bytes, ple_.row_bytes);
    }
    for (size_t at = 0; at < rows.size(); at++) s_.ple_rows.i32()[at] = (int32_t)at;
    if (ahead && in.next_nb > 0) ple_ahead_->start(ple_.host, ple_.row_bytes, next_rows(in));
}

// The n-gram rows of the next prefill chunk, as write_inputs computes them when that chunk comes
std::vector<int32_t> Pass::next_rows(const PassIn& in) const {
    std::vector<int32_t> seq(*in.history);
    seq.insert(seq.end(), in.next, in.next + in.next_nb);
    std::vector<int32_t> rows((size_t)in.next_nb * h_.ple_heads);
    const int64_t hist0 = (int64_t)in.history->size();
    for (int t = 0; t < in.next_nb; t++)
        tona::ple::rows_at(h_, seq.data(), hist0 + t, rows.data() + (size_t)t * h_.ple_heads);
    return rows;
}

void Pass::prefetch_rows(const int32_t* seq, int64_t from, int64_t to) {
    if (!backend::ple_prefetch::ahead() || to <= from) return;
    std::vector<int32_t> rows((size_t)(to - from) * h_.ple_heads);
    for (int64_t i = from; i < to; i++) tona::ple::rows_at(h_, seq, i, rows.data() + (size_t)(i - from) * h_.ple_heads);
    ple_stats_.refused(backend::ple_prefetch::prefetch(ple_.host, ple_.row_bytes, rows.data(), rows.size()));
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
    pending_combine_ = false;
    const bool mixed = std::any_of(in.tokens, in.tokens + in.nb, backend::is_virtual_token);
    write_inputs(in, mixed);
    if (mixed) {
        fill_mixed_embeddings(in);
        return;
    }
    Dispatch d{enc, dev_};
    const Mat te = w_.mat(m_.tok_embd());
    d.run("gather_" + te.kernel_type, {te.w, s_.tok, s_.R}, GatherParams{h_.d, te.row_bytes, h_.n_hc},
          MTLSizeMake(ceil_div(h_.d / 8, 64), in.nb, 1), MTLSizeMake(64, 1, 1));
}

void Pass::layer(id<MTLComputeCommandEncoder> enc, SeqState& st, const PassIn& in, uint32_t l) {
    Dispatch d{enc, dev_};
    const Layer& L = m_.layers()[l];
    const int nb = in.nb;
    if (l == h_.ple_layer) {
        if (pending_combine_) hc_combine(d, nb), pending_combine_ = false;
        part(d, "ple"), ple(d, L, st, in);
    }
    part(d, "gated_read");
    if (pending_combine_) {
        pending_combine_ = false;
        hc_combine_mix(d, L.gr_attn, true, nb);
    } else {
        hc_mix(d, L.gr_attn, true, nb);
    }
    if (h_.is_qsa(l))
        qsa(d, L, slot_of_layer_[l], st, in);
    else
        deltanet(d, L, slot_of_layer_[l], st, in);
    part(d, "gated_read");
    hc_combine_mix(d, L.gr_ffn, true, nb);
    moe(d, L, nb);
    pending_combine_ = true;
}

void Pass::finish(id<MTLComputeCommandEncoder> enc, SeqState& st, const PassIn& in) {
    const uint32_t ring_cap = ple_ring_cap(h_);
    if (in.n_batch > 0)
        for (int j = 0; j < in.n_batch; j++)
            in.batch[j].st->live.start = ple_ring_slot(in.batch[j].st->live.start, (uint32_t)in.batch[j].nb, ring_cap);
    else
        st.live.start = ple_ring_slot(st.live.start, (uint32_t)in.nb, ring_cap);
    Dispatch d{enc, dev_};
    if (!in.logits.b && !in.mix_head) {
        if (pending_combine_) part(d, "gated_read"), hc_combine(d, in.nb), pending_combine_ = false;
        return;
    }
    part(d, "head");
    if (pending_combine_) {
        pending_combine_ = false;
        hc_combine_mix(d, m_.gr_head(), false, in.nb);
    } else {
        hc_mix(d, m_.gr_head(), false, in.nb);
    }
    if (in.logits.b) mv(d, w_.mat(m_.output()), s_.mixed, in.logits, in.nb);
}

void Pass::head(id<MTLComputeCommandEncoder> enc, int t0, int n, const Buf& logits) {
    Dispatch d{enc, dev_};
    mv(d, w_.mat(m_.output()), s_.mixed.at((uint64_t)t0 * h_.d * 4), logits, n);
}

void Pass::encode(id<MTLComputeCommandEncoder> enc, SeqState& st, const PassIn& in) {
    begin(enc, in);
    for (uint32_t l = 0; l < h_.n_layer; l++) layer(enc, st, in, l);
    finish(enc, st, in);
}

// The products as matmul.h encodes them, with this pass's kind and switches
MvConfig Pass::mv_config() const {
    return {gemm_, mma_, mma_tokens_, mv5_, mvg_split_, h_.vocab, h_.n_expert_used, 256, gemm_ ? gemm_split_ : 0u};
}

void Pass::mv(Dispatch& d, const Mat& w, const Buf& x, const Buf& y, int nb) { metal::mv(d, mv_config(), w, x, y, nb); }

void Pass::mv_experts(Dispatch& d, const Mat& w, const Buf& x, const Buf& y, const Slots& sl) {
    metal::mv_experts(d, mv_config(), w, x, y, {sl, {s_.goff, s_.perm, s_.glist}});
}

// RMS norm of the rows of R into xn; row r uses weight row r % w_rows
void Pass::norm_rows(Dispatch& d, const Buf& w, uint32_t rows, uint32_t w_rows, const Buf& xn) {
    const uint32_t n = h_.d;
    d.run("rms_rows", {s_.R, xn, w}, NormParams{n, n, n, n, 1, w_rows, h_.rms_eps, 1.0f}, n1(rows), n1(256));
}

// Gated residual read (ref.cpp hc_mix): norm per stream, low-rank gate, mean of the gated streams
void Pass::hc_mix(Dispatch& d, const GatedResidual& gr, bool inject, int nb) {
    norm_rows(d, w_.vec(gr.norm), h_.n_hc * nb, h_.n_hc, s_.xn);
    hc_mix_tail(d, gr, inject, nb, {s_.xn, s_.lo, s_.gate, s_.mixed});
}

void Pass::hc_mix_to(Dispatch& d, const GatedResidual& gr, int nb, const HcOut& o) {
    norm_rows(d, w_.vec(gr.norm), h_.n_hc * nb, h_.n_hc, o.xn);
    hc_mix_tail(d, gr, false, nb, o);
}

void Pass::hc_mix_tail(Dispatch& d, const GatedResidual& gr, bool inject, int nb, const HcOut& o) {
    const uint32_t D = h_.d, hc = h_.n_hc, rank = h_.hc_rank * nb;
    mv(d, w_.mat(gr.down), o.xn, o.lo, nb);
    if (inject) mv(d, w_.mat(gr.inject), o.xn, s_.inject, nb);
    d.run("silu_scale", {o.lo}, ScaleParams{rank, 1.0f / (float)hc}, n1(ceil_div(rank, 256)), n1(256));
    mv(d, w_.mat(gr.up), o.lo, o.gate, nb);
    if (D % 4 == 0) {
        const uint32_t n4 = (D / 4) * (uint32_t)nb;
        d.run("hc_mixed_v4", {o.xn, o.gate, o.mixed}, HcParams{D, hc, (uint32_t)nb}, n1(ceil_div(n4, 256)), n1(256));
    } else {
        d.run("hc_mixed", {o.xn, o.gate, o.mixed}, HcParams{D, hc, (uint32_t)nb}, n1(ceil_div((uint64_t)D * nb, 256)),
              n1(256));
    }
}

void Pass::hc_combine_mix(Dispatch& d, const GatedResidual& gr, bool inject, int nb) {
    const uint32_t D = h_.d, hc = h_.n_hc;
    d.run("hc_combine_rms", {s_.R, s_.y, s_.inject, w_.vec(gr.norm), s_.xn},
          NormParams{D, D, D, D, 1, hc, h_.rms_eps, 1.0f}, n1((uint64_t)hc * nb), n1(256));
    hc_mix_tail(d, gr, inject, nb, {s_.xn, s_.lo, s_.gate, s_.mixed});
}

void Pass::hc_combine(Dispatch& d, int nb) {
    d.run("hc_combine", {s_.R, s_.y, s_.inject}, HcParams{h_.d, h_.n_hc, (uint32_t)nb},
          n1(ceil_div((uint64_t)h_.d * h_.n_hc * nb, 256)), n1(256));
}

}  // namespace tona::metal
