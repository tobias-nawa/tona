// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cmath>

#include "backends/hip/kernels/forward_util.h"
#include "backends/hip/kernels/gemm/gemm.h"
#include "backends/hip/kernels/matvec/matvec.h"
#include "backends/hip/platform/hip_device.h"
#include "backends/hip/runtime/inkling/dspark.h"
#include "backends/hip/runtime/inkling/forward.h"
#include "backends/hip/runtime/inkling/kernels.h"
#include "backends/hip/runtime/inkling/prof.h"
#include "backends/hip/runtime/inkling/shape_check.h"
#include "base/env.h"
#include "core/host_logits.h"
#include "gguf/quant.h"
#include "models/inkling/kv_format.h"

namespace tona::gpu::inkling {

namespace {

constexpr int kRingLimit = 12;  // block states the depth attention can hold (the loop pushes 4 at most)

size_t max_gemm_in(const Inkling2Hparams& h) {
    return std::max<size_t>({2 * (size_t)h.d, (size_t)h.n_head * h.head_dim, (size_t)h.expert_ff, (size_t)h.gate_rank});
}

const Inkling2Hparams& validated_hp(const Inkling2LoopModel& m) {
    check_forward_shapes(m.hp());
    return m.hp();
}

bool can_q8_batch(const DevMat& m, int t, int64_t max_in) {
    return t <= Forward::kVerify && quantize_q8_len_supported(m.in) && matvec_q8_batch_supported(m.type) &&
           m.in <= max_in;
}

bool fast_moe_ready(const Inkling2Hparams& h, const Weights& w) {
    std::vector<uint32_t> gu, dn;
    gu.reserve(w.layers.size()), dn.reserve(w.layers.size());
    for (const DevLayer& L : w.layers) gu.push_back(L.gate_up.type), dn.push_back(L.down.type);
    return inkling_fast_moe_supported(h.d, h.expert_ff, gu, dn);
}

void run_gemm_q1(const DevMat& m, const _Float16* xh, float* y, int t, hipStream_t st) {
    const auto r = (int32_t)m.rows, k = (int32_t)m.in;
    const GemmQSeg seg{xh, static_cast<const uint8_t*>(m.w), y, t, r, k, k, r, type_row_bytes(m.type, m.in)};
    gemm_q(m.type, &seg, 1, st);
}

}  // namespace

float* Forward::alloc(size_t floats) {
    void* p = arena_.alloc(floats * sizeof(float), arena_block_bytes());
    vram_ += floats * sizeof(float);
    HIPCHECK(hipMemset(p, 0, floats * sizeof(float)));
    return static_cast<float*>(p);
}

void Forward::alloc_buffers() {
    const size_t T = (size_t)chunk_, d = h_.d, kv = (size_t)h_.n_head_kv * h_.head_dim,
                 qd = (size_t)h_.n_head * h_.head_dim;
    const size_t pairs = T * h_.n_used, ff = h_.expert_ff, conv_dyn = (size_t)h_.conv * h_.n_head_kv;
    const size_t max_in = max_gemm_in(h_), qa_in = std::max(d, qd);
    cur_ = alloc(T * d), prelude_ = alloc(T * d), bank_out_ = alloc(T * d), y_ = alloc(T * d), tmp_ = alloc(T * d);
    blocks_ = alloc(T * kRingLimit * d), bank_ = alloc(T * kRingLimit * d), msgs_ = alloc(T * 4 * d);
    mixed_ = alloc(T * 3 * d);
    for (auto& p : in_) p = alloc(T * d);
    q_ = alloc(T * qd), r_ = alloc(T * h_.n_head * h_.rel), sink_ = alloc(T * h_.n_head), k_ = alloc(T * kv);
    v_ = alloc(T * kv), kd_ = alloc(T * conv_dyn), vd_ = alloc(T * conv_dyn), kc_ = alloc(T * kv), vc_ = alloc(T * kv);
    o_ = alloc(T * qd), g_ = alloc(T * qd), oproj_ = alloc(T * d), attn_ = alloc(T * d), ffn_inp_ = alloc(T * d);
    f_ = alloc(T * d), acc_ = alloc(T * d);
    ctl_in_ = alloc(T * 2 * d), ctl_gate_ = alloc(std::max<size_t>(T, (size_t)3 * kVerify) * h_.gate_rank);
    ctl_gain_ = alloc(T * d), ctl_forget_ = alloc(T * d), ctl_out_ = alloc(T * d);
    router_ = alloc(T * h_.n_expert), gu_ = alloc(pairs * 2 * ff), act_ = alloc(pairs * ff), eout_ = alloc(pairs * d);
    logits_w_ = alloc(kVerify * h_.vocab), w_dev_ = alloc(pairs), wt_dev_ = alloc(pairs);
    idx_dev_ = reinterpret_cast<int32_t*>(alloc(pairs)), tok_dev_ = reinterpret_cast<int32_t*>(alloc(pairs));
    pair_dev_ = reinterpret_cast<int32_t*>(alloc(pairs));
    moe_off_dev_ = reinterpret_cast<int32_t*>(alloc(h_.n_expert + 1));
    moe_fill_dev_ = reinterpret_cast<int32_t*>(alloc(h_.n_expert));
    xh_ = reinterpret_cast<_Float16*>(alloc((T * max_in * sizeof(_Float16) + 3) / 4 + 1));
    xg_ = reinterpret_cast<_Float16*>(alloc((pairs * std::max(d, ff) * sizeof(_Float16) + 3) / 4 + 1));
    x8_ = reinterpret_cast<uint8_t*>(alloc((T * max_in + 3) / 4 + 1));
    sx8_ = alloc(T);
    pos_dev_ = reinterpret_cast<int64_t*>(alloc(2));
    ident_dev_ = reinterpret_cast<int32_t*>(alloc(kVerify * h_.n_used));
    exp_grp_ = reinterpret_cast<ExpertGroup*>(alloc((sizeof(ExpertGroup) + 3) / 4));
    xq_ = reinterpret_cast<int8_t*>(alloc(((size_t)kVerify * d + 3) / 4));
    xm_ = reinterpret_cast<tona::gpu::Q8Meta*>(
        alloc(((size_t)kVerify * ((d + 31) / 32) * sizeof(tona::gpu::Q8Meta) + 3) / 4));
    xq2_ = reinterpret_cast<int8_t*>(alloc((pairs * ff + 3) / 4));
    xm2_ = reinterpret_cast<tona::gpu::Q8Meta*>(alloc((pairs * ((ff + 31) / 32) * sizeof(tona::gpu::Q8Meta) + 3) / 4));
    const size_t qa_qw = ((size_t)kVerify * qa_in + 3) / 4;
    const size_t qa_mw = ((size_t)kVerify * ((qa_in + 31) / 32) * sizeof(tona::gpu::Q8Meta) + 3) / 4;
    for (int k = 0; k < 4; k++)
        qa_q_[k] = reinterpret_cast<int8_t*>(alloc(qa_qw)),
        qa_m_[k] = reinterpret_cast<tona::gpu::Q8Meta*>(alloc(qa_mw));
    mm_q_ = reinterpret_cast<int8_t*>(alloc(qa_qw)), mm_m_ = reinterpret_cast<tona::gpu::Q8Meta*>(alloc(qa_mw));
    gemm_scratch_ = alloc((size_t)kSplitK * T * 128);
    attn_splits_ = hip_inkling_attn_splits(hip_mp_count());
    attn_scratch_ = alloc((size_t)kVerify * h_.n_head * attn_splits_ * (h_.head_dim + 2));
    logits_.resize(kVerify * h_.vocab);
    embed_.resize(T * d);
    HIPCHECK(hipHostMalloc(reinterpret_cast<void**>(&embed_pin_), T * d * sizeof(float)));
    HIPCHECK(hipHostMalloc(reinterpret_cast<void**>(&moe_off_pin_), (h_.n_expert + 1) * sizeof(int32_t)));
    HIPCHECK(hipEventCreateWithFlags(&moe_ev_, hipEventDisableTiming));
}

// Slot numbering of the oracle: the layers' own slots first, then the core passes after the first. The convolution
// states of all slots are one block (and a second one for the save point)
void Forward::alloc_slots(int64_t max_ctx) {
    const size_t d = h_.d, kv = (size_t)h_.n_head_kv * h_.head_dim, hist = h_.conv - 1;
    const size_t per_slot = hist * (2 * kv + 2 * d);
    const uint32_t n_core = h_.loop_end - h_.loop_start;
    slots_.resize(h_.n_visits());
    carve_kv(max_ctx);
    hist_floats_ = per_slot * slots_.size();
    hist_ = alloc(hist_floats_), hist_snap_ = alloc(hist_floats_);
    hist_steps_ = alloc((size_t)kVerify * hist_floats_);
    for (uint32_t slot = 0; slot < slots_.size(); slot++) {
        Slot& s = slots_[slot];
        float* base = hist_ + slot * per_slot;
        s.hist_k = base, s.hist_v = base + hist * kv, s.hist_o = base + 2 * hist * kv, s.hist_f = s.hist_o + hist * d;
        const uint32_t il = slot < h_.n_layer ? slot : h_.loop_start + (slot - h_.n_layer) % n_core;
        const size_t cells = h_.is_local(il) ? h_.window + (size_t)chunk_ : (size_t)max_ctx;
        const bool int8 = kv8_ && !h_.is_local(il);
        const bool global = !h_.is_local(il);
        s.K = int8 ? nullptr : reinterpret_cast<_Float16*>(global ? kv_carve(cells * kv / 2) : alloc(cells * kv / 2));
        s.V = int8 ? nullptr : reinterpret_cast<_Float16*>(global ? kv_carve(cells * kv / 2) : alloc(cells * kv / 2));
        s.K8 = int8 ? reinterpret_cast<uint8_t*>(kv_carve(cells * kv8_row() / sizeof(float))) : nullptr;
    }
    if (kv_state_) kv_state_->seal();  // every byte of the block has an owner, or the start stops
}

// The context the card holds right now: free memory less the reserve less what is still to come (the rest of the
// fixed buffers, the drafter's weights and rings, its feature buffers), over the bytes one position takes in the main
// and the drafter cache. Never more than planned.
Forward::Forward(const Inkling2LoopModel& m, CtxLimit ctx, const Gguf* drafter, std::vector<int> vram_experts,
                 int chunk, bool fp8_core)
    : m_(m),
      h_(validated_hp(m)),
      w_(m, std::move(vram_experts), fp8_core),
      max_ctx_(ctx.planned),
      chunk_(std::max(1, chunk)),
      prof_(std::make_unique<Prof>()),
      fast_(env::integer("TONA_INKLING_FAST", 1) != 0 && fast_moe_ready(h_, w_)),
      graph_on_(fast_ && env::integer("TONA_INKLING_GRAPH", 1) != 0) {
    try {
        kv8_ = tona::kv8::is_quantized(kv_fmt_ = tona::inkling::kv_format_for(h_));
        qa_ = fast_ && quantize_q8_len_supported(h_.d) && env::integer("TONA_INKLING_QA", 1) != 0;
        fuse_ = fast_ ? (unsigned)env::integer("TONA_INKLING_FUSE", 185) : 0;
        log_vram_reading("the weights");
        alloc_buffers();
        picks_.init((int)h_.n_layer, (int)h_.n_expert), reads_.init(w_.layers, (int)h_.n_expert);
        max_ctx_ = fit_context(ctx, drafter);
        region_rows_ = max_ctx_;
        alloc_slots(max_ctx_);
        if (drafter) {
            dspark_ = std::make_unique<DSpark>(*drafter, DsparkCfg{max_ctx_, (int64_t)h_.d, (int64_t)h_.n_visits(),
                                                                   (int64_t)h_.vocab_real, (int64_t)h_.vocab, chunk_});
            dspark_check_target_layers(dspark_->target_layers(), (int64_t)h_.n_visits());
            feat_buf_ = alloc((size_t)DSpark::kTargets * (size_t)chunk_ * h_.d);
            anchor_emb_dev_ = alloc(h_.d);
        }
        if (!fast_) return;
        HIPCHECK(hipHostMalloc(reinterpret_cast<void**>(&logits_pin_), (size_t)kVerify * h_.vocab * sizeof(float)));
        std::vector<int32_t> ident((size_t)kVerify * h_.n_used);
        for (size_t i = 0; i < ident.size(); i++) ident[i] = (int32_t)i;
        HIPCHECK(hipMemcpy(ident_dev_, ident.data(), ident.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    } catch (...) {
        release();
        throw;
    }
}

size_t Forward::vram_bytes() const { return w_.vram + vram_ + (dspark_ ? dspark_->vram_bytes() : 0); }

Forward::ArenaTotals Forward::arena_totals() const {
    const size_t g = arena_granule_bytes();
    ArenaTotals t{w_.arena.card_bytes(g), arena_.card_bytes(g)};
    if (dspark_) t.drafter = dspark_->arena().card_bytes(g);
    for (const DeviceArena* a : {&w_.arena, &arena_, dspark_ ? &dspark_->arena() : nullptr})
        if (a) t.allocations += a->allocations(), t.tails += a->tail_bytes();
    return t;
}

Forward::~Forward() { release(); }

void Forward::reset() {
    pos_ = 0;
    const uint32_t n_core = h_.loop_end - h_.loop_start;
    const size_t ring_bytes = (h_.window + (size_t)chunk_) * (size_t)h_.n_head_kv * h_.head_dim * sizeof(_Float16);
    HIPCHECK(hipMemsetAsync(hist_, 0, hist_floats_ * sizeof(float), st_));
    // all slots: per-layer ring slots of the single sequence, zeroed so prior sequences cannot leak into HostSnap
    for (uint32_t slot = 0; slot < slots_.size(); slot++) {
        const uint32_t il = slot < h_.n_layer ? slot : h_.loop_start + (slot - h_.n_layer) % n_core;
        if (!h_.is_local(il)) continue;
        HIPCHECK(hipMemsetAsync(slots_[slot].K, 0, ring_bytes, st_));
        HIPCHECK(hipMemsetAsync(slots_[slot].V, 0, ring_bytes, st_));
    }
    if (feat_buf_)
        HIPCHECK(hipMemsetAsync(feat_buf_, 0, (size_t)DSpark::kTargets * (size_t)chunk_ * h_.d * sizeof(float), st_));
    if (dspark_) dspark_->reset_state(st_);
    HIPCHECK(hipStreamSynchronize(st_));
}

void Forward::save() {
    HIPCHECK(hipMemcpy(hist_snap_, hist_, hist_floats_ * sizeof(float), hipMemcpyDeviceToDevice));
    saved_pos_ = pos_;
}

void Forward::restore() {
    HIPCHECK(hipMemcpy(hist_, hist_snap_, hist_floats_ * sizeof(float), hipMemcpyDeviceToDevice));
    pos_ = saved_pos_;
}

void Forward::rollback(int m) {
    HIPCHECK(hipMemcpyAsync(hist_, hist_steps_ + (size_t)(m - 1) * hist_floats_, hist_floats_ * sizeof(float),
                            hipMemcpyDeviceToDevice, st_));
    pos_ = saved_pos_ + m;
}

void Forward::capture_feat(int visit, const float* src) {
    const auto& tl = dspark_->target_layers();
    for (size_t k = 0; k < tl.size(); k++) {
        if (tl[k] != visit) continue;
        copy_d2d(feat_buf_ + k * (size_t)T_ * h_.d, src, (size_t)T_ * h_.d);
        return;
    }
}

void Forward::draft(int m, int32_t last_tok, const float* anchor_emb, int nb, std::vector<int32_t>& tokens,
                    std::vector<float>& probs) {
    if (m > 0) dspark_->inject(feat_buf_, m, last_feat_stride_, pos_ - m, st_);
    if (nb <= 1 || !anchor_emb) return;
    HIPCHECK(hipMemcpyAsync(anchor_emb_dev_, anchor_emb, h_.d * sizeof(float), hipMemcpyHostToDevice, st_));
    dspark_->draft({last_tok, anchor_emb_dev_, pos_, nb, &w_.output}, tokens, probs, st_);
}

// Matvec of the decode path (one token); formats without standalone float matvec go through the GEMM at width 1
void Forward::mv(const DevMat& m, const float* x, float* y) {
    if (inkling_small_gemm_type_ok(m.type) && !quantize_q8_len_supported(m.in)) {
        small_gemm({m.w, m.type, x, y, (int)m.in, (int)m.rows, 1, (int)m.in, (int)m.rows, nullptr}, st_);
        return;
    }
    if (matvec_float_supported(m.type) && quantize_q8_len_supported(m.in)) {
        matvec({m.type, m.in, m.rows, m.w, x, y}, st_);
        return;
    }
    to_f16(x, xh_, (int)m.in, st_);
    run_gemm_q1(m, xh_, y, 1, st_);
}

void Forward::qa_quantize(const float* x, int n, int slot) {
    (void)maybe_quantize_q8(x, n, {qa_q_[slot], qa_m_[slot]}, st_);
}

// mm for the decode path with the input x already rounded to int8 in slot (formats without the int8 path run on x)
void Forward::mmq(const DevMat& m, const float* x, float* y, int slot) {
    if (qa_ && T_ == 1 && decoding_ && quantize_q8_len_supported(m.in) && matvec_q8_direct_supported(m.type))
        matvec_q8({m.type, m.in, m.rows, m.w, x, y, {qa_q_[slot], qa_m_[slot]}}, st_);
    else if (qa_ && T_ > 1 && T_ <= kVerify && verifying_ && quantize_q8_len_supported(m.in) &&
             matvec_q8_batch_supported(m.type))
        matvec_q8_batch({m.type, m.in, m.rows, m.w, qa_q_[slot], qa_m_[slot], y, T_}, st_);
    else
        mm(m, x, y);
}

// T_ tokens through one matrix: the decode path for one token, else F32 products for the small F32 and BF16 matrices
// (router, controllers, bias, sink, taps) and the GEMM with F16 inputs for the quantized ones
void Forward::ensure_xh(const float* x, int n_elems) {
    if (share_x_ && xh_src_ == x && xh_n_ == n_elems) return;
    to_f16(x, xh_, n_elems, st_);
    if (share_x_) xh_src_ = x, xh_n_ = n_elems;
}

void Forward::ensure_x8(const float* x, int rows, int in) {
    const int n_elems = rows * in;
    if (share_x_ && x8_src_ == x && x8_n_ == n_elems) return;
    ensure_xh(x, n_elems);
    to_fp8_rows({xh_, in, rows, in, x8_, in, sx8_}, st_);
    if (share_x_) x8_src_ = x, x8_n_ = n_elems;
}

void Forward::mm(const DevMat& m, const float* x, float* y) {
    if (T_ == 1) return mv(m, x, y);
    if (inkling_small_gemm_type_ok(m.type) && (T_ < 32 || !quantize_q8_len_supported(m.in) || m.rows < 64)) {
        small_gemm({m.w, m.type, x, y, (int)m.in, (int)m.rows, T_, (int)m.in, (int)m.rows,
                    m.rows <= 128 ? gemm_scratch_ : nullptr},
                   st_);
        return;
    }
    if (fast_ && can_q8_batch(m, T_, std::max<int64_t>((int64_t)h_.d, (int64_t)h_.n_head * h_.head_dim))) {
        quantize_q8(x, (int64_t)T_ * m.in, {mm_q_, mm_m_}, st_);
        matvec_q8_batch({m.type, m.in, m.rows, m.w, mm_q_, mm_m_, y, T_}, st_);
        return;
    }
    if (T_ >= 64 && m.w8 && (m.in % 64) == 0) {
        ensure_x8(x, T_, (int)m.in);
        const Gemm8Seg seg{x8_,           sx8_,          m.w8,          m.sw8,          y, T_, (int32_t)m.rows,
                           (int32_t)m.in, (int32_t)m.in, (int32_t)m.in, (int32_t)m.rows};
        gemm_fp8(&seg, 1, st_);
        return;
    }
    ensure_xh(x, T_ * (int)m.in);
    run_gemm_q1(m, xh_, y, T_, st_);
}

void Forward::note(const char* name, uint32_t slot, const float* p, size_t n) {
    if (!tap_) return;
    std::vector<float> v(n);
    HIPCHECK(hipMemcpy(v.data(), p + (size_t)(T_ - 1) * n, n * sizeof(float), hipMemcpyDeviceToHost));
    tap_(name, slot, v);
}

void Forward::copy_rows(float* dst, int64_t dst_pitch, const float* src, int64_t src_pitch, int64_t width, int rows) {
    strided_copy({dst, src, dst_pitch, src_pitch, width, rows}, st_);
}

void Forward::copy_d2d(float* dst, const float* src, size_t n) {
    HIPCHECK(hipMemcpyAsync(dst, src, n * sizeof(float), hipMemcpyDeviceToDevice, st_));
}

// Depth mix, norm, LM head and soft cap of the last token of the call, or of every token
void Forward::head(Logits which) { which == Logits::All ? head_rows(0, T_) : head_rows(T_ - 1, 1); }

void Forward::head_mix_norm(int first, int n, bool fused) {
    const int d = (int)h_.d;
    const int64_t bs = (int64_t)kRingLimit * d;
    DepthMix hmix{blocks_ + first * bs, cur_ + (size_t)first * d, w_.output_res_query, y_, (int)nb_, 1, d, n, bs};
    if (fused) {
        hmix.norm[0] = w_.output_norm, hmix.norm_eps = h_.rms_eps;
        if (qa_) hmix.q8_q[0] = qa_q_[0], hmix.q8_m[0] = qa_m_[0];
        depth_mix_batched(hmix, st_);
        prof_->mark("h_mix");
    } else {
        depth_mix(hmix, st_);
        prof_->mark("h_mix");
        rms_rows({y_, w_.output_norm, y_, n, d, h_.rms_eps}, st_);
        prof_->mark("h_rms");
    }
    if (dspark_ && first == 0 && n == T_) capture_feat((int)h_.n_visits(), y_);
}

// The output head for the n rows of the pass from row `first`; the logits of the n rows land on the host
void Forward::head_rows(int first, int n) {
    const int d = (int)h_.d;
    const bool fused = (decoding_ || verifying_) && (fuse_ & kFuseTurbo) && !tap_;
    head_mix_norm(first, n, fused);
    if (tap_ && n == 1) {
        std::vector<float> v(d);
        HIPCHECK(hipMemcpy(v.data(), y_, d * sizeof(float), hipMemcpyDeviceToHost));
        tap_("result_norm", 0, v);
    }
    const int saved = T_;
    T_ = n;  // mm takes the GEMM for several tokens, the matvec for one
    if (qa_ && (decoding_ || verifying_) && !fused) qa_quantize(y_, n * d, 0);
    mmq(w_.output, y_, logits_w_, 0);  // the head is 320 MB of weights: the int8 matvec reads them twice as fast
    T_ = saved;
    prof_->mark("h_out");
    softcap(logits_w_, (int)h_.vocab_real, (int)h_.vocab, h_.final_softcap, st_, n);
    prof_->mark("h_cap");
    if (!decoding_ && !verifying_)
        HIPCHECK(hipMemcpy(logits_.data(), logits_w_, (size_t)n * h_.vocab * sizeof(float), hipMemcpyDeviceToHost));
}

// The embedding rows are on the host: dequantized there and copied to cur_
void Forward::embed_upload(const int32_t* tokens, int n) {
    const uint32_t d = h_.d;
    const GgmlTypeInfo* ti = ggml_type_info(m_.tok_embd()->type);
    const int64_t rb = (int64_t)d / ti->block_elems * ti->block_bytes;
    for (int t = 0; t < n; t++)
        if (tokens[t] < 0 || tokens[t] >= (int32_t)h_.vocab_real)
            throw std::runtime_error("inkling::Forward: token outside the vocabulary");
    float* dst = embed_pin_ ? embed_pin_ : embed_.data();
#pragma omp parallel for if (n >= 32)
    for (int t = 0; t < n; t++)
        dequantize_row(m_.tok_embd()->type, static_cast<const uint8_t*>(w_.tok_embd) + tokens[t] * rb,
                       dst + (size_t)t * d, d);
    HIPCHECK(hipMemcpyAsync(cur_, dst, (size_t)n * d * sizeof(float), hipMemcpyHostToDevice, st_));
}

void Forward::embed(const int32_t* tokens, int n) {
    if (image_rows_ && std::any_of(tokens, tokens + n, backend::is_virtual_token)) {
        embed_image_rows(tokens, n);
        return;
    }
    embed_upload(tokens, n);
    rms_rows({cur_, w_.tok_norm, cur_, n, (int)h_.d, h_.rms_eps}, st_);
}

// Passes after the first: the block states of the previous pass become the bank, the pass starts again from the
// prelude's output. Returns the number of blocks in the bank.
uint32_t Forward::begin_pass(uint32_t prelude_nb, int64_t bs) {
    const size_t d = h_.d;
    const uint32_t bank_nb = nb_ - (prelude_nb + 1);
    copy_rows(bank_, bs, blocks_ + (size_t)(prelude_nb + 1) * d, bs, (int64_t)bank_nb * d, T_);
    copy_d2d(bank_out_, cur_, (size_t)T_ * d);
    copy_d2d(cur_, prelude_, (size_t)T_ * d);
    nb_ = prelude_nb;
    return bank_nb;
}

// The core layers, loop_count times; every pass after the first starts from the prelude's output with the previous
// pass's block states as the bank of its messages
void Forward::loop_passes() {
    const int d = (int)h_.d;
    const int64_t bs = (int64_t)kRingLimit * d;
    const uint32_t start = h_.loop_start, end = h_.loop_end, n_core = end - start;
    copy_d2d(prelude_, cur_, (size_t)T_ * d);
    const uint32_t prelude_nb = nb_;
    for (uint32_t pass = 0; pass < h_.loop_count; pass++) {
        const uint32_t bank_nb = pass > 0 ? begin_pass(prelude_nb, bs) : 0;
        for (uint32_t ip = start; ip < end; ip++) {
            const uint32_t slot = pass == 0 ? ip : h_.n_layer + (pass - 1) * n_core + (ip - start);
            if (pass > 0)
                depth_mix({bank_, bank_out_, w_.layers[ip].msg_query, msgs_, (int)bank_nb, 4, d, T_, bs}, st_);
            prof_->mark("msg_mix");
            layer(slot, ip, pass > 0);
        }
    }
}

void Forward::run(const int32_t* tokens, int n, Logits logits, bool keep_out) {
    if (n < 1 || n > chunk_) throw std::runtime_error("inkling::Forward: chunk width out of range");
    if (pos_ + n > region_rows_) throw std::runtime_error("inkling::Forward: context full");
    T_ = n;
    prof_->begin(n == 1 ? "decode" : "prefill");
    embed(tokens, n);
    prof_->mark("embed");
    nb_ = 0, visit_idx_ = 0;
    for (uint32_t il = 0; il < h_.loop_start; il++) layer(il, il, false);
    loop_passes();
    for (uint32_t il = h_.loop_end; il < h_.n_layer; il++) {
        skip_last_moe_ =
            (!keep_out && !dspark_ && logits == Logits::None && !tap_ && il + 1 == h_.n_layer && n > (int)h_.conv - 1);
        layer(il, il, false);
        skip_last_moe_ = false;
    }
    prof_->mark("layers");
    if (logits != Logits::None) {
        head(logits);
    } else if (dspark_) {
        const int d = (int)h_.d;
        const int64_t bs = (int64_t)kRingLimit * d;
        DepthMix hmix{blocks_, cur_, w_.output_res_query, y_, (int)nb_, 1, d, n, bs};
        hmix.norm[0] = w_.output_norm, hmix.norm_eps = h_.rms_eps;
        depth_mix_batched(hmix, st_);
        capture_feat((int)h_.n_visits(), y_);
        dspark_->inject(feat_buf_, n, n, pos_, st_);
    }
    prof_->mark("head");
    prof_->end();
    last_feat_stride_ = n;
    pos_ += n;
}

const std::vector<float>& Forward::step(int32_t token) {
    if (fast_ && !tap_) return decode(token);
    run(&token, 1, Logits::Last);
    return logits_;
}

const std::vector<float>& Forward::verify(const int32_t* tokens, int n) {
    if (n > kVerify) throw std::runtime_error("inkling::Forward: verify width out of range");
    if (det_steps_ && n > 1) return verify_by_steps(tokens, n);
    if (fast_ && !tap_ && n > 1) return verify_graph(tokens, n);
    recording_steps_ = n > 1;
    try {
        run(tokens, n, Logits::All);
    } catch (...) {
        recording_steps_ = false;
        throw;
    }
    recording_steps_ = false;
    return logits_;
}

// -log p of the token after each of the `count` rows of the last pass (which began at position `base` of the n
// prompt tokens), kVerify rows through the head at a time
void Forward::head_nll(const int32_t* tokens, int total, int base, int count, float* out) {
    for (int first = 0; first < count; first += kVerify) {
        const int g = std::min(kVerify, count - first);
        head_rows(first, g);
        for (int r = 0; r < g; r++) {
            const int at = base + first + r;
            if (at + 1 < total && !backend::is_virtual_token(tokens[at + 1]))
                out[at] = (float)backend::neg_log_p(&logits_[(size_t)r * h_.vocab], h_.vocab_real, tokens[at + 1]);
        }
    }
}

}  // namespace tona::gpu::inkling
