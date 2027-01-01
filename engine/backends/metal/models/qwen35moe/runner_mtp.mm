// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The MTP layer of a slot, with the Coder's semantics (engine/backends/metal/runner_mtp.mm,
// engine/backends/hip/models/qwen4exp/mega_mtp.cpp): entry p takes the embedding of token p and the target's h at p - 1
// and proposes token p + 1. fill catches the entries up to pos - 1 (KV only) and, with next, computes the entry at pos;
// step chains one entry behind the last with the layer's own h. The target's h is known only for the rows of its last
// pass and the saved row at hlast_pos; other entries are computed with h = 0 and counted as stale. The drafts only
// propose: the target verifies every token.
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "backends/metal/models/qwen35moe/runner.h"
#include "base/env.h"
#include "gguf/quant.h"

namespace tona::metal::q35 {

namespace {

void finish(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) throw std::runtime_error(std::string("Metal: MTP pass failed: ") + cb.error.description.UTF8String);
}

}  // namespace

void Runner::mtp_setup(const Qwen35MoeModel& m) {
    mvocab_ = std::make_unique<MtpVocab>(dev_, *m.output(), m.hp().vocab);
    MtpBufs& mb = pass_.mtp_bufs();
    mb.head = mvocab_->head();
    mb.logits = dev_.floats(mvocab_->rows());
    if (env::integer("TONA_METAL_GPU_PICK", 1) != 0) {
        mb.rows = mvocab_->row_tokens();
        mb.pick_part = dev_.floats(4ULL * 256), mb.pick_out = dev_.floats(4), mb.pick_done = dev_.floats(1);
    }
}

const float* Runner::trunk_h(const Slot& s, int64_t q, bool count) {
    if (hpass_per_slot_) {
        const backend::HLoc at = s.mtp.h_of(q, {s.hpass_n > 0, s.hpass_pos, s.hpass_n});
        mtp_stale_ += count && at.src == backend::HSource::Unknown;
        if (at.src == backend::HSource::Pass) return s.hpass.data() + (uint64_t)at.row * m_.hp().d;
        return at.src == backend::HSource::Saved ? s.hlast.data() : nullptr;
    }
    const backend::HLoc at = s.mtp.h_of(q, {fw_.s == &s, fw_.pos, fw_.n});
    mtp_stale_ += count && at.src == backend::HSource::Unknown;
    if (at.src == backend::HSource::Pass) return pass_.residual().f32() + (uint64_t)at.row * m_.hp().d;
    return at.src == backend::HSource::Saved ? s.hlast.data() : nullptr;
}

// One MTP pass of in.nb entries from in.pos; hs: the h of each (nullptr: zeros)
void Runner::mtp_pass(Slot& s, const int32_t* toks, const float* const* hs, const MtpIn& in) {
    ensure_kv(s, in.pos + in.nb);
    const uint64_t d = m_.hp().d;
    MtpBufs& mb = pass_.mtp_bufs();
    const TensorInfo& et = *m_.tok_embd();
    const uint64_t erb = Weights::shape(et).row_bytes;
    for (int b = 0; b < in.nb; b++) {
        const int32_t tid = backend::table_id(toks[b]);
        if (tid < 0 || (uint32_t)tid >= vocab_) throw std::runtime_error("Metal: MTP token outside the vocab");
        dequantize_row(et.type, et.data + (uint64_t)tid * erb, mb.e.f32() + b * d, (int64_t)d);
        float* hin = mb.hin.f32() + b * d;
        if (hs[b])
            std::memcpy(hin, hs[b], d * sizeof(float));
        else
            std::memset(hin, 0, d * sizeof(float));
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        ComputeEncoderGuard enc_guard{enc};
        pass_.mtp(enc, s.st, in);
        enc_guard.end();
        finish(cb);
    }
    nans_ += pass_.router_nans();
    mtp_passes_++;
    if (in.kv_only) return;
    s.mtp.pos = in.pos, s.mtp.nb = in.nb;
    const float* last = mb.R.f32() + (uint64_t)(in.nb - 1) * d;
    s.hout.assign(last, last + d);
}

backend::MtpPick Runner::mtp_pick() const {
    const MtpBufs& mb = pass_.mtp_bufs();
    return mb.pick_out.b ? gpu_pick(mb.pick_out.f32(), *mvocab_) : host_pick(mb.logits.f32(), *mvocab_);
}

// Decode passes over the entries from min(valid, end_pos) to end_pos (+ 1 with next >= 0); the last one runs the
// head if next >= 0
void Runner::mtp_catch_up(Slot& s, int64_t end_pos, int32_t next) {
    int32_t toks[BMAX];
    const float* hs[BMAX];
    s.mtp.catch_up(
        {s.tokens, end_pos, next}, {BMAX, toks, hs}, [&](int64_t q) { return trunk_h(s, q); },
        [&](int64_t p, int nb, bool last) {
            mtp_pass(s, toks, hs, MtpIn{nb, p, !last, false, s.rope_delta, nullptr});
        });
}

// After a prefill chunk of nb tokens: their entries per GEMM, each with the target's h of the row before (the first
// with h0, the target's h before the chunk); entries left out before the chunk by decode passes first
void Runner::mtp_prefill(Slot& s, const int32_t* tok, int nb, const float* h0) {
    const uint64_t d = m_.hp().d;
    const int64_t pos0 = s.pos - nb;
    mtp_catch_up(s, pos0, -1);
    // The residual rows are read on the host before each part: the part's own pass leaves the target's R untouched
    const float* R = pass_.residual().f32();
    std::vector<const float*> hs(pass_.mtp_part());
    for (int t0 = 0; t0 < nb; t0 += pass_.mtp_part()) {
        const int n = std::min(pass_.mtp_part(), nb - t0);
        for (int i = 0; i < n; i++) hs[i] = t0 + i == 0 ? h0 : R + (uint64_t)(t0 + i - 1) * d;
        mtp_pass(s, tok + t0, hs.data(), MtpIn{n, pos0 + t0, true, true, s.rope_delta, image_rows_});
    }
    const float* last = R + (uint64_t)(nb - 1) * d;
    s.hlast.assign(last, last + d);
    s.mtp.after_prefill(s.pos);
    s.mtp.nb = 0;
}

backend::MtpPick Runner::mtp_fill(int32_t next) {
    if (!has_mtp()) throw std::runtime_error("Metal backend: no MTP layer");
    check_idle("mtp_fill");
    Slot& s = cur();
    mvocab_->sync(s.tokens, next, s.mtp.scan);
    if (s.pos + (next >= 0) > max_ctx_) throw std::runtime_error("Metal: context full");
    mtp_catch_up(s, s.pos, next);
    // The target's h at pos - 1 for the next fill: after a rollback of the sequence the start would be missing
    const float* hl = trunk_h(s, s.pos - 1, false);
    if (hl && hl != s.hlast.data()) s.hlast.assign(hl, hl + m_.hp().d);
    s.mtp.after_fill(s.pos, -1, hl != nullptr);
    return next >= 0 ? mtp_pick() : backend::MtpPick{};
}

backend::MtpPick Runner::mtp_step(int32_t tok) {
    if (!has_mtp()) throw std::runtime_error("Metal backend: no MTP layer");
    check_idle("mtp_step");
    Slot& s = cur();
    if (s.mtp.nb == 0) throw std::logic_error("Metal backend: mtp_step without a fill");
    const int64_t pos = s.mtp.next_pos();
    if (pos >= max_ctx_) throw std::runtime_error("Metal: context full");
    const float* h = s.hout.data();
    mtp_pass(s, &tok, &h, MtpIn{1, pos, false, false, s.rope_delta, nullptr});
    return mtp_pick();
}

}  // namespace tona::metal::q35
