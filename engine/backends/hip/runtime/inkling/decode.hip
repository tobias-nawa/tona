// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The decode pass of gpu::inkling::Forward without a host synchronization inside it, and its replay as a HIP graph. The
// first call runs the pass eagerly (the lazy setup of the kernels happens there), the second captures it, every later
// call replays the graph: a visit is about 45 launches, 48 visits a token, and the launch cost of the eager pass was
// most of its time.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "backends/hip/kernels/forward_util.h"
#include "backends/hip/platform/graph_raii.h"
#include "backends/hip/runtime/inkling/dspark.h"
#include "backends/hip/runtime/inkling/forward.h"
#include "backends/hip/runtime/inkling/graph_cost.h"
#include "backends/hip/runtime/inkling/kernels.h"
#include "backends/hip/runtime/inkling/prof.h"
#include "core/host_logits.h"
#include "gguf/quant.h"
#include "models/inkling/kv_format.h"
#include "models/inkling/vram_geometry.h"

namespace tona::gpu::inkling {

namespace {

struct StreamResetGuard {
    hipStream_t& target;
    ~StreamResetGuard() { target = nullptr; }
};

}  // namespace

size_t Forward::weight_bytes(const Inkling2LoopModel& m) {
    size_t bytes = 0;
    for (const TensorInfo& t : m.gguf().tensors()) bytes += t.bytes;
    return bytes - m.tok_embd()->bytes;
}

size_t Forward::expert_weight_bytes(const Inkling2LoopModel& m) {
    size_t bytes = 0;
    for (int64_t b : layer_expert_weight_bytes(m)) bytes += (size_t)b;
    return bytes;
}

std::vector<int64_t> Forward::layer_expert_weight_bytes(const Inkling2LoopModel& m) {
    std::vector<int64_t> out;
    out.reserve(m.layers().size());
    for (const Inkling2Layer& L : m.layers()) {
        int64_t b = 0;
        if (L.moe.gate_exps) b += (int64_t)L.moe.gate_exps->bytes;
        if (L.moe.down_exps) b += (int64_t)L.moe.down_exps->bytes;
        out.push_back(b);
    }
    return out;
}

int64_t Forward::fixed_bytes(const Inkling2LoopModel& m, int chunk_w) {
    const Inkling2Hparams& h = m.hp();
    tona::inkling::BufferShape s;
    s.d = h.d, s.n_head = h.n_head, s.n_head_kv = h.n_head_kv, s.head_dim = h.head_dim, s.expert_ff = h.expert_ff;
    s.gate_rank = h.gate_rank, s.n_used = h.n_used, s.conv = h.conv, s.window = h.window, s.vocab = h.vocab;
    s.visits = h.n_visits(), s.global_visits = h.n_global_visits();
    return tona::inkling::hip_fixed_buffer_bytes(s, chunk_w);
}

int64_t Forward::fp8_core_bytes(const Inkling2LoopModel& m) {
    const Inkling2Hparams& h = m.hp();
    const int64_t d = h.d, qd = (int64_t)h.n_head * h.head_dim, kv = (int64_t)h.n_head_kv * h.head_dim;
    const int64_t per_layer = (3 * d * qd + 2 * d * kv) + (2 * qd + 2 * kv + d) * 4;
    return (int64_t)(h.loop_end - h.loop_start) * per_layer;
}

uint8_t* Forward::alloc_kv8(size_t cells) {
    const size_t row = (size_t)tona::kv8::row_bytes((int)h_.n_head_kv, (int)h_.head_dim, kv_row_format());
    return reinterpret_cast<uint8_t*>(alloc(cells * row / sizeof(float)));
}

int64_t Forward::bytes_per_position(const Inkling2LoopModel& m) {
    const Inkling2Hparams& h = m.hp();
    return tona::inkling::kv_bytes_per_position(h);
}

// Everything one token does on the device: norm of the embedding row, the 48 visits, the head
void Forward::decode_body() {
    rms_rows({cur_, w_.tok_norm, cur_, 1, (int)h_.d, h_.rms_eps}, st_);
    prof_->mark("embed");
    nb_ = 0, visit_idx_ = 0;
    for (uint32_t il = 0; il < h_.loop_start; il++) layer(il, il, false);
    loop_passes();
    for (uint32_t il = h_.loop_end; il < h_.n_layer; il++) layer(il, il, false);
    prof_->mark("layers");
    head(Logits::Last);
}

void Forward::capture_decode() {
    GraphCost cost{"decode", row0_};
    if (!cap_) HIPCHECK(hipStreamCreateWithFlags(&cap_, hipStreamNonBlocking));
    HipGraphHandle g;
    st_ = cap_;
    {
        StreamResetGuard reset{st_};
        HipStreamCaptureGuard cap{cap_, hipStreamCaptureModeThreadLocal};
        decode_body();
        cap.end(g);
    }
    HIPCHECK(hipGraphInstantiateWithFlags(&exec_, g.get(), 0));
}

const std::vector<float>& Forward::decode(int32_t token) {
    if (pos_ + 1 > region_rows_) throw std::runtime_error("inkling::Forward: context full");
    T_ = 1;
    embed_upload(&token, 1);
    HIPCHECK(hipMemcpy(pos_dev_, &pos_, sizeof pos_, hipMemcpyHostToDevice));
    decoding_ = true;
    try {
        if (graph_on_ && warm_) {
            if (!exec_) capture_decode();
            HIPCHECK(hipGraphLaunch(exec_, nullptr));
        } else {
            if (!graph_on_) prof_->begin("decode");
            decode_body();
            prof_->mark("head");
            prof_->end();
        }
    } catch (...) {
        decoding_ = false;
        throw;
    }
    decoding_ = false;
    warm_ = true;
    HIPCHECK(hipMemcpyAsync(logits_pin_, logits_w_, h_.vocab * sizeof(float), hipMemcpyDeviceToHost, nullptr));
    HIPCHECK(hipStreamSynchronize(nullptr));
    std::memcpy(logits_.data(), logits_pin_, h_.vocab * sizeof(float));
    last_feat_stride_ = 1;
    pos_++;
    return logits_;
}

void Forward::verify_body() {
    rms_rows({cur_, w_.tok_norm, cur_, T_, (int)h_.d, h_.rms_eps}, st_);
    nb_ = 0, visit_idx_ = 0;
    for (uint32_t il = 0; il < h_.loop_start; il++) layer(il, il, false);
    loop_passes();
    for (uint32_t il = h_.loop_end; il < h_.n_layer; il++) layer(il, il, false);
    head(Logits::All);
}

void Forward::capture_verify(int n) {
    GraphCost cost{"verify", row0_};
    if (!cap_) HIPCHECK(hipStreamCreateWithFlags(&cap_, hipStreamNonBlocking));
    HipGraphHandle g;
    st_ = cap_;
    {
        StreamResetGuard reset{st_};
        HipStreamCaptureGuard cap{cap_, hipStreamCaptureModeThreadLocal};
        verify_body();
        cap.end(g);
    }
    HIPCHECK(hipGraphInstantiateWithFlags(&verify_exec_[n], g.get(), 0));
}

void Forward::verify_dispatch(int n) {
    if (graph_on_ && verify_warm_[n] && !prof_->on()) {
        if (!verify_exec_[n]) capture_verify(n);
        HIPCHECK(hipGraphLaunch(verify_exec_[n], nullptr));
        return;
    }
    const bool prof = prof_->on() && verify_warm_[n];
    if (prof) prof_->begin("verify");
    verify_body();
    if (!prof) return;
    prof_->end();
    static int pcnt = 0;
    if (++pcnt == 3) prof_->dump();
}

const std::vector<float>& Forward::verify_graph(const int32_t* tokens, int n) {
    if (pos_ + n > region_rows_) throw std::runtime_error("inkling::Forward: context full");
    T_ = n;
    embed_upload(tokens, n);
    HIPCHECK(hipMemcpy(pos_dev_, &pos_, sizeof pos_, hipMemcpyHostToDevice));
    verifying_ = true;
    recording_steps_ = true;
    try {
        verify_dispatch(n);
    } catch (...) {
        verifying_ = false;
        recording_steps_ = false;
        throw;
    }
    verifying_ = false;
    recording_steps_ = false;
    verify_warm_[n] = true;
    const size_t n_floats = (size_t)n * h_.vocab;
    HIPCHECK(hipMemcpyAsync(logits_pin_, logits_w_, n_floats * sizeof(float), hipMemcpyDeviceToHost, nullptr));
    HIPCHECK(hipStreamSynchronize(nullptr));
    std::memcpy(logits_.data(), logits_pin_, n_floats * sizeof(float));
    last_feat_stride_ = n;
    pos_ += n;
    return logits_;
}

// The tokens of a verify pass one by one through the decode pass. The conv state after every token goes to hist_steps_
// (what rollback(m) reads) and the features of the drafter to feat_stage_, laid out as the wide pass leaves them
// ([target][token][d]), so the commit of m < n tokens and the drafter see what they see after a wide pass.
const std::vector<float>& Forward::verify_by_steps(const int32_t* tokens, int n) {
    const size_t d = h_.d, V = h_.vocab;
    det_rows_.resize((size_t)n * V);
    if (dspark_ && !feat_stage_) feat_stage_ = alloc((size_t)DSpark::kTargets * kVerify * d);
    for (int i = 0; i < n; i++) {
        const std::vector<float>& lg = step(tokens[i]);
        std::memcpy(&det_rows_[(size_t)i * V], lg.data(), V * sizeof(float));
        copy_d2d(hist_steps_ + (size_t)i * hist_floats_, hist_, hist_floats_);
        for (int k = 0; dspark_ && k < DSpark::kTargets; k++)
            copy_d2d(feat_stage_ + ((size_t)k * n + i) * d, feat_buf_ + (size_t)k * d, d);  // T_ = 1: [target][d]
    }
    for (int k = 0; dspark_ && k < DSpark::kTargets; k++)
        copy_d2d(feat_buf_ + (size_t)k * n * d, feat_stage_ + (size_t)k * n * d, (size_t)n * d);
    last_feat_stride_ = n;
    return det_rows_;
}

// TONA_DECODE_DIAG=1: one line per prompt chunk with its time and the experts it read from host RAM
struct Forward::ChunkDiag {
    explicit ChunkDiag(Forward& f) : f_(f), on_(env::flag("TONA_DECODE_DIAG")) {
        if (on_) r0_ = f_.reads_.totals(), t0_ = std::chrono::steady_clock::now();
    }
    void report(int tokens) const {
        if (!on_) return;
        HIPCHECK(hipStreamSynchronize(f_.st_));
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
        const ReadTotals r = f_.reads_.totals();
        const double mb = (r.host_bytes - r0_.host_bytes) / 1048576.0;
        std::fprintf(stderr,
                     "  DIAG chunk of %d tokens in %.0f ms: %lld MoE visits, %lld host experts read, %.0f MB from host "
                     "RAM (%.1f GB/s of the chunk time)\n",
                     tokens, s * 1e3, (long long)(r.wide_passes - r0_.wide_passes),
                     (long long)(r.wide_host_experts - r0_.wide_host_experts), mb, mb / 1024.0 / s);
    }
    Forward& f_;
    bool on_;
    ReadTotals r0_;
    std::chrono::steady_clock::time_point t0_;
};

// Mixed text + virtual image chunk: text rows get device tok_norm bit-identically, then virtual rows overwrite cur_
// after tok_norm so image embeddings never pass through tok_embd_norm (llama.cpp src/models/inkling2.cpp:284-287).
void Forward::embed_image_rows(const int32_t* tokens, int n) {
    const uint32_t d = h_.d;
    const GgmlTypeInfo* ti = ggml_type_info(m_.tok_embd()->type);
    const int64_t rb = (int64_t)d / ti->block_elems * ti->block_bytes;
    backend::check_prompt_ids(tokens, n, h_.vocab_real, true, "inkling::Forward embed");
    std::vector<float> text_emb((size_t)n * d, 0.0f);
    bool any_text = false;
    for (int t = 0; t < n; t++) {
        if (backend::is_virtual_token(tokens[t])) continue;
        any_text = true;
        dequantize_row(m_.tok_embd()->type, static_cast<const uint8_t*>(w_.tok_embd) + tokens[t] * rb,
                       text_emb.data() + (size_t)t * d, d);
    }
    if (any_text) {
        HIPCHECK(hipMemcpyAsync(cur_, text_emb.data(), text_emb.size() * sizeof(float), hipMemcpyHostToDevice, st_));
        rms_rows({cur_, w_.tok_norm, cur_, n, (int)d, h_.rms_eps}, st_);
    }
    std::vector<float> span;
    for (int t = 0; t < n;) {
        if (!backend::is_virtual_token(tokens[t])) {
            ++t;
            continue;
        }
        int end = t + 1;
        while (end < n && backend::is_virtual_token(tokens[end])) ++end;
        const size_t rows = (size_t)(end - t);
        span.resize(rows * d);
        for (int k = t; k < end; ++k) {
            const float* src = backend::image_row(image_rows_, tokens[k]);
            std::memcpy(span.data() + (size_t)(k - t) * d, src, (size_t)d * sizeof(float));
        }
        HIPCHECK(
            hipMemcpyAsync(cur_ + (size_t)t * d, span.data(), span.size() * sizeof(float), hipMemcpyHostToDevice, st_));
        t = end;
    }
}

void Forward::prefill(const int32_t* tokens, int n, std::vector<float>* nll) {
    if (nll) backend::check_prompt_ids(tokens, n, h_.vocab_real, image_rows_ != nullptr, "inkling::Forward prefill");
    if (nll) nll->assign(n > 1 ? static_cast<size_t>(n - 1) : 0, 0.0f);
    if (det_steps_ && !nll) return prefill_by_steps(tokens, n);
    for (int i = 0; i < n; i += chunk_) {
        if (backend::prefill_stop_requested(stop_)) throw backend::PrefillAborted();
        const int c = std::min(chunk_, n - i);
        const ChunkDiag diag(*this);
        run(tokens + i, c, Logits::None, nll != nullptr);
        diag.report(c);
        if (nll) head_nll(tokens, n, i, c, nll->data());
    }
}

// A prefill without NLL one token at a time through the decode pass: the state after it is that of decoding the
// tokens, whatever the cuts of the prompt were (a cached prefix and a cold run end in the same bytes)
void Forward::prefill_by_steps(const int32_t* tokens, int n) {
    for (int i = 0; i < n; i++) {
        if (backend::prefill_stop_requested(stop_)) throw backend::PrefillAborted();
        if (image_rows_ && backend::is_virtual_token(tokens[i])) {
            run(tokens + i, 1, Logits::None, false);
            continue;
        }
        step(tokens[i]);
        if (dspark_) dspark_->inject(feat_buf_, 1, 1, pos_ - 1, st_);
    }
}

}  // namespace tona::gpu::inkling
