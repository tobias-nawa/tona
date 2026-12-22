// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The decode pass of gpu::inkling::Forward without a host synchronization inside it, and its replay as a HIP graph. The
// first call runs the pass eagerly (the lazy setup of the kernels happens there), the second captures it, every later
// call replays the graph: a visit is about 45 launches, 48 visits a token, and the launch cost of the eager pass was
// most of its time.
#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "backends/hip/kernels/forward_util.h"
#include "backends/hip/platform/graph_raii.h"
#include "backends/hip/runtime/inkling/forward.h"
#include "backends/hip/runtime/inkling/kernels.h"
#include "backends/hip/runtime/inkling/prof.h"
#include "models/inkling/kv_format.h"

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
    const int64_t kv = (int64_t)h.n_head_kv * h.head_dim, d = h.d, T = chunk_w;
    const int64_t local = h.n_visits() - h.n_global_visits();
    const int64_t max_in = (int64_t)std::max<size_t>(
        {2 * (size_t)h.d, (size_t)h.n_head * h.head_dim, (size_t)h.expert_ff, (size_t)h.gate_rank});
    const int64_t chunk = T * 4 * (60 * d + h.n_used * (2 * d + 3 * h.expert_ff) + 3 * max_in / 2);  // work buffers
    return local * (h.window + T) * kv * 4 + (int64_t)h.n_visits() * (h.conv - 1) * (2 * kv + 2 * d) * 8 + chunk +
           (int64_t)h.vocab * 4;
}

int64_t Forward::fp8_core_bytes(const Inkling2LoopModel& m) {
    const Inkling2Hparams& h = m.hp();
    const int64_t d = h.d, qd = (int64_t)h.n_head * h.head_dim, kv = (int64_t)h.n_head_kv * h.head_dim;
    const int64_t per_layer = (3 * d * qd + 2 * d * kv) + (2 * qd + 2 * kv + d) * 4;
    return (int64_t)(h.loop_end - h.loop_start) * per_layer;
}

uint8_t* Forward::alloc_kv8(size_t cells) {
    const size_t row = (size_t)tona::kv8::row_bytes((int)h_.n_head_kv, (int)h_.head_dim);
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
    if (pos_ + 1 > max_ctx_) throw std::runtime_error("inkling::Forward: context full");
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
    if (pos_ + n > max_ctx_) throw std::runtime_error("inkling::Forward: context full");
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

}  // namespace tona::gpu::inkling
