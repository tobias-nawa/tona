// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The decode pass of gpu::inkling::Forward without a host synchronization inside it, and its replay as a HIP graph. The
// first call runs the pass eagerly (the lazy setup of the kernels happens there), the second captures it, every later
// call replays the graph: a visit is about 45 launches, 48 visits a token, and the launch cost of the eager pass was
// most of its time.
#include <cstring>
#include <stdexcept>

#include "backends/hip/kernels/forward_util.h"
#include "backends/hip/runtime/inkling/forward.h"
#include "backends/hip/runtime/inkling/kernels.h"
#include "backends/hip/runtime/inkling/prof.h"

namespace tona::gpu::inkling {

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
    hipGraph_t g = nullptr;
    st_ = cap_;
    try {
        HIPCHECK(hipStreamBeginCapture(cap_, hipStreamCaptureModeThreadLocal));
        decode_body();
        HIPCHECK(hipStreamEndCapture(cap_, &g));
    } catch (...) {
        st_ = nullptr;
        throw;
    }
    st_ = nullptr;
    HIPCHECK(hipGraphInstantiateWithFlags(&exec_, g, 0));
    HIPCHECK(hipGraphDestroy(g));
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
    hipGraph_t g = nullptr;
    st_ = cap_;
    try {
        HIPCHECK(hipStreamBeginCapture(cap_, hipStreamCaptureModeThreadLocal));
        verify_body();
        HIPCHECK(hipStreamEndCapture(cap_, &g));
    } catch (...) {
        st_ = nullptr;
        throw;
    }
    st_ = nullptr;
    HIPCHECK(hipGraphInstantiateWithFlags(&verify_exec_[n], g, 0));
    HIPCHECK(hipGraphDestroy(g));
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
