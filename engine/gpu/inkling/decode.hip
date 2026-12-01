// The decode pass of gpu::inkling::Forward without a host synchronization inside it, and its replay as a HIP graph. The
// first call runs the pass eagerly (the lazy setup of the kernels happens there), the second captures it, every later
// call replays the graph: a visit is about 45 launches, 48 visits a token, and the launch cost of the eager pass was
// most of its time.
#include <cstring>
#include <stdexcept>

#include "gpu/forward_util.h"
#include "gpu/inkling/forward.h"
#include "gpu/inkling/kernels.h"
#include "gpu/inkling/prof.h"

namespace tona::gpu::inkling {

// Everything one token does on the device: norm of the embedding row, the 48 visits, the head
void Forward::decode_body() {
    rms_rows({cur_, w_.tok_norm, cur_, 1, (int)h_.d, h_.rms_eps}, st_);
    prof_->mark("embed");
    nb_ = 0;
    for (uint32_t il = 0; il < h_.loop_start; il++) layer(il, il, false);
    loop_passes();
    for (uint32_t il = h_.loop_end; il < h_.n_layer; il++) layer(il, il, false);
    prof_->mark("layers");
    head(Logits::Last);
}

void Forward::fork_begin(int k) {
    if (!forking_) return;
    main_ = st_;
    HIPCHECK(hipEventRecord(fork_ev_, st_));
    HIPCHECK(hipStreamWaitEvent(side_[k], fork_ev_, 0));
    st_ = side_[k];
}

void Forward::fork_end(int k) {
    if (!forking_) return;
    HIPCHECK(hipEventRecord(done_ev_[k], st_));
    st_ = main_;
}

void Forward::fork_join(int k) {
    if (forking_) HIPCHECK(hipStreamWaitEvent(st_, done_ev_[k], 0));
}

void Forward::capture_decode() {
    HIPCHECK(hipStreamCreateWithFlags(&cap_, hipStreamNonBlocking));
    forking_ = (fuse_ & kFuseFork) != 0;
    if (forking_) {
        for (int k = 0; k < kBranches; k++) {
            HIPCHECK(hipStreamCreateWithFlags(&side_[k], hipStreamNonBlocking));
            HIPCHECK(hipEventCreateWithFlags(&done_ev_[k], hipEventDisableTiming));
        }
        HIPCHECK(hipEventCreateWithFlags(&fork_ev_, hipEventDisableTiming));
    }
    hipGraph_t g = nullptr;
    st_ = cap_;
    try {
        HIPCHECK(hipStreamBeginCapture(cap_, hipStreamCaptureModeThreadLocal));
        decode_body();
        HIPCHECK(hipStreamEndCapture(cap_, &g));
    } catch (...) {
        st_ = nullptr;
        forking_ = false;
        throw;
    }
    st_ = nullptr;
    forking_ = false;  // the graph holds the branches; an eager pass after it runs on one stream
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
    pos_++;
    return logits_;
}

}  // namespace tona::gpu::inkling
