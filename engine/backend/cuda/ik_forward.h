// Forward pass of Inkling-2-Mini on the CUDA backend: one token at a time through the visit list of the model module
// (Inkling2Hparams::schedule), every block a kernel of kernels/ik_*.h. Built for correctness first: all launches on the
// default stream, no CUDA graphs, the weights uploaded on first use, F16 KV cache. Returns the logits like the CPU
// oracle (ref::Inkling2Oracle) and fills the same trace.
#pragma once
#include <cstdint>
#include <memory>
#include <vector>

#include "cpu/ref.h"
#include "model/inkling2_loop.h"

namespace tona::cuda {

class IkForward {
public:
    // max_ctx: positions of the global layers' KV cache
    IkForward(const Inkling2LoopModel& m, int64_t max_ctx);
    ~IkForward();
    IkForward(const IkForward&) = delete;
    IkForward& operator=(const IkForward&) = delete;

    // The logits [vocab] (rows beyond the tokenizer's vocabulary are -inf); the trace as ref::Inkling2Oracle::step
    std::vector<float> step(int32_t token, ref::Trace* trace = nullptr);
    int64_t pos() const;
    void reset();

    struct Impl;

private:
    std::unique_ptr<Impl> p_;
};

}  // namespace tona::cuda
