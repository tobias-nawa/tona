// Forward pass of Inkling-2-Mini (model/inkling2_loop.h) on the GPU, version 1: one token at a time, one kernel per
// step, activations in F32, KV caches in F32, all weights resident in VRAM (the embedding stays on the host). The
// visit list, state per visit and block states follow the CPU oracle (cpu/ref_inkling2_loop.cpp), the arithmetic is the
// same; the experts the router picked are read back to the host (one synchronization per visit). Written for
// correctness against the oracle first; the program for speed (graph or megakernel) replaces the host loop later.
#pragma once

#include <cstdint>
#include <functional>
#include <vector>

#include "gpu/inkling/weights.h"
#include "model/inkling2_loop.h"

namespace tona::gpu::inkling {

class Forward {
public:
    // Called with a named intermediate (the oracle's trace names: Qcur, Kcur, Vcur, Rcur, attn_out, ffn_inp, ffn_out,
    // l_out, result_norm) and the visit slot; only when set
    using Tap = std::function<void(const char* name, uint32_t slot, const std::vector<float>& values)>;

    // max_ctx: positions of the global layers' caches
    Forward(const Inkling2LoopModel& m, int64_t max_ctx);
    ~Forward();
    Forward(const Forward&) = delete;
    Forward& operator=(const Forward&) = delete;

    // One token at the next position; returns the logits [vocab] (-inf beyond the tokenizer's vocabulary)
    const std::vector<float>& step(int32_t token);
    void reset();
    int64_t pos() const { return pos_; }
    size_t vram_bytes() const { return w_.vram + vram_; }
    void set_tap(Tap t) { tap_ = std::move(t); }

    // VRAM the caches and the weights take, for the choice of the context before the weights go up: the weights (all
    // tensors but the embedding), the buffers independent of the context (window rings, states), and the bytes per
    // position of the global layers' caches and the attention scratch
    static size_t weight_bytes(const Inkling2LoopModel& m);
    static int64_t fixed_bytes(const Inkling2LoopModel& m);
    static int64_t bytes_per_position(const Inkling2LoopModel& m);

private:
    using Ptr = const float*;
    struct Slot {
        float *hist_k, *hist_v, *hist_o, *hist_f;  // [taps-1][channels]
        float *K, *V;                              // [ring or max_ctx][n_head_kv x head_dim]
    };

    float* alloc(size_t floats);
    void mv(const DevMat& m, const float* x, float* y);
    void note(const char* name, uint32_t slot, const float* p, size_t n);
    void control(const Ctrl& c, const float* cur, const float* msg, float* out);

    void layer(uint32_t slot, uint32_t ip, bool messages);
    void attention_inputs(uint32_t ip, bool messages);
    void attention(uint32_t slot, uint32_t ip);
    void attention_qkvr(const DevLayer& L, Slot& S, uint32_t slot);
    void moe(const DevLayer& L, uint32_t slot);
    void head();

    const Inkling2LoopModel& m_;
    const Inkling2Hparams& h_;
    Weights w_;
    int64_t pos_ = 0, max_ctx_;
    float tau_ = 1.0f;
    Tap tap_;
    std::vector<Slot> slots_;
    std::vector<void*> allocs_;
    size_t vram_ = 0;

    // Work buffers (device)
    float *cur_, *prelude_, *bank_out_, *blocks_, *bank_, *msgs_, *mixed_, *in_[3], *x_, *y_, *tmp_;
    float *q_, *r_, *sink_, *k_, *v_, *kd_, *vd_, *kc_, *vc_, *o_, *g_, *oproj_, *attn_, *ffn_inp_, *f_, *acc_;
    float *ctl_in_, *ctl_gate_, *ctl_gain_, *ctl_forget_, *router_, *gu_, *act_, *eout_, *scratch_, *logits_w_;
    float* w_dev_;
    int32_t* idx_dev_;
    _Float16* xh_;
    const float* in_ptr_[3] = {};
    uint32_t nb_ = 0;  // block states in blocks_
    std::vector<float> logits_, embed_;
};

}  // namespace tona::gpu::inkling
