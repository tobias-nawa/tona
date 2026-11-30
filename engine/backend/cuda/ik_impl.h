// Internal state of IkForward (ik_forward.cu, ik_visit.cu): weights on the device, the state of every visit slot, the
// block list of the depth attention and the scratch vectors of one token.
#pragma once
#include <string>
#include <unordered_map>
#include <vector>

#include "backend/cuda/device.h"
#include "backend/cuda/ik_forward.h"
#include "backend/cuda/kernels/ik_attn.h"
#include "backend/cuda/kernels/ik_conv.h"
#include "backend/cuda/kernels/ik_head.h"
#include "backend/cuda/kernels/ik_mix.h"
#include "backend/cuda/kernels/ik_moe.h"
#include "backend/cuda/kernels/matvec.h"
#include "cpu/ref_ops.h"

namespace tona::cuda {

// An int8 copy of a vector the matvecs read (per 32 values with a scale)
struct IkQuantX {
    DevBuf xq, meta;
};

// The state of one visit: convolution histories of K, V, the attention output and the MoE output, and the KV cache
struct IkSlot {
    DevBuf hist_k, hist_v, hist_o, hist_f, kc, vc;
};

struct IkForward::Impl {
    Impl(const Inkling2LoopModel& model, int64_t max_ctx);
    void reset();

    // Weights
    const DevBuf& raw(const TensorInfo& t);  // the bytes of a tensor, uploaded once
    const float* w32(const TensorInfo& t);   // a small tensor as F32, uploaded once
    // Scratch vector of n floats under a name, allocated on first use
    float* sc(const char* name, size_t n);

    // Building blocks on the device
    void quantize(IkQuantX& q, const float* x, int k, int n_vecs);
    void mv(const TensorInfo& w, IkQuantX& q, const float* x, float* y);  // y = w x for the input quantized in q
    void mix(const std::vector<const float*>& oldest_first, const float* last, const float* queries, int nq,
             float* out);
    void control(const Inkling2Loop& L, int c, float* x, const float* message);
    void rms(float* x, const TensorInfo* weight);  // in place
    void conv(DevBuf& hist, const float* x, const float* w, float* out, const float* dyn, int channels);
    void note(const char* name, uint32_t slot, const float* dev, size_t n);
    void copy(float* dst, const float* src, size_t n);

    std::vector<float> step(int32_t token, ref::Trace* tr);

    // One visit
    void run_visit(const Inkling2Visit& v);
    void begin_visit(const Inkling2Visit& v);
    void attention_inputs(const Inkling2Visit& v, float* in[3]);
    void attention(const Inkling2Visit& v, float* in[3], float* out);
    void attention_core(const Inkling2Visit& v, float* in[3]);
    void moe(const Inkling2Layer& L, float* y, float* out);
    void head(std::vector<float>& logits);
    std::vector<const float*> block_ptrs() const;

    const Inkling2LoopModel& m;
    const Inkling2Hparams& h;
    std::vector<Inkling2Visit> sched;
    int64_t max_ctx;
    int64_t pos = 0;
    ref::Trace* trace = nullptr;
    int ring_len = 0;
    std::unordered_map<const TensorInfo*, DevBuf> raw_, f32_;
    std::unordered_map<std::string, DevBuf> scratch_;
    std::vector<IkSlot> slots;
    std::vector<DevBuf> blocks, bank;  // the residual block states and the bank of the loop messages
    int n_blocks = 0, n_bank = 0, prelude_blocks = 0;
    IkQuantX qx_in[3], qx_o, qx_y, qx_act, qx_head;
};

}  // namespace tona::cuda
