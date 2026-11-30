#include <algorithm>
#include <cmath>

#include "gpu/forward_util.h"
#include "gpu/gemm.h"
#include "gpu/inkling/forward.h"
#include "gpu/inkling/kernels.h"
#include "model/quant.h"

namespace tona::gpu::inkling {

namespace {

constexpr int kRingLimit = 12;  // block states the depth attention can hold (the loop pushes 4 at most)
constexpr int kMaxIn = 4608;    // the longest input of a matvec (the controllers)
constexpr uint32_t kGemmTypes[] = {16, 17, 19};  // IQ2_XXS, IQ2_XS, IQ1_S: no standalone matvec, the GEMM at width 1

bool gemm_type(uint32_t type) {
    return std::find(std::begin(kGemmTypes), std::end(kGemmTypes), type) != std::end(kGemmTypes);
}

}  // namespace

float* Forward::alloc(size_t floats) {
    void* p;
    HIPCHECK(hipMalloc(&p, floats * sizeof(float) + kMatvecReadPad));
    HIPCHECK(hipMemset(p, 0, floats * sizeof(float)));
    allocs_.push_back(p);
    vram_ += floats * sizeof(float);
    return static_cast<float*>(p);
}

Forward::Forward(const Inkling2LoopModel& m, int64_t max_ctx) : m_(m), h_(m.hp()), w_(m), max_ctx_(max_ctx) {
    const size_t d = h_.d, kv = (size_t)h_.n_head_kv * h_.head_dim, qd = (size_t)h_.n_head * h_.head_dim;
    const size_t hist = h_.conv - 1;
    cur_ = alloc(d), prelude_ = alloc(d), bank_out_ = alloc(d), x_ = alloc(d), y_ = alloc(d), tmp_ = alloc(d);
    blocks_ = alloc(kRingLimit * d), bank_ = alloc(kRingLimit * d), msgs_ = alloc(4 * d), mixed_ = alloc(3 * d);
    for (auto& p : in_) p = alloc(d);
    q_ = alloc(qd), r_ = alloc((size_t)h_.n_head * h_.rel), sink_ = alloc(h_.n_head), k_ = alloc(kv), v_ = alloc(kv);
    kd_ = alloc(32), vd_ = alloc(32), kc_ = alloc(kv), vc_ = alloc(kv), o_ = alloc(qd), g_ = alloc(qd);
    oproj_ = alloc(d), attn_ = alloc(d), ffn_inp_ = alloc(d), f_ = alloc(d), acc_ = alloc(d);
    ctl_in_ = alloc(2 * d), ctl_gate_ = alloc(h_.gate_rank), ctl_gain_ = alloc(d), ctl_forget_ = alloc(d);
    router_ = alloc(h_.n_expert), gu_ = alloc(2 * h_.expert_ff), act_ = alloc(h_.expert_ff), eout_ = alloc(d);
    scratch_ = alloc((size_t)h_.n_head * (max_ctx + 1)), logits_w_ = alloc(h_.vocab), w_dev_ = alloc(h_.n_used);
    idx_dev_ = reinterpret_cast<int32_t*>(alloc(h_.n_used));
    xh_ = reinterpret_cast<_Float16*>(alloc(kMaxIn / 2));
    slots_.resize(h_.n_visits());
    for (Slot& s : slots_) {
        s.hist_k = alloc(hist * kv), s.hist_v = alloc(hist * kv), s.hist_o = alloc(hist * d),
        s.hist_f = alloc(hist * d);
        s.K = s.V = nullptr;
    }
    // Slot numbering of the oracle: the layers' own slots first, then the core passes after the first
    const uint32_t n_core = h_.loop_end - h_.loop_start;
    for (uint32_t slot = 0; slot < slots_.size(); slot++) {
        const uint32_t il = slot < h_.n_layer ? slot : h_.loop_start + (slot - h_.n_layer) % n_core;
        const size_t cells = h_.is_local(il) ? h_.window : (size_t)max_ctx;
        slots_[slot].K = alloc(cells * kv), slots_[slot].V = alloc(cells * kv);
    }
    logits_.resize(h_.vocab);
    embed_.resize(d);
}

Forward::~Forward() {
    for (void* p : allocs_) (void)hipFree(p);
}

size_t Forward::weight_bytes(const Inkling2LoopModel& m) {
    size_t bytes = 0;
    for (const TensorInfo& t : m.gguf().tensors()) bytes += t.bytes;
    return bytes - m.tok_embd()->bytes;
}

int64_t Forward::fixed_bytes(const Inkling2LoopModel& m) {
    const Inkling2Hparams& h = m.hp();
    const int64_t kv = (int64_t)h.n_head_kv * h.head_dim;
    const int64_t local = h.n_visits() - h.n_global_visits();
    return local * h.window * kv * 8 + (int64_t)h.n_visits() * (h.conv - 1) * (2 * kv + 2 * h.d) * 4 + (64LL << 20);
}

int64_t Forward::bytes_per_position(const Inkling2LoopModel& m) {
    const Inkling2Hparams& h = m.hp();
    return (int64_t)h.n_global_visits() * h.n_head_kv * h.head_dim * 8 + (int64_t)h.n_head * 4;
}

void Forward::reset() {
    pos_ = 0;
    const size_t hist = h_.conv - 1, kv = (size_t)h_.n_head_kv * h_.head_dim, d = h_.d;
    for (Slot& s : slots_) {
        HIPCHECK(hipMemset(s.hist_k, 0, hist * kv * 4));
        HIPCHECK(hipMemset(s.hist_v, 0, hist * kv * 4));
        HIPCHECK(hipMemset(s.hist_o, 0, hist * d * 4));
        HIPCHECK(hipMemset(s.hist_f, 0, hist * d * 4));
    }
}

void Forward::mv(const DevMat& m, const float* x, float* y) {
    if (!gemm_type(m.type)) {
        matvec({m.type, m.in, m.rows, m.w, x, y});
        return;
    }
    to_f16(x, xh_, (int)m.in, nullptr);
    const GemmQSeg seg{xh_,
                       static_cast<const uint8_t*>(m.w),
                       y,
                       1,
                       (int32_t)m.rows,
                       (int32_t)m.in,
                       (int32_t)m.in,
                       (int32_t)m.rows,
                       type_row_bytes(m.type, m.in)};
    gemm_q(m.type, &seg, 1);
}

void Forward::note(const char* name, uint32_t slot, const float* p, size_t n) {
    if (!tap_) return;
    std::vector<float> v(n);
    HIPCHECK(hipMemcpy(v.data(), p, n * sizeof(float), hipMemcpyDeviceToHost));
    tap_(name, slot, v);
}

void Forward::head() {
    const uint32_t d = h_.d;
    depth_mix({blocks_, cur_, w_.output_res_query, x_, (int)nb_, 1, (int)d}, nullptr);
    rms_rows({x_, w_.output_norm, x_, 1, (int)d, h_.rms_eps}, nullptr);
    note("result_norm", 0, x_, d);
    mv(w_.output, x_, logits_w_);
    softcap(logits_w_, (int)h_.vocab_real, (int)h_.vocab, h_.final_softcap, nullptr);
    HIPCHECK(hipMemcpy(logits_.data(), logits_w_, logits_.size() * sizeof(float), hipMemcpyDeviceToHost));
}

const std::vector<float>& Forward::step(int32_t token) {
    if (token < 0 || token >= (int32_t)h_.vocab_real)
        throw std::runtime_error("inkling::Forward: token outside the vocabulary");
    if (pos_ >= max_ctx_) throw std::runtime_error("inkling::Forward: context full");
    const uint32_t d = h_.d;
    // The embedding row is on the host; its norm (with weight) runs on the device
    const GgmlTypeInfo* ti = ggml_type_info(m_.tok_embd()->type);
    const int64_t rb = (int64_t)d / ti->block_elems * ti->block_bytes;
    dequantize_row(m_.tok_embd()->type, static_cast<const uint8_t*>(w_.tok_embd) + token * rb, embed_.data(), d);
    HIPCHECK(hipMemcpy(cur_, embed_.data(), d * sizeof(float), hipMemcpyHostToDevice));
    rms_rows({cur_, w_.tok_norm, cur_, 1, (int)d, h_.rms_eps}, nullptr);
    tau_ = 1.0f + h_.log_alpha * std::log(std::max(1.0f, (float)(pos_ + 1) / (float)h_.log_floor));

    nb_ = 0;
    const uint32_t start = h_.loop_start, end = h_.loop_end, n_core = end - start;
    for (uint32_t il = 0; il < start; il++) layer(il, il, false);
    HIPCHECK(hipMemcpy(prelude_, cur_, d * 4, hipMemcpyDeviceToDevice));
    const uint32_t prelude_nb = nb_;
    for (uint32_t pass = 0; pass < h_.loop_count; pass++) {
        uint32_t bank_nb = 0;
        if (pass > 0) {
            bank_nb = nb_ - (prelude_nb + 1);
            HIPCHECK(hipMemcpy(bank_, blocks_ + (size_t)(prelude_nb + 1) * d, (size_t)bank_nb * d * 4,
                               hipMemcpyDeviceToDevice));
            HIPCHECK(hipMemcpy(bank_out_, cur_, d * 4, hipMemcpyDeviceToDevice));
            HIPCHECK(hipMemcpy(cur_, prelude_, d * 4, hipMemcpyDeviceToDevice));
            nb_ = prelude_nb;
        }
        for (uint32_t ip = start; ip < end; ip++) {
            const uint32_t slot = pass == 0 ? ip : h_.n_layer + (pass - 1) * n_core + (ip - start);
            if (pass > 0)
                depth_mix({bank_, bank_out_, w_.layers[ip].msg_query, msgs_, (int)bank_nb, 4, (int)d}, nullptr);
            layer(slot, ip, pass > 0);
        }
    }
    for (uint32_t il = end; il < h_.n_layer; il++) layer(il, il, false);
    head();
    pos_++;
    return logits_;
}

}  // namespace tona::gpu::inkling
