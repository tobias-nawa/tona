#include <algorithm>
#include <cmath>

#include "backend/env.h"
#include "backend/host_logits.h"
#include "gpu/forward_util.h"
#include "gpu/gemm.h"
#include "gpu/inkling/chains.h"
#include "gpu/inkling/forward.h"
#include "gpu/inkling/kernels.h"
#include "gpu/inkling/prof.h"
#include "gpu/matvec.h"
#include "model/quant.h"

namespace tona::gpu::inkling {

namespace {

constexpr int kRingLimit = 12;  // block states the depth attention can hold (the loop pushes 4 at most)
constexpr int kMaxIn = 3072;    // the longest input of a GEMM (the attention output)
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

void Forward::alloc_buffers() {
    const size_t T = kChunk, d = h_.d, kv = (size_t)h_.n_head_kv * h_.head_dim, qd = (size_t)h_.n_head * h_.head_dim;
    const size_t pairs = T * h_.n_used, ff = h_.expert_ff;
    cur_ = alloc(T * d), prelude_ = alloc(T * d), bank_out_ = alloc(T * d), y_ = alloc(T * d), tmp_ = alloc(T * d);
    blocks_ = alloc(T * kRingLimit * d), bank_ = alloc(T * kRingLimit * d), msgs_ = alloc(T * 4 * d);
    mixed_ = alloc(T * 3 * d);
    for (auto& p : in_) p = alloc(T * d);
    q_ = alloc(T * qd), r_ = alloc(T * h_.n_head * h_.rel), sink_ = alloc(T * h_.n_head), k_ = alloc(T * kv);
    v_ = alloc(T * kv), kd_ = alloc(T * 32), vd_ = alloc(T * 32), kc_ = alloc(T * kv), vc_ = alloc(T * kv);
    o_ = alloc(T * qd), g_ = alloc(T * qd), oproj_ = alloc(T * d), attn_ = alloc(T * d), ffn_inp_ = alloc(T * d);
    f_ = alloc(T * d), acc_ = alloc(T * d);
    ctl_in_ = alloc(T * 2 * d), ctl_gate_ = alloc(T * h_.gate_rank), ctl_gain_ = alloc(T * d);
    ctl_forget_ = alloc(T * d), ctl_out_ = alloc(T * d);
    router_ = alloc(T * h_.n_expert), gu_ = alloc(pairs * 2 * ff), act_ = alloc(pairs * ff), eout_ = alloc(pairs * d);
    logits_w_ = alloc(kVerify * h_.vocab), w_dev_ = alloc(pairs), wt_dev_ = alloc(pairs);
    idx_dev_ = reinterpret_cast<int32_t*>(alloc(pairs)), tok_dev_ = reinterpret_cast<int32_t*>(alloc(pairs));
    pair_dev_ = reinterpret_cast<int32_t*>(alloc(pairs));
    xh_ = reinterpret_cast<_Float16*>(alloc(T * kMaxIn / 2 + 1));
    xg_ = reinterpret_cast<_Float16*>(alloc(pairs * d / 2 + 1));
    pos_dev_ = reinterpret_cast<int64_t*>(alloc(2));
    ident_dev_ = reinterpret_cast<int32_t*>(alloc(16));
    xq_ = reinterpret_cast<int8_t*>(alloc(d / 4)), xm_ = reinterpret_cast<tona::gpu::Q8Meta*>(alloc(d / 16));
    xq2_ = reinterpret_cast<int8_t*>(alloc(pairs * ff / 4));
    xm2_ = reinterpret_cast<tona::gpu::Q8Meta*>(alloc(pairs * ff / 16));
    for (int k = 0; k < 4; k++)
        qa_q_[k] = reinterpret_cast<int8_t*>(alloc(qd / 4)),
        qa_m_[k] = reinterpret_cast<tona::gpu::Q8Meta*>(alloc(qd / 16));
    logits_.resize(kVerify * h_.vocab);
    embed_.resize(T * d);
}

// Slot numbering of the oracle: the layers' own slots first, then the core passes after the first. The convolution
// states of all slots are one block (and a second one for the save point)
void Forward::alloc_slots(int64_t max_ctx) {
    const size_t d = h_.d, kv = (size_t)h_.n_head_kv * h_.head_dim, hist = h_.conv - 1;
    const size_t per_slot = hist * (2 * kv + 2 * d);
    const uint32_t n_core = h_.loop_end - h_.loop_start;
    slots_.resize(h_.n_visits());
    hist_floats_ = per_slot * slots_.size();
    hist_ = alloc(hist_floats_), hist_snap_ = alloc(hist_floats_);
    for (uint32_t slot = 0; slot < slots_.size(); slot++) {
        Slot& s = slots_[slot];
        float* base = hist_ + slot * per_slot;
        s.hist_k = base, s.hist_v = base + hist * kv, s.hist_o = base + 2 * hist * kv, s.hist_f = s.hist_o + hist * d;
        const uint32_t il = slot < h_.n_layer ? slot : h_.loop_start + (slot - h_.n_layer) % n_core;
        const size_t cells = h_.is_local(il) ? h_.window + kChunk : (size_t)max_ctx;
        s.K = alloc(cells * kv), s.V = alloc(cells * kv);
    }
}

Forward::Forward(const Inkling2LoopModel& m, int64_t max_ctx)
    : m_(m),
      h_(m.hp()),
      w_(m),
      max_ctx_(max_ctx),
      prof_(std::make_unique<Prof>()),
      chains_(std::make_unique<Chains>()),
      fast_(env::integer("TONA_INKLING_FAST", 1) != 0),
      graph_on_(fast_ && env::integer("TONA_INKLING_GRAPH", 1) != 0) {
    qa_ = fast_ && env::integer("TONA_INKLING_QA", 1) != 0;
    fuse_ = fast_ ? (unsigned)env::integer("TONA_INKLING_FUSE", 57) : 0;
    alloc_buffers();
    alloc_slots(max_ctx);
    if (!fast_) return;
    HIPCHECK(hipHostMalloc(reinterpret_cast<void**>(&logits_pin_), h_.vocab * sizeof(float)));
    int32_t ident[16];
    for (int i = 0; i < 16; i++) ident[i] = i;
    HIPCHECK(hipMemcpy(ident_dev_, ident, sizeof ident, hipMemcpyHostToDevice));
}

Forward::~Forward() {
    if (exec_) (void)hipGraphExecDestroy(exec_);
    if (cap_) (void)hipStreamDestroy(cap_);
    for (int k = 0; k < kBranches; k++) {
        if (side_[k]) (void)hipStreamDestroy(side_[k]);
        if (done_ev_[k]) (void)hipEventDestroy(done_ev_[k]);
    }
    if (fork_ev_) (void)hipEventDestroy(fork_ev_);
    if (logits_pin_) (void)hipHostFree(logits_pin_);
    for (void* p : allocs_) (void)hipFree(p);
}

size_t Forward::weight_bytes(const Inkling2LoopModel& m) {
    size_t bytes = 0;
    for (const TensorInfo& t : m.gguf().tensors()) bytes += t.bytes;
    return bytes - m.tok_embd()->bytes;
}

int64_t Forward::fixed_bytes(const Inkling2LoopModel& m) {
    const Inkling2Hparams& h = m.hp();
    const int64_t kv = (int64_t)h.n_head_kv * h.head_dim, d = h.d, T = kChunk;
    const int64_t local = h.n_visits() - h.n_global_visits();
    const int64_t chunk = T * 4 * (60 * d + h.n_used * (2 * d + 3 * h.expert_ff) + 3 * kMaxIn / 2);  // work buffers
    return local * (h.window + kChunk) * kv * 8 + (int64_t)h.n_visits() * (h.conv - 1) * (2 * kv + 2 * d) * 8 + chunk +
           (int64_t)h.vocab * 4;
}

int64_t Forward::bytes_per_position(const Inkling2LoopModel& m) {
    const Inkling2Hparams& h = m.hp();
    return (int64_t)h.n_global_visits() * h.n_head_kv * h.head_dim * 8;
}

void Forward::reset() {
    pos_ = 0;
    HIPCHECK(hipMemset(hist_, 0, hist_floats_ * sizeof(float)));
}

void Forward::save() {
    HIPCHECK(hipMemcpy(hist_snap_, hist_, hist_floats_ * sizeof(float), hipMemcpyDeviceToDevice));
    saved_pos_ = pos_;
}

void Forward::restore() {
    HIPCHECK(hipMemcpy(hist_, hist_snap_, hist_floats_ * sizeof(float), hipMemcpyDeviceToDevice));
    pos_ = saved_pos_;
}

// Matvec of the decode path (one token); IQ2_XXS, IQ2_XS and IQ1_S go through the GEMM at width 1
void Forward::mv(const DevMat& m, const float* x, float* y) {
    if (!gemm_type(m.type)) {
        matvec({m.type, m.in, m.rows, m.w, x, y}, st_);
        return;
    }
    to_f16(x, xh_, (int)m.in, st_);
    const GemmQSeg seg{xh_,
                       static_cast<const uint8_t*>(m.w),
                       y,
                       1,
                       (int32_t)m.rows,
                       (int32_t)m.in,
                       (int32_t)m.in,
                       (int32_t)m.rows,
                       type_row_bytes(m.type, m.in)};
    gemm_q(m.type, &seg, 1, st_);
}

void Forward::qa_quantize(const float* x, int n, int slot) { quantize_q8(x, n, {qa_q_[slot], qa_m_[slot]}, st_); }

// mm for the decode path with the input x already rounded to int8 in slot (formats without the int8 path run on x)
void Forward::mmq(const DevMat& m, const float* x, float* y, int slot) {
    if (qa_ && T_ == 1 && decoding_ && matvec_q8_supported(m.type))
        matvec_q8({m.type, m.in, m.rows, m.w, x, y, {qa_q_[slot], qa_m_[slot]}}, st_);
    else
        mm(m, x, y);
}

// T_ tokens through one matrix: the decode path for one token, else F32 products for the small F32 and BF16 matrices
// (router, controllers, bias, sink, taps) and the GEMM with F16 inputs for the quantized ones
void Forward::mm(const DevMat& m, const float* x, float* y) {
    if (T_ == 1) return mv(m, x, y);
    if (m.type == 0 || m.type == 30) {
        small_gemm({m.w, m.type, x, y, (int)m.in, (int)m.rows, T_, (int)m.in, (int)m.rows}, st_);
        return;
    }
    to_f16(x, xh_, T_ * (int)m.in, st_);
    const GemmQSeg seg{xh_,
                       static_cast<const uint8_t*>(m.w),
                       y,
                       T_,
                       (int32_t)m.rows,
                       (int32_t)m.in,
                       (int32_t)m.in,
                       (int32_t)m.rows,
                       type_row_bytes(m.type, m.in)};
    gemm_q(m.type, &seg, 1, st_);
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

// The output head for the n rows of the pass from row `first`; the logits of the n rows land on the host
void Forward::head_rows(int first, int n) {
    const int d = (int)h_.d;
    const int64_t bs = (int64_t)kRingLimit * d;
    depth_mix({blocks_ + first * bs, cur_ + (size_t)first * d, w_.output_res_query, y_, (int)nb_, 1, d, n, bs}, st_);
    prof_->mark("h_mix");
    rms_rows({y_, w_.output_norm, y_, n, d, h_.rms_eps}, st_);
    prof_->mark("h_rms");
    if (tap_ && n == 1) {
        std::vector<float> v(d);
        HIPCHECK(hipMemcpy(v.data(), y_, d * sizeof(float), hipMemcpyDeviceToHost));
        tap_("result_norm", 0, v);
    }
    const int saved = T_;
    T_ = n;  // mm takes the GEMM for several tokens, the matvec for one
    if (qa_ && decoding_ && n == 1) qa_quantize(y_, d, 0);
    mmq(w_.output, y_, logits_w_, 0);  // the head is 320 MB of weights: the int8 matvec reads them twice as fast
    T_ = saved;
    prof_->mark("h_out");
    for (int t = 0; t < n; t++)
        softcap(logits_w_ + (size_t)t * h_.vocab, (int)h_.vocab_real, (int)h_.vocab, h_.final_softcap, st_);
    prof_->mark("h_cap");
    if (!decoding_)
        HIPCHECK(hipMemcpy(logits_.data(), logits_w_, (size_t)n * h_.vocab * sizeof(float), hipMemcpyDeviceToHost));
}

// The embedding rows are on the host: dequantized there and copied to cur_
void Forward::embed_upload(const int32_t* tokens, int n) {
    const uint32_t d = h_.d;
    const GgmlTypeInfo* ti = ggml_type_info(m_.tok_embd()->type);
    const int64_t rb = (int64_t)d / ti->block_elems * ti->block_bytes;
    for (int t = 0; t < n; t++) {
        if (tokens[t] < 0 || tokens[t] >= (int32_t)h_.vocab_real)
            throw std::runtime_error("inkling::Forward: token outside the vocabulary");
        dequantize_row(m_.tok_embd()->type, static_cast<const uint8_t*>(w_.tok_embd) + tokens[t] * rb,
                       &embed_[(size_t)t * d], d);
    }
    HIPCHECK(hipMemcpy(cur_, embed_.data(), (size_t)n * d * sizeof(float), hipMemcpyHostToDevice));
}

// Their norm (with weight) runs on the device
void Forward::embed(const int32_t* tokens, int n) {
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

void Forward::run(const int32_t* tokens, int n, Logits logits) {
    if (n < 1 || n > kChunk) throw std::runtime_error("inkling::Forward: chunk width out of range");
    if (pos_ + n > max_ctx_) throw std::runtime_error("inkling::Forward: context full");
    T_ = n;
    prof_->begin(n == 1 ? "decode" : "prefill");
    embed(tokens, n);
    prof_->mark("embed");
    nb_ = 0;
    for (uint32_t il = 0; il < h_.loop_start; il++) layer(il, il, false);
    loop_passes();
    for (uint32_t il = h_.loop_end; il < h_.n_layer; il++) layer(il, il, false);
    prof_->mark("layers");
    if (logits != Logits::None) head(logits);
    prof_->mark("head");
    prof_->end();
    pos_ += n;
}

const std::vector<float>& Forward::step(int32_t token) {
    if (fast_ && !tap_) return decode(token);
    run(&token, 1, Logits::Last);
    return logits_;
}

const std::vector<float>& Forward::verify(const int32_t* tokens, int n) {
    if (n > kVerify) throw std::runtime_error("inkling::Forward: verify width out of range");
    run(tokens, n, Logits::All);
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
            if (at + 1 < total)
                out[at] = (float)backend::neg_log_p(&logits_[(size_t)r * h_.vocab], h_.vocab_real, tokens[at + 1]);
        }
    }
}

void Forward::prefill(const int32_t* tokens, int n, std::vector<float>* nll) {
    if (nll) nll->assign(n, 0.0f);
    for (int i = 0; i < n; i += kChunk) {
        const int c = std::min(kChunk, n - i);
        run(tokens + i, c, Logits::None);
        if (nll) head_nll(tokens, n, i, c, nll->data());
    }
}

}  // namespace tona::gpu::inkling
