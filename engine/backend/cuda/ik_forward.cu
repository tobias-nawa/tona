#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "backend/cuda/ik_impl.h"

namespace tona::cuda {

namespace {
constexpr int kBlockPool = 16, kBankPool = 8;
}

IkForward::Impl::Impl(const Inkling2LoopModel& model, int64_t max_ctx_)
    : m(model), h(model.hp()), sched(model.hp().schedule()), max_ctx(max_ctx_) {
    ring_len = (int)h.window + 8;  // the window plus the widest call
    blocks.resize(kBlockPool);
    bank.resize(kBankPool);
    slots.resize(h.n_visits());
    const size_t kv = (size_t)h.n_head_kv * h.head_dim, hist = (size_t)(h.conv - 1);
    for (const Inkling2Visit& v : sched) {
        IkSlot& s = slots[v.slot];
        s.hist_k.alloc(hist * kv * 4);
        s.hist_v.alloc(hist * kv * 4);
        s.hist_o.alloc(hist * h.d * 4);
        s.hist_f.alloc(hist * h.d * 4);
        const size_t rows = h.is_local(v.layer) ? (size_t)ring_len : (size_t)max_ctx;
        s.kc.alloc(rows * kv * 2);
        s.vc.alloc(rows * kv * 2);
    }
    reset();
}

void IkForward::Impl::reset() {
    pos = 0;
    n_blocks = n_bank = prelude_blocks = 0;
    for (IkSlot& s : slots)
        for (DevBuf* b : {&s.hist_k, &s.hist_v, &s.hist_o, &s.hist_f})
            cuda_check(cudaMemset(b->raw(), 0, b->bytes()), "memset");
}

const DevBuf& IkForward::Impl::raw(const TensorInfo& t) {
    auto it = raw_.find(&t);
    if (it != raw_.end()) return it->second;
    DevBuf b(t.bytes);
    cuda_check(cudaMemcpy(b.raw(), t.data, t.bytes, cudaMemcpyHostToDevice), "upload tensor");
    return raw_.emplace(&t, std::move(b)).first->second;
}

const float* IkForward::Impl::w32(const TensorInfo& t) {
    auto it = f32_.find(&t);
    if (it != f32_.end()) return it->second.as<float>();
    const std::vector<float> v = ref::dequant_all(t);
    DevBuf b(v.size() * 4);
    cuda_check(cudaMemcpy(b.raw(), v.data(), v.size() * 4, cudaMemcpyHostToDevice), "upload f32");
    return f32_.emplace(&t, std::move(b)).first->second.as<float>();
}

float* IkForward::Impl::sc(const char* name, size_t n) {
    DevBuf& b = scratch_[name];
    if (b.bytes() < n * 4) b.alloc(n * 4);
    return b.as<float>();
}

void IkForward::Impl::quantize(IkQuantX& q, const float* x, int k, int n_vecs) {
    if (q.xq.bytes() < (size_t)k * n_vecs) {
        q.xq.alloc((size_t)k * n_vecs);
        q.meta.alloc((size_t)k * n_vecs / 32 * sizeof(kern::Q8Meta));
    }
    kern::launch_quantize_q8(x, q.xq.as<int8_t>(), q.meta.as<kern::Q8Meta>(), k, n_vecs, nullptr);
}

void IkForward::Impl::mv(const TensorInfo& w, IkQuantX& q, const float* x, float* y) {
    const int in = (int)w.dims[0], out = (int)w.dims[1];
    kern::MatvecArgs a{};
    a.w = raw(w).as<uint8_t>(), a.xq = q.xq.as<int8_t>(), a.meta = q.meta.as<kern::Q8Meta>(), a.xf = x, a.y = y;
    a.row_bytes = type_row_bytes(w.type, in), a.exp_bytes = a.row_bytes * out;
    a.k = in, a.out_rows = out, a.n_used = 1, a.nb = 1, a.x_div = 1;
    kern::launch_matvec(w.type, a, nullptr);
}

void IkForward::Impl::copy(float* dst, const float* src, size_t n) {
    cuda_check(cudaMemcpyAsync(dst, src, n * 4, cudaMemcpyDeviceToDevice, nullptr), "copy");
}

void IkForward::Impl::note(const char* name, uint32_t slot, const float* dev, size_t n) {
    if (!trace || !trace->want_named) return;
    std::vector<float> v(n);
    cuda_check(cudaMemcpy(v.data(), dev, n * 4, cudaMemcpyDeviceToHost), "trace");
    trace->note(name, slot, v);
}

void IkForward::Impl::mix(const std::vector<const float*>& oldest_first, const float* last, const float* queries,
                          int nq, float* out) {
    float* states = sc("states", (size_t)(kIkMaxStates + 1) * h.d);
    int n = 0;
    for (size_t i = oldest_first.size(); i-- > 0;) copy(states + (size_t)n++ * h.d, oldest_first[i], h.d);
    copy(states + (size_t)n++ * h.d, last, h.d);
    launch_ik_depth_mix({states, queries, out, (int)h.d, n, nq, 1, 1e-6f}, nullptr);
}

void IkForward::Impl::control(const Inkling2Loop& L, int c, float* x, const float* message) {
    const int rank = (int)h.gate_rank, d = (int)h.d;
    IkCtlArgs a{x,
                message,
                w32(*L.down[c]),
                w32(*L.gain[c]),
                w32(*L.forget[c]),
                sc("ctl_in", 2 * (size_t)d),
                sc("ctl_gate", rank),
                x,
                d,
                rank,
                1};
    launch_ik_controller(a, nullptr);
}

void IkForward::Impl::rms(float* x, const TensorInfo* weight) {
    launch_ik_rmsnorm({x, weight ? w32(*weight) : nullptr, x, (int)h.d, 1, h.rms_eps}, nullptr);
}

void IkForward::Impl::conv(DevBuf& hist, const float* x, const float* w, float* out, const float* dyn, int channels) {
    const int heads = dyn ? (int)h.n_head_kv : 1;
    const float f = 1.0f / std::sqrt((float)((dyn ? 2 : 1) * (int)h.conv + 1));
    IkConvArgs a{x, out, hist.as<float>(), w, dyn, channels, (int)h.conv, 1, heads, f};
    launch_ik_short_conv(a, nullptr);
}

std::vector<const float*> IkForward::Impl::block_ptrs() const {
    std::vector<const float*> p;
    for (int i = 0; i < n_blocks; ++i) p.push_back(blocks[(size_t)i].as<float>());
    return p;
}

void IkForward::Impl::head(std::vector<float>& logits) {
    float* cur = sc("cur", h.d);
    float* x = sc("head_x", h.d);
    mix(block_ptrs(), cur, w32(*m.output_res_query()), 1, x);
    rms(x, m.output_norm());
    note("result_norm", 0, x, h.d);
    quantize(qx_head, x, (int)h.d, 1);
    float* lg = sc("logits", h.vocab);
    kern::MatvecArgs a{};
    const TensorInfo& w = *m.output();
    a.w = raw(w).as<uint8_t>(), a.xq = qx_head.xq.as<int8_t>(), a.meta = qx_head.meta.as<kern::Q8Meta>(), a.xf = x;
    a.y = lg, a.row_bytes = type_row_bytes(w.type, (int)h.d), a.k = (int)h.d, a.out_rows = (int)h.vocab_real;
    a.n_used = 1, a.nb = 1, a.x_div = 1;
    kern::launch_matvec(w.type, a, nullptr);
    k_ik_softcap<<<(unsigned)((h.vocab + 255) / 256), 256>>>(lg, (int)h.vocab, (int)h.vocab_real, h.final_softcap, 1);
    logits.resize(h.vocab);
    cuda_check(cudaMemcpy(logits.data(), lg, h.vocab * 4, cudaMemcpyDeviceToHost), "logits");
}

// The embedding row of the token is a host lookup (the table stays in RAM); the norm runs on the device
std::vector<float> IkForward::Impl::step(int32_t token, ref::Trace* tr) {
    if (token < 0 || token >= (int32_t)h.vocab_real)
        throw std::runtime_error("IkForward::step: token outside the vocabulary");
    trace = tr;
    const std::vector<float> row = ref::dequant(*m.tok_embd(), token, h.d);
    float* cur = sc("cur", h.d);
    cuda_check(cudaMemcpy(cur, row.data(), h.d * 4, cudaMemcpyHostToDevice), "embedding");
    rms(cur, m.tok_embd_norm());
    const float tau = 1.0f + h.log_alpha * std::log(std::max(1.0f, (float)(pos + 1) / (float)h.log_floor));
    cuda_check(cudaMemcpy(sc("tau", 1), &tau, 4, cudaMemcpyHostToDevice), "tau");
    n_blocks = n_bank = prelude_blocks = 0;
    for (const Inkling2Visit& v : sched) run_visit(v);
    std::vector<float> logits;
    head(logits);
    pos++;
    trace = nullptr;
    return logits;
}

IkForward::IkForward(const Inkling2LoopModel& m, int64_t max_ctx) : p_(std::make_unique<Impl>(m, max_ctx)) {}
IkForward::~IkForward() = default;
std::vector<float> IkForward::step(int32_t token, ref::Trace* trace) { return p_->step(token, trace); }
int64_t IkForward::pos() const { return p_->pos; }
void IkForward::reset() { p_->reset(); }

}  // namespace tona::cuda
