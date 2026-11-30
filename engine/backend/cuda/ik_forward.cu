#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include "backend/cuda/ik_impl.h"

namespace tona::cuda {

namespace {
constexpr int kBlockPool = 16, kBankPool = 8;
}

IkForward::Impl::Impl(const Inkling2LoopModel& model, int64_t max_ctx_)
    : m(model), h(model.hp()), sched(model.hp().schedule()), max_ctx(max_ctx_) {
    cuda_check(cudaStreamCreate(&st), "stream");
    cuda_check(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming), "event");
    for (int k = 0; k < 3; ++k) {
        cuda_check(cudaStreamCreate(&side[k]), "stream");
        cuda_check(cudaEventCreateWithFlags(&ev_join[k], cudaEventDisableTiming), "event");
    }
    pos_dev.alloc(8);
    use_graph = !env::flag("TONA_IK_GRAPH_OFF");
    skip = (int)env::integer("TONA_IK_SKIP", 0);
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

void IkForward::Impl::fork() {
    cuda_check(cudaEventRecord(ev_fork, st), "fork");
    for (cudaStream_t s : side) cuda_check(cudaStreamWaitEvent(s, ev_fork, 0), "fork");
}

void IkForward::Impl::join(int k) {
    cuda_check(cudaEventRecord(ev_join[k], side[k]), "join");
    cuda_check(cudaStreamWaitEvent(st, ev_join[k], 0), "join");
}

IkForward::Impl::~Impl() {
    for (int k = 0; k < 3; ++k) {
        if (side[k]) cudaStreamDestroy(side[k]);
        if (ev_join[k]) cudaEventDestroy(ev_join[k]);
    }
    if (ev_fork) cudaEventDestroy(ev_fork);
    if (graph) cudaGraphExecDestroy(graph);
    if (st) cudaStreamDestroy(st);
}

void IkForward::Impl::reset() {
    pos = 0;
    prof.clear();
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
    q.ensure((size_t)k * n_vecs);
    kern::launch_quantize_q8(x, q.xq.as<int8_t>(), q.meta.as<kern::Q8Meta>(), k, n_vecs, st);
    prof.mark(kKindQuant);
}

void IkForward::Impl::mv(const TensorInfo& w, IkQuantX& q, int vec, const float* x, float* y) {
    const int in = (int)w.dims[0], out = (int)w.dims[1];
    kern::MatvecArgs a{};
    a.w = raw(w).as<uint8_t>(), a.xq = q.xq.as<int8_t>() + (size_t)vec * in,
    a.meta = q.meta.as<kern::Q8Meta>() + (size_t)vec * (in / 32), a.xf = x;
    a.y = y;
    a.row_bytes = type_row_bytes(w.type, in), a.exp_bytes = a.row_bytes * out;
    a.k = in, a.out_rows = out, a.n_used = 1, a.nb = 1, a.x_div = 1;
    if (!(skip & 2)) kern::launch_matvec(w.type, a, st);
    prof.mark(kKindMv);
}

void IkForward::Impl::copy(float* dst, const float* src, size_t n) {
    cuda_check(cudaMemcpyAsync(dst, src, n * 4, cudaMemcpyDeviceToDevice, st), "copy");
    prof.mark(kKindCopy);
}

void IkForward::Impl::note(const char* name, uint32_t slot, const float* dev, size_t n) {
    if (!trace || !trace->want_named) return;
    std::vector<float> v(n);
    cuda_check(cudaMemcpy(v.data(), dev, n * 4, cudaMemcpyDeviceToHost), "trace");
    trace->note(name, slot, v);
}

void IkForward::Impl::mix(const std::vector<const float*>& oldest_first, const float* last, const float* queries,
                          int nq, float* out, const TensorInfo* const* norms) {
    IkMixArgs a{};
    a.queries = queries, a.out = out, a.d = (int)h.d, a.n_queries = nq, a.n_tok = 1, a.eps = 1e-6f;
    for (size_t i = oldest_first.size(); i-- > 0;) a.ptrs[a.n_states++] = oldest_first[i];
    a.ptrs[a.n_states++] = last;
    if (norms) {
        a.norm_eps = h.rms_eps;
        for (int j = 0; j < nq; ++j) a.norm_w[j] = norms[j] ? w32(*norms[j]) : nullptr;
    }
    if (!(skip & 16)) launch_ik_depth_mix(a, st);
    prof.mark(kKindMix);
}

IkCtlArgs IkForward::Impl::ctl_args(const Inkling2Loop& L, int c, float* x, const float* message, int slot) {
    const int rank = (int)h.gate_rank, d = (int)h.d;
    const std::string gate = "ctl_gate" + std::to_string(slot);
    return {x, message, w32(*L.down[c]), w32(*L.gain[c]), w32(*L.forget[c]), sc(gate.c_str(), rank), x, d, rank, 1};
}

void IkForward::Impl::control(const Inkling2Loop& L, int c, float* x, const float* message) {
    if (!(skip & 8)) launch_ik_controller(ctl_args(L, c, x, message, 0), st);
    prof.mark(kKindCtl);
}

void IkForward::Impl::rms(float* x, const TensorInfo* weight) {
    if (!(skip & 32)) launch_ik_rmsnorm({x, weight ? w32(*weight) : nullptr, x, (int)h.d, 1, h.rms_eps}, st);
    prof.mark(kKindRms);
}

IkConvArgs IkForward::Impl::conv_args(DevBuf& hist, const float* x, const float* w, float* out, const float* dyn,
                                      int channels) {
    const int heads = dyn ? (int)h.n_head_kv : 1;
    const float f = 1.0f / std::sqrt((float)((dyn ? 2 : 1) * (int)h.conv + 1));
    return {x, out, hist.as<float>(), w, dyn, channels, (int)h.conv, 1, heads, f};
}

void IkForward::Impl::run_conv(const IkConvArgs& a) {
    if (!(skip & 64)) launch_ik_short_conv(a, st);
    prof.mark(kKindConv);
}

void IkForward::Impl::conv(DevBuf& hist, const float* x, const float* w, float* out, const float* dyn, int channels) {
    run_conv(conv_args(hist, x, w, out, dyn, channels));
}

std::vector<const float*> IkForward::Impl::block_ptrs() const {
    std::vector<const float*> p;
    for (int i = 0; i < n_blocks; ++i) p.push_back(blocks[(size_t)i].as<float>());
    return p;
}

void IkForward::Impl::head() {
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
    if (!(skip & 4)) kern::launch_matvec(w.type, a, st);
    prof.mark(kKindMv);
    k_ik_softcap<<<(unsigned)((h.vocab + 255) / 256), 256, 0, st>>>(lg, (int)h.vocab, (int)h.vocab_real,
                                                                    h.final_softcap, 1);
    prof.mark(kPartHead);
}

void IkForward::Impl::forward_body() {
    rms(sc("cur", h.d), m.tok_embd_norm());
    n_blocks = n_bank = prelude_blocks = 0;
    for (const Inkling2Visit& v : sched) run_visit(v);
    head();
}

// The whole token as one graph: the launches are the same every token, only the data differs
void IkForward::Impl::capture_graph() {
    cudaGraph_t g = nullptr;
    cuda_check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
    prof.suspend(true);
    forward_body();
    prof.suspend(false);
    cuda_check(cudaStreamEndCapture(st, &g), "capture end");
    if (env::flag("TONA_IK_PROF")) {
        size_t nodes = 0;
        cudaGraphGetNodes(g, nullptr, &nodes);
        std::fprintf(stderr, "ik graph: %zu nodes per token\n", nodes);
    }
    cuda_check(cudaGraphInstantiate(&graph, g, 0), "graph instantiate");
    cudaGraphDestroy(g);
}

// The embedding row of the token is a host lookup (the table stays in RAM); everything else runs on the device
std::vector<float> IkForward::Impl::step(int32_t token, ref::Trace* tr) {
    if (token < 0 || token >= (int32_t)h.vocab_real)
        throw std::runtime_error("IkForward::step: token outside the vocabulary");
    trace = tr && tr->want_named ? tr : nullptr;  // a trace copies to the host: no graph for it
    const std::vector<float> row = ref::dequant(*m.tok_embd(), token, h.d);
    const float tau = 1.0f + h.log_alpha * std::log(std::max(1.0f, (float)(pos + 1) / (float)h.log_floor));
    cuda_check(cudaMemcpyAsync(sc("cur", h.d), row.data(), h.d * 4, cudaMemcpyHostToDevice, st), "embedding");
    cuda_check(cudaMemcpyAsync(sc("tau", 1), &tau, 4, cudaMemcpyHostToDevice, st), "tau");
    cuda_check(cudaMemcpyAsync(pos_dev.raw(), &pos, 8, cudaMemcpyHostToDevice, st), "pos");
    cuda_check(cudaStreamSynchronize(st), "inputs");  // the host copies above are only valid until here
    const bool traced = tr && tr->want_named;
    prof.begin_step();
    if (use_graph && warmed && !traced && !graph) capture_graph();
    if (graph && !traced) {
        cuda_check(cudaGraphLaunch(graph, st), "graph launch");
    } else {
        forward_body();
        warmed = true;
    }
    prof.queued();
    std::vector<float> logits(h.vocab);
    cuda_check(cudaMemcpyAsync(logits.data(), sc("logits", h.vocab), h.vocab * 4, cudaMemcpyDeviceToHost, st),
               "logits");
    cuda_check(cudaStreamSynchronize(st), "logits");
    prof.mark(kPartCopy);
    prof.end_step();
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
