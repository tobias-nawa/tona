// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "backends/cuda/gemm/dense_gemm.h"
#include "backends/cuda/kernels/ik_gemm.h"
#include "backends/cuda/models/inkling2/ik_impl.h"
#include "backends/cuda/models/inkling2/ik_shape_check.h"
#include "models/inkling/kv_format.h"

namespace tona::cuda {

namespace {
constexpr int kBlockPool = 16, kBankPool = 8;
static_assert(static_cast<int>(kIkShapeMaxTaps) == kIkMaxTaps);
static_assert(static_cast<int>(kIkShapeMaxStates) == kIkMaxStates);
static_assert(static_cast<int>(kIkShapeMaxDim) == kIkMixPer * 32);
static_assert(static_cast<int>(kIkShapeMaxExperts) == kIkMaxExperts);
static_assert(static_cast<int>(kIkShapeMaxUsed) == kIkMaxUsed);
static_assert(kIkGemmShapeBk == kIkGemmBk);
}  // namespace

IkForward::Impl::Impl(const Inkling2LoopModel& model, int64_t max_ctx_, int max_pass_, int vram_experts_,
                      std::vector<int> by_layer, IkForwardFlags flags)
    : m(model),
      h(model.hp()),
      sched(model.hp().schedule()),
      max_ctx(max_ctx_),
      vram_experts(vram_experts_),
      vram_experts_by_layer(std::move(by_layer)),
      main_stream(cudaStreamDefault),
      side_streams{CudaStream{cudaStreamDefault}, CudaStream{cudaStreamDefault}, CudaStream{cudaStreamDefault}},
      st(main_stream.get()),
      max_pass(max_pass_),
      wddm_flush_stride(std::max(0, flags.wddm_flush_stride)) {
    ik_check_shapes(h);
    kv_fmt = inkling::kv_format_for(h);
    kv_int8 = kv8::is_quantized(kv_fmt);
    pos_dev.alloc(8);
    row_part_buf.alloc(4 * kIkRowPartFloats * sizeof(float));
    use_graph = !env::flag("TONA_IK_GRAPH_OFF");
    max_pass = (int)std::clamp<int64_t>(env::integer("TONA_IK_MAX_PASS", max_pass), 8, kIkWidestPass);  // test switch
    use_fp8_dense = dense_fp8_enabled() && all_experts_resident();
    if (use_fp8_dense) {
        fp8_max_k_ = std::max<size_t>(h.d, static_cast<size_t>(h.n_head) * h.head_dim);
        fp8_x8_.alloc(4 * static_cast<size_t>(max_pass) * fp8_max_k_);
        fp8_sx_.alloc(4 * static_cast<size_t>(max_pass) * sizeof(float));
    }
    ring_len = (int)h.window + max_pass;  // the window plus the widest pass
    // The warm-up passes write at most the widest pass and the narrow ones after it
    kv_rows = flags.defer_kv ? std::min<int64_t>(max_ctx, (int64_t)max_pass + 16) : max_ctx;
    blocks.resize(kBlockPool);
    bank.resize(kBankPool);
    slots.resize(h.n_visits());
    const size_t kv = (size_t)h.n_head_kv * h.head_dim, hist = (size_t)(h.conv - 1), trail = hist + 8;
    for (const Inkling2Visit& v : sched) {
        IkSlot& s = slots[v.slot];
        s.hist_k.alloc(hist * kv * 4);
        s.hist_v.alloc(hist * kv * 4);
        s.hist_o.alloc(hist * h.d * 4);
        s.hist_f.alloc(hist * h.d * 4);
        s.trail_k.alloc(trail * kv * 4);
        s.trail_v.alloc(trail * kv * 4);
        s.trail_o.alloc(trail * h.d * 4);
        s.trail_f.alloc(trail * h.d * 4);
        s.local = h.is_local(v.layer);
        const size_t rows = s.local ? (size_t)ring_len : (size_t)kv_rows;
        if (kv_int8 && !s.local) {
            s.kv8.alloc(rows * (size_t)kv8::row_bytes((int)h.n_head_kv, (int)h.head_dim, kv8::row_format_of(kv_fmt)));
            continue;
        }
        s.kc.alloc(rows * kv * 2);
        s.vc.alloc(rows * kv * 2);
    }
    reset();
}

// Partial sums of the split-K row GEMMs: one region per stream (the main one and the three side ones run side by side)
float* IkForward::Impl::row_part(cudaStream_t s) {
    return row_part_buf.as<float>() + stream_slot(s) * kIkRowPartFloats;
}

void IkForward::Impl::fork() {
    cuda_check(cudaEventRecord(ev_fork.get(), st), "fork");
    for (const CudaStream& s : side_streams) cuda_check(cudaStreamWaitEvent(s.get(), ev_fork.get(), 0), "fork");
}

void IkForward::Impl::join(int k) {
    cuda_check(cudaEventRecord(ev_join[k].get(), side_streams[k].get()), "join");
    cuda_check(cudaStreamWaitEvent(st, ev_join[k].get(), 0), "join");
}

IkForward::Impl::~Impl() = default;

// Impl::reset() lives in ik_state.cu alongside state_bufs().

const DevBuf& IkForward::Impl::raw(const TensorInfo& t) {
    auto it = raw_.find(&t);
    if (it != raw_.end()) return it->second;
    DevBuf b(t.bytes);
    cuda_check(cudaMemcpy(b.raw(), t.data, t.bytes, cudaMemcpyHostToDevice), "upload tensor");
    m.gguf().drop(t);
    return raw_.emplace(&t, std::move(b)).first->second;
}

const float* IkForward::Impl::w32(const TensorInfo& t) {
    auto it = f32_.find(&t);
    if (it != f32_.end()) return it->second.as<float>();
    const std::vector<float> v = ref::dequant_all(t);
    DevBuf b(v.size() * 4);
    cuda_check(cudaMemcpy(b.raw(), v.data(), v.size() * 4, cudaMemcpyHostToDevice), "upload f32");
    m.gguf().drop(t);
    return f32_.emplace(&t, std::move(b)).first->second.as<float>();
}

// Exact BF16 storage when lossless (GGML_TYPE_BF16 directly, or F32 whose low 16 bits are all zero)
const __nv_bfloat16* IkForward::Impl::w16(const TensorInfo& t) {
    if (t.type == 30) return raw(t).as<__nv_bfloat16>();
    if (t.type != 0) return nullptr;
    auto it = bf16_.find(&t);
    if (it != bf16_.end()) return it->second.bytes() ? it->second.as<__nv_bfloat16>() : nullptr;
    const size_t n = t.bytes / 4;
    const auto* u = reinterpret_cast<const uint32_t*>(t.data);
    for (size_t i = 0; i < n; ++i)
        if ((u[i] & 0xFFFFu) != 0) {
            bf16_.emplace(&t, DevBuf{});
            return nullptr;
        }
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = static_cast<uint16_t>(u[i] >> 16);
    DevBuf b(n * 2);
    cuda_check(cudaMemcpy(b.raw(), v.data(), n * 2, cudaMemcpyHostToDevice), "upload bf16");
    m.gguf().drop(t);
    return bf16_.emplace(&t, std::move(b)).first->second.as<__nv_bfloat16>();
}

void IkForward::Impl::bind_quant(IkQuantX& q, int n_vecs, int8_t*& xq, kern::Q8Meta*& meta, __half*& xh) {
    xq = nullptr, meta = nullptr, xh = nullptr;
    if (!wide_pass) return;  // narrow Q8 quant runs across 72 SMs in launch_quantize_q8 (faster than 1-block fusion)
    if (q.ensure_half((size_t)n_vecs * h.d)) invalidate_graphs();
    xh = q.xh.as<__half>();
}

void IkForward::Impl::attach_mix_quant(IkMixArgs& a, IkQuantX& q) {
    bind_quant(q, a.n_queries * a.n_tok, a.qx_xq, a.qx_meta, a.qx_xh);
}

float* IkForward::Impl::sc(const char* name, size_t n) {
    DevBuf& b = scratch_[name];
    if (b.bytes() < n * 4) {
        if (b.bytes() > 0) invalidate_graphs();
        b.alloc(n * 4);
    }
    return b.as<float>();
}

void IkForward::Impl::to_half(IkQuantX& q, const float* x, size_t n) {
    if (q.ensure_half(n)) invalidate_graphs();
    k_ik_to_half<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, q.xh.as<__half>(), (int64_t)n);
    prof.mark(kKindQuant);
}

void IkForward::Impl::quantize(IkQuantX& q, const float* x, int k, int n_vecs) {
    if (wide_pass)
        to_half(q, x, (size_t)k * n_vecs);
    else
        quantize_q8(q, x, k, n_vecs);
}

void IkForward::Impl::quantize_q8(IkQuantX& q, const float* x, int k, int n_vecs) {
    if (q.ensure((size_t)k * n_vecs)) invalidate_graphs();
    kern::launch_quantize_q8(x, q.xq.as<int8_t>(), q.meta.as<kern::Q8Meta>(), k, n_vecs, st);
    prof.mark(kKindQuant);
}

void IkForward::Impl::mv(const TensorInfo& w, IkQuantX& q, int vec, const float* x, float* y) {
    const int in = (int)w.dims[0], out = (int)w.dims[1];
    if (wide_pass && ik_experts_use_gemm(w.type, in, out)) {
        gemm_dense(w, q, vec, y);
        return;
    }
    if (wide_pass && w.type == 30 && ik_rowgemm_supported(in)) {  // the small BF16 projections: one float GEMM
        launch_ik_rowgemm<true>(raw(w).raw(), x, y, {in, out, nt, row_part(st)}, st);
        prof.mark(kKindMv);
        return;
    }
    for (int c = 0; c < nt; c += 8) mv_chunk(w, q, vec, x, y, {c, std::min(8, nt - c)});
}

// nb tokens from token c on through the matvec
void IkForward::Impl::mv_chunk(const TensorInfo& w, IkQuantX& q, int vec, const float* x, float* y, TokSpan span) {
    const int c = span.first, nb = span.n;
    const int in = (int)w.dims[0], out = (int)w.dims[1];
    kern::MatvecArgs a{};
    a.w = raw(w).as<uint8_t>(), a.xq = q.xq.as<int8_t>() + ((size_t)vec * nt + c) * in,
    a.meta = q.meta.as<kern::Q8Meta>() + ((size_t)vec * nt + c) * (in / 32), a.xf = x + (size_t)c * in;
    a.y = y + (size_t)c * out;
    a.row_bytes = type_row_bytes(w.type, in), a.exp_bytes = a.row_bytes * out;
    a.k = in, a.out_rows = out, a.n_used = 1, a.nb = nb, a.x_div = 1;
    kern::launch_matvec(w.type, a, st);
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

IkMixArgs IkForward::Impl::mix_args(const std::vector<const float*>& oldest_first, const float* last,
                                    const float* queries, int nq, float* out, const TensorInfo* const* norms) {
    IkMixArgs a{};
    a.queries = queries, a.out = out, a.d = (int)h.d, a.n_queries = nq, a.n_tok = nt, a.eps = 1e-6f;
    a.tok_off = tok_off;
    for (size_t i = oldest_first.size(); i-- > 0;) a.ptrs[a.n_states++] = oldest_first[i];
    a.ptrs[a.n_states++] = last;
    if (norms) {
        a.norm_eps = h.rms_eps;
        for (int j = 0; j < nq; ++j) a.norm_w[j] = norms[j] ? w32(*norms[j]) : nullptr;
    }
    return a;
}

void IkForward::Impl::mix(const std::vector<const float*>& oldest_first, const float* last, const float* queries,
                          int nq, float* out, const TensorInfo* const* norms) {
    flush_msg_mix();
    launch_ik_depth_mix(mix_args(oldest_first, last, queries, nq, out, norms), st);
    prof.mark(kKindMix);
}

void IkForward::Impl::flush_msg_mix() {
    if (!has_msg_mix) return;
    has_msg_mix = false;
    launch_ik_depth_mix(msg_mix, st);
    prof.mark(kKindMix);
}

IkCtlArgs IkForward::Impl::ctl_args(const Inkling2Loop& L, int c, float* x, const float* message, int slot) {
    const int rank = (int)h.gate_rank, d = (int)h.d;
    const std::string gate = "ctl_gate" + std::to_string(slot);
    const __nv_bfloat16 *db = w16(*L.down[c]), *gb = w16(*L.gain[c]), *fb = w16(*L.forget[c]);
    const bool use_bf16 = db && gb && fb;
    IkCtlArgs a{x,
                message,
                use_bf16 ? nullptr : w32(*L.down[c]),
                use_bf16 ? nullptr : w32(*L.gain[c]),
                use_bf16 ? nullptr : w32(*L.forget[c]),
                sc(gate.c_str(), (size_t)rank * nt),
                x,
                d,
                rank,
                nt};
    if (use_bf16) a.down_bf16 = db, a.gain_bf16 = gb, a.forget_bf16 = fb;
    if (wide_pass && ik_ctl_wide_shape_ok(d, rank)) {  // the three controllers share scratch: they run sequentially
        a.xn = sc("ctl_xn", 2 * (size_t)nt * d);
        a.part = row_part(st);
    }
    return a;
}

void IkForward::Impl::control(const Inkling2Loop& L, int c, float* x, const float* message) {
    launch_ik_controller(ctl_args(L, c, x, message, 0), st);
    prof.mark(kKindCtl);
}

void IkForward::Impl::rms(float* x, const TensorInfo* weight, int n_vec, IkQuantX* qx) {
    IkNormArgs a{x, weight ? w32(*weight) : nullptr, x, (int)h.d, n_vec, h.rms_eps};
    if (qx) bind_quant(*qx, n_vec, a.xq, a.meta, a.xh);
    launch_ik_rmsnorm(a, st);
    prof.mark(kKindRms);
}

IkConvArgs IkForward::Impl::conv_args(DevBuf& hist, const float* x, const float* w, float* out, const float* dyn,
                                      int channels) {
    const int heads = dyn ? (int)h.n_head_kv : 1;
    const float f = 1.0f / std::sqrt((float)((dyn ? 2 : 1) * (int)h.conv + 1));
    return {x, out, hist.as<float>(), w, dyn, channels, (int)h.conv, nt, heads, f};
}

void IkForward::Impl::run_conv(const IkConvArgs& a) {
    launch_ik_short_conv(a, st);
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

int IkForward::Impl::tap_slot(int64_t visit_idx) const {
    for (size_t i = 0; i < feat_taps.size(); ++i)
        if (feat_taps[i] == visit_idx) return (int)i;
    return -1;
}

void IkForward::Impl::capture_tap(int64_t visit_idx, const float* src) {
    const int slot = tap_slot(visit_idx);
    if (slot < 0) return;
    const size_t need = (size_t)max_pass * feat_taps.size() * h.d * 4;
    if (feat_buf.bytes() < need) {
        if (feat_buf.bytes() > 0) invalidate_graphs();
        feat_buf.alloc(need);
        feat_buf.zero(st);
    }
    k_ik_copy_tap<<<(unsigned)(((size_t)nt * h.d + 255) / 256), 256, 0, st>>>(src, feat_buf.as<float>(), (int)h.d,
                                                                              (int)feat_taps.size(), slot, nt);
}

void IkForward::Impl::capture_final_tap() {
    if (tap_slot((int64_t)h.n_visits()) < 0) return;
    float* cur = sc("cur", (size_t)nt * h.d);
    float* x = sc("feat_out", (size_t)nt * h.d);
    mix(block_ptrs(), cur, w32(*m.output_res_query()), 1, x);
    rms(x, m.output_norm(), nt);
    capture_tap((int64_t)h.n_visits(), x);
}

// The logits of the last nl tokens of the pass into the device buffer "logits" [nl][vocab]
void IkForward::Impl::head(int nl) {
    if (nl == 0) return;
    const size_t d = h.d;
    float* x = nullptr;
    if (tap_slot((int64_t)h.n_visits()) >= 0) {
        x = sc("feat_out", (size_t)nt * d) + (size_t)(nt - nl) * d;
    } else {
        float* cur = sc("cur", nt * d);
        // Narrow graphs capture up to 8 rows; wider NLL prefill passes use separate head scratch.
        x = sc(nl > 8 ? "head_x_wide" : "head_x", (size_t)nl * d);
        const int skipped = nt - nl;
        tok_off = skipped;
        const int n_all = nt;
        nt = nl;
        mix(block_ptrs(), cur, w32(*m.output_res_query()), 1, x);
        nt = n_all, tok_off = 0;
        rms(x, m.output_norm(), nl);
    }
    note("result_norm", 0, x, d);
    IkQuantX& qxh = nl > 8 ? qx_head_wide : qx_head;
    quantize_q8(qxh, x, (int)d, nl);
    // the graph owns the buffers of up to 8 rows; a wider pass (the NLL of a prefill) uses its own, they may grow
    float* lg = sc(nl > 8 ? "logits_wide" : "logits", (size_t)nl * h.vocab);
    float* rows = sc(nl > 8 ? "logits_wide_raw" : "logits_raw", (size_t)nl * h.vocab_real);
    kern::MatvecArgs a{};
    const TensorInfo& w = *m.output();
    a.w = raw(w).as<uint8_t>(), a.xq = qxh.xq.as<int8_t>(), a.meta = qxh.meta.as<kern::Q8Meta>(), a.xf = x;
    a.y = rows, a.row_bytes = type_row_bytes(w.type, (int)d), a.k = (int)d, a.out_rows = (int)h.vocab_real;
    a.n_used = 1, a.x_div = 1;
    for (int c = 0; c < nl; c += 8) {  // the matvec takes 8 tokens at a time
        kern::MatvecArgs b = a;
        b.nb = std::min(8, nl - c), b.xq += (size_t)c * d, b.meta += (size_t)c * (d / 32), b.xf += (size_t)c * d;
        b.y += (size_t)c * h.vocab_real;
        kern::launch_matvec(w.type, b, st);
    }
    prof.mark(kKindMv);
    k_ik_softcap<<<(unsigned)(((size_t)nl * h.vocab + 255) / 256), 256, 0, st>>>(
        lg, rows, (int)h.vocab, (int)h.vocab_real, h.final_softcap, nl);
    prof.mark(kPartHead);
}

void IkForward::Impl::forward_body() {
    rms(sc("cur", nt * h.d), m.tok_embd_norm(), nt);
    n_blocks = n_bank = prelude_blocks = 0;
    for (size_t vi = 0; vi < sched.size(); ++vi) {
        run_visit(sched[vi]);
        if (wddm_flush_stride > 0 && !capturing && wide_pass && nt >= 512 &&
            ((vi + 1) % static_cast<size_t>(wddm_flush_stride) == 0) && (vi + 1 < sched.size()))
            cuda_check(cudaStreamSynchronize(st), "ik wddm flush");
    }
    capture_final_tap();
    head(n_logits);
}

// The whole token as one graph: the launches are the same every token, only the data differs
void IkForward::Impl::capture_graph(CudaGraphExec& exec) {
    IkCapGuard guard{st, prof, capturing};
    cuda_check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
    guard.active = capturing = true;
    prof.suspend(true);
    forward_body();
    prof.suspend(false);
    guard.active = capturing = false;
    cuda_check(cudaStreamEndCapture(st, &guard.g), "capture end");
    if (env::flag("TONA_IK_PROF")) {
        size_t nodes = 0;
        cudaGraphGetNodes(guard.g, nullptr, &nodes);
        std::fprintf(stderr, "ik graph: %zu nodes per token\n", nodes);
    }
    cudaGraphExec_t raw = nullptr;
    cuda_check(cudaGraphInstantiate(&raw, guard.g, 0), "graph instantiate");
    exec.set(raw);
}

// The embedding rows are a host lookup (the table stays in RAM) and the log-length temperatures a host formula; both go
// to the device with the position asynchronously via pinned host memory (no stream sync before the graph launch)
void IkForward::Impl::upload_inputs(const int32_t* tokens, int n) {
    for (int i = 0; i < n; ++i)
        if (tokens[i] < 0 || tokens[i] >= (int32_t)h.vocab_real)
            throw std::runtime_error("IkForward::step: token outside the vocabulary");
    if (!host_rows.bytes()) {
        host_rows.alloc((size_t)max_pass * h.d * 4);
        host_taus.alloc((size_t)max_pass * 4);
        host_pos.alloc(8);
    }
    float *rows = host_rows.as<float>(), *taus = host_taus.as<float>();
    for (int i = 0; i < n; ++i) {
        const std::vector<float> row = ref::dequant(*m.tok_embd(), tokens[i], h.d);
        std::copy(row.begin(), row.end(), rows + (size_t)i * h.d);
        taus[i] = 1.0f + h.log_alpha * std::log(std::max(1.0f, (float)(pos + i + 1) / (float)h.log_floor));
    }
    *host_pos.as<int64_t>() = pos;
    cuda_check(cudaMemcpyAsync(sc("cur", (size_t)n * h.d), rows, (size_t)n * h.d * 4, cudaMemcpyHostToDevice, st),
               "embedding");
    cuda_check(cudaMemcpyAsync(sc("tau", (size_t)n), taus, (size_t)n * 4, cudaMemcpyHostToDevice, st), "tau");
    cuda_check(cudaMemcpyAsync(pos_dev.raw(), host_pos.as<void>(), 8, cudaMemcpyHostToDevice, st), "pos");
}

// The graph of the one-token pass when it can run, else the launches one by one
void IkForward::Impl::launch_pass(CudaGraphExec* exec) {
    prof.begin_step();
    if (use_graph && warmed && exec && !*exec) capture_graph(*exec);
    if (exec && *exec)
        cuda_check(cudaGraphLaunch(exec->get(), st), "graph launch");
    else
        forward_body();
    prof.queued();
}

void IkForward::Impl::fetch_logits(int n_log, float* out) {
    const size_t bytes = (size_t)n_log * h.vocab * 4;
    if (host_logits.bytes() < bytes) host_logits.alloc(bytes);
    cuda_check(
        cudaMemcpyAsync(host_logits.as<void>(), sc(n_log > 8 ? "logits_wide" : "logits", (size_t)n_log * h.vocab),
                        bytes, cudaMemcpyDeviceToHost, st),
        "logits");
    (void)out;
}

// The graph of a pass shape: narrow passes (1..8 tokens, decode & speculative verify), or a power-of-two prefill chunk
// without logits; null: the launches one by one
CudaGraphExec* IkForward::Impl::graph_for(int n, int n_log) {
    if (!wide_pass && n <= 8 && !trace) {
        if (sealed && !graph_narrow.count(n * 16 + n_log)) return nullptr;
        return &graph_narrow[n * 16 + n_log];
    }
    if (wddm_flush_stride > 0 && n >= 512) return nullptr;
    if (n_log == 0 && n >= 128 && (n & (n - 1)) == 0) {
        if (sealed && !graph_wide.count(n)) return nullptr;
        return &graph_wide[n];
    }
    return nullptr;
}

// A pass of n tokens; the logits of the last n_log tokens end up in out [n_log][vocab] (host)
void IkForward::Impl::run(const int32_t* tokens, int n, int n_log, float* out, ref::Trace* tr, bool force_wide) {
    if (n < 1 || n > max_pass || n_log < 0 || n_log > n) throw std::logic_error("IkForward: pass width out of range");
    if (pos + n > max_ctx) throw std::runtime_error("IkForward: context length exceeded");
    trace = tr && tr->want_named && n == 1 ? tr : nullptr;  // a trace copies to the host: no graph for it
    nt = n, n_logits = n_log, tok_off = 0, wide_pass = force_wide || n > 8;
    upload_inputs(tokens, n);
    // The graphs: narrow passes (decode + verify), and full chunks without logits (prefill)
    launch_pass(graph_for(n, n_log));
    if (n_log > 0) fetch_logits(n_log, out);
    cuda_check(cudaStreamSynchronize(st), "logits");
    if (n_log > 0) std::memcpy(out, host_logits.as<void>(), (size_t)n_log * h.vocab * 4);
    prof.mark(kPartCopy);
    prof.end_step();
    pos += n;
    trace = nullptr;
}

std::vector<float> IkForward::Impl::step(int32_t token, ref::Trace* tr) {
    std::vector<float> logits(h.vocab);
    run(&token, 1, 1, logits.data(), tr);
    return logits;
}

IkForward::IkForward(const Inkling2LoopModel& m, int64_t max_ctx, int max_pass, int vram_experts,
                     std::vector<int> vram_experts_by_layer, IkForwardFlags flags)
    : p_(std::make_unique<Impl>(m, max_ctx, max_pass, vram_experts, std::move(vram_experts_by_layer), flags)) {}
std::vector<float> IkForward::step(int32_t token, ref::Trace* trace) { return p_->step(token, trace); }
void IkForward::forward(const int32_t* tokens, int n, int n_log, float* out, bool force_wide) {
    p_->run(tokens, n, n_log, out, nullptr, force_wide);
}

}  // namespace tona::cuda
