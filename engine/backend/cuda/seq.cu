#include <stdexcept>

#include "backend/cuda/seq.h"
#include "backend/snap_layout.h"

namespace tona::cuda {

namespace {

Recurrent alloc_recurrent(const SeqLayout& l) {
    Recurrent r;
    r.blob.alloc(l.recurrent);
    r.dn_state.resize(l.n_dn, nullptr);
    r.dn_conv.resize(l.n_dn, nullptr);
    uint8_t* p = r.blob.as<uint8_t>();
    for (uint32_t i = 0; i < l.n_dn; ++i) {
        r.dn_state[i] = reinterpret_cast<float*>(p);
        p += l.dn_state_one;
        r.dn_conv[i] = reinterpret_cast<float*>(p);
        p += l.dn_conv_one;
    }
    return r;
}

}  // namespace

SeqState make_seq(const Qwen35Hparams& h, const SeqLayout& l, int64_t max_ctx, cudaStream_t st) {
    (void)h;
    SeqState s;
    s.live = alloc_recurrent(l);
    s.backup = alloc_recurrent(l);
    s.saved = alloc_recurrent(l);
    s.kv_k.resize(l.n_attn);
    s.kv_v.resize(l.n_attn);
    const size_t kv_bytes = static_cast<size_t>(max_ctx) * l.kv_half_one;
    for (uint32_t i = 0; i < l.n_attn; ++i) {
        s.kv_k[i].alloc(kv_bytes);
        s.kv_v[i].alloc(kv_bytes);
    }
    clear_seq(s, st);
    return s;
}

void clear_seq(SeqState& s, cudaStream_t st) {
    s.live.blob.zero(st);
    s.backup.blob.zero(st);
    s.saved.blob.zero(st);
    s.pos = 0;
    s.tokens.clear();
    s.has_saved = false;
    s.snap_pos = 0;
    s.snap_tokens.clear();
    s.pending_nb = 0;
}

void copy_recurrent(const Recurrent& from, Recurrent& to, cudaStream_t st) {
    if (from.blob.bytes() == 0) return;
    cuda_check(cudaMemcpyAsync(to.blob.raw(), from.blob.raw(), from.blob.bytes(), cudaMemcpyDeviceToDevice, st),
               "copy_recurrent");
}

void stash_seq(const SeqState& s, const SeqLayout& l, backend::HostSnap& out, cudaStream_t st) {
    if (!s.has_saved) throw std::runtime_error("CUDA stash: no save_state() active");
    out.pos = s.snap_pos;
    out.tokens = s.snap_tokens;
    out.commit = 0;
    out.parity = 0;
    out.pool.clear();
    out.dring.clear();
    out.state.resize(l.recurrent);
    if (l.recurrent > 0) {
        cuda_check(cudaMemcpyAsync(out.state.data(), s.saved.blob.raw(), l.recurrent, cudaMemcpyDeviceToHost, st),
                   "stash state");
    }
    const size_t kv_one = static_cast<size_t>(s.snap_pos) * l.kv_half_one;
    out.kv.resize(static_cast<size_t>(l.n_attn) * 2 * kv_one);
    uint8_t* dst = out.kv.data();
    for (uint32_t i = 0; i < l.n_attn; ++i) {
        if (kv_one > 0) {
            cuda_check(cudaMemcpyAsync(dst, s.kv_k[i].raw(), kv_one, cudaMemcpyDeviceToHost, st), "stash kv_k");
            dst += kv_one;
            cuda_check(cudaMemcpyAsync(dst, s.kv_v[i].raw(), kv_one, cudaMemcpyDeviceToHost, st), "stash kv_v");
            dst += kv_one;
        }
    }
    cuda_check(cudaStreamSynchronize(st), "stash sync");
}

bool snap_fits_seq(const SeqLayout& l, const backend::HostSnap& in, int64_t max_ctx) {
    if (!backend::snap_pos_ok(in, max_ctx)) return false;
    if (in.state.size() != l.recurrent) return false;
    const size_t kv_total = static_cast<size_t>(in.pos) * l.kv_row();
    return backend::snap_kv_pool_ok(in, kv_total, 0) && in.dring.empty();
}

void unstash_seq(SeqState& s, const SeqLayout& l, const backend::HostSnap& in, int64_t max_ctx, cudaStream_t st) {
    if (!snap_fits_seq(l, in, max_ctx)) throw std::runtime_error("CUDA unstash: snapshot does not fit this model/ctx");
    if (l.recurrent > 0) {
        cuda_check(cudaMemcpyAsync(s.saved.blob.raw(), in.state.data(), l.recurrent, cudaMemcpyHostToDevice, st),
                   "unstash saved");
        copy_recurrent(s.saved, s.live, st);
    }
    const size_t kv_one = static_cast<size_t>(in.pos) * l.kv_half_one;
    const uint8_t* src = in.kv.data();
    for (uint32_t i = 0; i < l.n_attn; ++i) {
        if (kv_one > 0) {
            cuda_check(cudaMemcpyAsync(s.kv_k[i].raw(), src, kv_one, cudaMemcpyHostToDevice, st), "unstash kv_k");
            src += kv_one;
            cuda_check(cudaMemcpyAsync(s.kv_v[i].raw(), src, kv_one, cudaMemcpyHostToDevice, st), "unstash kv_v");
            src += kv_one;
        }
    }
    cuda_check(cudaStreamSynchronize(st), "unstash sync");
    s.pos = in.pos;
    s.tokens = in.tokens;
    s.has_saved = true;
    s.snap_pos = in.pos;
    s.snap_tokens = in.tokens;
    s.pending_nb = 0;
}

}  // namespace tona::cuda
