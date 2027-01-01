// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared host-side GPU vision tower encoder (HIP and CUDA), parameterized on a minimal runtime Ops struct.
// Supports qwen3vl_merger, inkling2v, pixtral, and nemotron_omni in both Resident and Streamed (lent-scratch) modes.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "media/image/encoder_ref.h"
#include "media/image/gpu/tower_kernels_extra.h"
#include "media/image/gpu/tower_placement.h"

namespace tona::vision::gpu_detail {

template <class Ops>
class DevBuf {
public:
    DevBuf() = default;
    explicit DevBuf(size_t bytes) { reset(bytes); }
    ~DevBuf() { release(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : p_(o.p_), bytes_(o.bytes_), owned_(o.owned_) {
        o.p_ = nullptr, o.bytes_ = 0, o.owned_ = true;
    }
    DevBuf& operator=(DevBuf&& o) noexcept {
        std::swap(p_, o.p_), std::swap(bytes_, o.bytes_), std::swap(owned_, o.owned_);
        return *this;
    }
    void reset(size_t bytes) {
        release();
        bytes_ = bytes;
        if (bytes) p_ = Ops::alloc(bytes);
    }
    void bind(void* p, size_t bytes) {
        release();
        p_ = p, bytes_ = bytes, owned_ = false;
    }
    void put(const void* host, size_t bytes) {
        if (bytes) Ops::copy_h2d(p_, host, bytes);
    }
    template <class T = float>
    T* as() const {
        return static_cast<T*>(p_);
    }
    size_t bytes() const { return bytes_; }

private:
    void release() {
        if (owned_ && p_) Ops::free(p_);
        p_ = nullptr, bytes_ = 0, owned_ = true;
    }
    void* p_ = nullptr;
    size_t bytes_ = 0;
    bool owned_ = true;
};

template <class Ops>
class Carve {
public:
    Carve(void* base, size_t bytes) : p_(static_cast<uint8_t*>(base)), left_(base ? bytes : 0) {}
    void get(DevBuf<Ops>& b, size_t bytes) {
        const size_t take = (bytes + 255) / 256 * 256;
        if (bytes == 0 || take > left_) return b.reset(bytes);
        b.bind(p_, bytes);
        p_ += take, left_ -= take;
    }

private:
    uint8_t* p_;
    size_t left_;
};

template <class Ops>
struct RawMat {
    DevBuf<Ops> buf;
    int type = 0;
};

template <class Ops>
void upload_raw(RawMat<Ops>& dst, const TensorInfo* t) {
    if (!t) return;
    if (t->type != dev::kF32 && t->type != dev::kF16 && t->type != dev::kQ8_0 && t->type != dev::kBF16)
        throw std::runtime_error("tensor " + t->name + " is not F32, F16, BF16 or Q8_0");
    if (dst.buf.bytes() < t->bytes) dst.buf.reset(t->bytes);
    dst.buf.put(t->data, t->bytes);
    dst.type = int(t->type);
}

template <class Ops>
DevBuf<Ops> upload_f32(const TensorInfo* t) {
    if (!t) return {};
    const std::vector<float> v = tensor_f32(*t);
    DevBuf<Ops> b(v.size() * 4);
    b.put(v.data(), b.bytes());
    return b;
}

template <class Ops>
struct LayerMats {
    RawMat<Ops> qkv, q, k, v, out, gate, up, down;
    size_t bytes() const {
        return qkv.buf.bytes() + q.buf.bytes() + k.buf.bytes() + v.buf.bytes() + out.buf.bytes() + gate.buf.bytes() +
               up.buf.bytes() + down.buf.bytes();
    }
};

template <class Ops>
struct LayerSmall {
    DevBuf<Ops> ln1_w, ln1_b, qkv_b, q_b, k_b, v_b, out_b, ls1_w, ln2_w, ln2_b, up_b, down_b, ls2_w;
};

template <class Ops>
struct ProjMats {
    RawMat<Ops> mm0, mm1, mm2, patch_merger, mlp1, mlp3;
    size_t bytes() const {
        return mm0.buf.bytes() + mm1.buf.bytes() + mm2.buf.bytes() + patch_merger.buf.bytes() + mlp1.buf.bytes() +
               mlp3.buf.bytes();
    }
};

template <class Ops>
struct Work {
    DevBuf<Ops> arena;
    float *x = nullptr, *h = nullptr, *qkv = nullptr, *att = nullptr, *up = nullptr, *gate = nullptr;

    Work(int n_seq, const TowerDims& d, bool has_gate, Carve<Ops>& carve) {
        const size_t n = size_t(n_seq), E = size_t(d.n_embd), F = size_t(d.n_ff);
        const size_t total = n * (6 * E + (has_gate ? 2 : 1) * F) * sizeof(float);
        carve.get(arena, total);
        float* cur = arena.template as<float>();
        x = cur, cur += n * E;
        h = cur, cur += n * E;
        qkv = cur, cur += n * 3 * E;
        att = cur, cur += n * E;
        up = cur, cur += n * F;
        gate = has_gate ? cur : nullptr;
    }
};

template <class Ops>
class TowerEncoderImpl {
public:
    TowerEncoderImpl(const Mmproj& t, TowerPlacement w) : tower_(t), where_(w) {
        for (const TowerLayer& l : t.layers()) tiny_.push_back(upload_small(l));
        mats_.resize(w == TowerPlacement::Resident ? t.layers().size() : 1);
        pre_ln_w_ = upload_f32<Ops>(t.pre_ln_w), pre_ln_b_ = upload_f32<Ops>(t.pre_ln_b);
        post_w_ = upload_f32<Ops>(t.post_ln_w), post_b_ = upload_f32<Ops>(t.post_ln_b);
        mm_input_norm_ = upload_f32<Ops>(t.mm_input_norm);
        img_break_ = upload_f32<Ops>(t.img_break);
        mm0_b_ = upload_f32<Ops>(t.mm0_b), mm1_b_ = upload_f32<Ops>(t.mm1_b), mm2_b_ = upload_f32<Ops>(t.mm2_b);
        mm_mlp0_w_ = upload_f32<Ops>(t.mm_mlp0_w);
        if (w != TowerPlacement::Resident) return;
        for (size_t i = 0; i < mats_.size(); i++) upload_layer(mats_[i], t.layers()[i]);
        upload_proj();
    }

    void set_scratch(void* base, size_t bytes) {
        scratch_ = base;
        scratch_bytes_ = base ? bytes : 0;
    }

    size_t resident_bytes() const {
        size_t b = proj_.bytes();
        for (const auto& m : mats_) b += m.bytes();
        return b;
    }

    std::vector<float> run(const Image& resized, const Plan& plan) {
        const TowerDims& d = tower_.dims();
        if (!dev::attn_grid_valid(plan.grid_w, plan.grid_h) || (plan.grid_w % 2) != 0 || (plan.grid_h % 2) != 0)
            throw std::invalid_argument("GpuEncoder: invalid patch grid");
        if (!dev::attn_head_valid(d.n_embd, d.n_head)) throw std::runtime_error("GpuEncoder: unsupported head size");
        const int n_patches = plan.grid_w * plan.grid_h, n_seq = d.n_registers + n_patches;
        Carve<Ops> carve(scratch_, scratch_bytes_);
        if (where_ == TowerPlacement::Streamed) bind_streamed(carve);
        DevBuf<Ops> patch_pos = upload_positions(plan, carve);
        Work<Ops> w(n_seq, d, d.kind == ProjectorKind::Pixtral, carve);
        const std::vector<float> x0 = embed_patches(tower_, resized, plan);
        Ops::copy_h2d(w.x, x0.data(), x0.size() * sizeof(float));
        run_pre_norm(n_seq, w);
        for (size_t l = 0; l < tower_.layers().size(); l++) {
            if (where_ == TowerPlacement::Streamed) upload_layer(mats_[0], tower_.layers()[l]);
            run_block(n_seq, mats_[where_ == TowerPlacement::Streamed ? 0 : l], tiny_[l], patch_pos, w);
        }
        std::vector<float> out = run_projector(plan, w, carve);
        if (where_ == TowerPlacement::Streamed) release_streamed();
        return out;
    }

private:
    static LayerSmall<Ops> upload_small(const TowerLayer& l) {
        return {upload_f32<Ops>(l.ln1_w), upload_f32<Ops>(l.ln1_b), upload_f32<Ops>(l.qkv_b), upload_f32<Ops>(l.q_b),
                upload_f32<Ops>(l.k_b),   upload_f32<Ops>(l.v_b),   upload_f32<Ops>(l.out_b), upload_f32<Ops>(l.ls1_w),
                upload_f32<Ops>(l.ln2_w), upload_f32<Ops>(l.ln2_b), upload_f32<Ops>(l.up_b),  upload_f32<Ops>(l.down_b),
                upload_f32<Ops>(l.ls2_w)};
    }

    static void upload_layer(LayerMats<Ops>& m, const TowerLayer& l) {
        upload_raw(m.qkv, l.qkv_w), upload_raw(m.q, l.q_w), upload_raw(m.k, l.k_w), upload_raw(m.v, l.v_w);
        upload_raw(m.out, l.out_w), upload_raw(m.gate, l.gate_w), upload_raw(m.up, l.up_w),
            upload_raw(m.down, l.down_w);
    }

    void upload_proj() {
        upload_raw(proj_.mm0, tower_.mm0_w), upload_raw(proj_.mm1, tower_.mm1_w), upload_raw(proj_.mm2, tower_.mm2_w);
        upload_raw(proj_.patch_merger, tower_.mm_patch_merger);
        upload_raw(proj_.mlp1, tower_.mm_mlp1_w), upload_raw(proj_.mlp3, tower_.mm_mlp3_w);
    }

    static void carve_opt(Carve<Ops>& carve, RawMat<Ops>& m, size_t bytes) {
        if (bytes > 0) carve.get(m.buf, bytes);
    }

    void bind_streamed(Carve<Ops>& carve) {
        size_t qkv = 0, q = 0, k = 0, v = 0, out = 0, gate = 0, up = 0, down = 0;
        auto grow = [](size_t& dst, const TensorInfo* t) {
            if (t) dst = std::max(dst, size_t(t->bytes));
        };
        for (const TowerLayer& l : tower_.layers()) {
            grow(qkv, l.qkv_w), grow(q, l.q_w), grow(k, l.k_w), grow(v, l.v_w);
            grow(out, l.out_w), grow(gate, l.gate_w), grow(up, l.up_w), grow(down, l.down_w);
        }
        carve_opt(carve, mats_[0].qkv, qkv), carve_opt(carve, mats_[0].q, q);
        carve_opt(carve, mats_[0].k, k), carve_opt(carve, mats_[0].v, v);
        carve_opt(carve, mats_[0].out, out), carve_opt(carve, mats_[0].gate, gate);
        carve_opt(carve, mats_[0].up, up), carve_opt(carve, mats_[0].down, down);
        auto stage_proj = [&](RawMat<Ops>& m, const TensorInfo* t) {
            if (!t) return;
            carve.get(m.buf, t->bytes);
            upload_raw(m, t);
        };
        stage_proj(proj_.mm0, tower_.mm0_w), stage_proj(proj_.mm1, tower_.mm1_w), stage_proj(proj_.mm2, tower_.mm2_w);
        stage_proj(proj_.patch_merger, tower_.mm_patch_merger);
        stage_proj(proj_.mlp1, tower_.mm_mlp1_w), stage_proj(proj_.mlp3, tower_.mm_mlp3_w);
    }

    void release_streamed() {
        mats_[0] = LayerMats<Ops>{};
        proj_ = ProjMats<Ops>{};
    }

    DevBuf<Ops> upload_positions(const Plan& plan, Carve<Ops>& carve) {
        const ProjectorKind kind = tower_.kind();
        if (kind == ProjectorKind::NemotronOmni) return {};
        std::vector<int2> pos;
        if (kind == ProjectorKind::Qwen3VlMerger) {
            const auto order = patch_positions(plan);
            pos.resize(order.size());
            for (size_t i = 0; i < order.size(); i++) pos[i] = {order[i].y, order[i].x};
        } else if (kind == ProjectorKind::Inkling2v) {
            pos.resize(size_t(1) + size_t(plan.grid_w) * size_t(plan.grid_h));
            pos[0] = {0, 0};
            for (int y = 0; y < plan.grid_h; y++)
                for (int x = 0; x < plan.grid_w; x++)
                    pos[size_t(1) + size_t(y) * size_t(plan.grid_w) + size_t(x)] = {x + 1, y + 1};
        } else {
            pos.resize(size_t(plan.grid_w) * size_t(plan.grid_h));
            for (int y = 0; y < plan.grid_h; y++)
                for (int x = 0; x < plan.grid_w; x++) pos[size_t(y) * size_t(plan.grid_w) + size_t(x)] = {y, x};
        }
        DevBuf<Ops> buf;
        carve.get(buf, pos.size() * sizeof(int2));
        buf.put(pos.data(), pos.size() * sizeof(int2));
        return buf;
    }

    void run_pre_norm(int n_seq, Work<Ops>& w) {
        const TowerDims& d = tower_.dims();
        if (!pre_ln_w_.bytes()) return;
        const dev::NormCfg cfg{n_seq, d.n_embd, d.eps};
        if (pre_ln_b_.bytes())
            Ops::layer_norm(w.x, pre_ln_w_.as(), pre_ln_b_.as(), w.x, cfg);
        else
            Ops::rms_norm(w.x, pre_ln_w_.as(), w.x, cfg);
    }

    void run_norm(const float* src, const DevBuf<Ops>& nw, const DevBuf<Ops>& nb, float* dst, int n_seq) {
        const TowerDims& d = tower_.dims();
        const dev::NormCfg cfg{n_seq, d.n_embd, d.eps};
        if (nb.bytes())
            Ops::layer_norm(src, nw.as(), nb.as(), dst, cfg);
        else
            Ops::rms_norm(src, nw.as(), dst, cfg);
    }

    void run_qkv_rope(int n_seq, const LayerMats<Ops>& m, const LayerSmall<Ops>& s, const DevBuf<Ops>& pos,
                      Work<Ops>& w) {
        const TowerDims& d = tower_.dims();
        const int E = d.n_embd;
        if (m.qkv.buf.bytes()) {
            Ops::template gemm<dev::Epilogue::Bias>(m.qkv.type,
                                                    {w.h, m.qkv.buf.as(), s.qkv_b.as(), w.qkv, n_seq, 3 * E, E});
        } else {
            Ops::template gemm<dev::Epilogue::Bias>(m.q.type,
                                                    {w.h, m.q.buf.as(), s.q_b.as(), w.qkv, n_seq, E, E, 3 * E});
            Ops::template gemm<dev::Epilogue::Bias>(m.k.type,
                                                    {w.h, m.k.buf.as(), s.k_b.as(), w.qkv + E, n_seq, E, E, 3 * E});
            Ops::template gemm<dev::Epilogue::Bias>(m.v.type,
                                                    {w.h, m.v.buf.as(), s.v_b.as(), w.qkv + 2 * E, n_seq, E, E, 3 * E});
        }
        if (d.kind == ProjectorKind::Qwen3VlMerger) {
            Ops::rope_qwen({w.qkv, pos.template as<int2>(), n_seq, d.n_head, d.head_dim(), E});
        } else if (d.kind == ProjectorKind::Inkling2v || d.kind == ProjectorKind::Pixtral) {
            const float odd = d.kind == ProjectorKind::Pixtral ? std::pow(10000.0f, -2.0f / float(d.head_dim())) : 1.0f;
            Ops::rope_normal({w.qkv, pos.template as<int2>(), n_seq, d.n_head, d.head_dim(), E, odd});
        }
    }

    struct ResIn {
        const float* x;
        int n_seq, in_dim;
    };

    void run_residual_gemm(ResIn in, const RawMat<Ops>& wmat, const DevBuf<Ops>& bias, const DevBuf<Ops>& ls,
                           Work<Ops>& w) {
        const int E = tower_.dims().n_embd;
        if (ls.bytes()) {
            Ops::template gemm<dev::Epilogue::Bias>(wmat.type,
                                                    {in.x, wmat.buf.as(), bias.as(), w.h, in.n_seq, E, in.in_dim});
            Ops::layerscale_add(w.x, w.h, ls.as(), in.n_seq, E);
        } else {
            Ops::template gemm<dev::Epilogue::BiasAdd>(wmat.type,
                                                       {in.x, wmat.buf.as(), bias.as(), w.x, in.n_seq, E, in.in_dim});
        }
    }

    void run_block(int n_seq, const LayerMats<Ops>& m, const LayerSmall<Ops>& s, const DevBuf<Ops>& pos, Work<Ops>& w) {
        const TowerDims& d = tower_.dims();
        const int E = d.n_embd;
        run_norm(w.x, s.ln1_w, s.ln1_b, w.h, n_seq);
        run_qkv_rope(n_seq, m, s, pos, w);
        Ops::attention({w.qkv, w.att, n_seq, d.n_head, d.head_dim(), E});
        run_residual_gemm({w.att, n_seq, E}, m.out, s.out_b, s.ls1_w, w);
        run_norm(w.x, s.ln2_w, s.ln2_b, w.h, n_seq);
        if (d.kind == ProjectorKind::Pixtral) {
            Ops::template gemm<dev::Epilogue::Bias>(m.gate.type,
                                                    {w.h, m.gate.buf.as(), nullptr, w.gate, n_seq, d.n_ff, E});
            Ops::template gemm<dev::Epilogue::Bias>(m.up.type, {w.h, m.up.buf.as(), nullptr, w.up, n_seq, d.n_ff, E});
            Ops::swiglu(w.gate, w.up, size_t(n_seq) * size_t(d.n_ff));
        } else if (d.kind == ProjectorKind::Qwen3VlMerger) {
            Ops::template gemm<dev::Epilogue::BiasGelu>(m.up.type,
                                                        {w.h, m.up.buf.as(), s.up_b.as(), w.up, n_seq, d.n_ff, E});
        } else {
            Ops::template gemm<dev::Epilogue::BiasGeluErf>(m.up.type,
                                                           {w.h, m.up.buf.as(), s.up_b.as(), w.up, n_seq, d.n_ff, E});
        }
        run_residual_gemm({w.up, n_seq, d.n_ff}, m.down, s.down_b, s.ls2_w, w);
    }

    std::vector<float> finish_copy(const float* dev_y, size_t count) {
        std::vector<float> out(count);
        Ops::check_last();
        Ops::copy_d2h(out.data(), dev_y, count * sizeof(float));
        return out;
    }

    std::vector<float> run_proj_pixtral(const Plan& plan, Work<Ops>& w, Carve<Ops>& carve) {
        const TowerDims& d = tower_.dims();
        const int n_seq = plan.grid_w * plan.grid_h, E = d.n_embd, D = d.proj_dim;
        const int px = plan.grid_w / 2, py = plan.grid_h / 2, n_m = px * py, n_out = px * py + py - 1;
        if (plan.tokens() != n_out) throw std::invalid_argument("GpuEncoder: pixtral plan token count mismatch");
        Ops::rms_norm(w.x, mm_input_norm_.as(), w.h, {n_seq, E, d.eps});
        Ops::merge_unfold({w.h, w.att, 0, plan.grid_w, plan.grid_h, E});
        Ops::template gemm<dev::Epilogue::Bias>(proj_.patch_merger.type,
                                                {w.att, proj_.patch_merger.buf.as(), nullptr, w.h, n_m, E, 4 * E});
        DevBuf<Ops> pa;
        carve.get(pa, (2 * size_t(n_m) + size_t(n_out)) * size_t(D) * sizeof(float));
        float* p1 = pa.template as<float>();
        float* p2 = p1 + size_t(n_m) * size_t(D);
        float* y = p2 + size_t(n_m) * size_t(D);
        Ops::template gemm<dev::Epilogue::BiasGelu>(proj_.mm1.type,
                                                    {w.h, proj_.mm1.buf.as(), mm1_b_.as(), p1, n_m, D, E});
        Ops::template gemm<dev::Epilogue::Bias>(proj_.mm2.type, {p1, proj_.mm2.buf.as(), mm2_b_.as(), p2, n_m, D, D});
        Ops::insert_img_break({p2, img_break_.as(), y, px, py, D});
        return finish_copy(y, size_t(n_out) * size_t(D));
    }

    std::vector<float> run_proj_nemotron(const Plan& plan, Work<Ops>& w, Carve<Ops>& carve) {
        const TowerDims& d = tower_.dims();
        const int E = d.n_embd, n_tok = (plan.grid_w * plan.grid_h) / 4, inter = int(tower_.mm_mlp1_w->dims[1]);
        Ops::merge_spatial({w.x, w.qkv, d.n_registers, plan.grid_w, plan.grid_h, E});
        Ops::rms_norm(w.qkv, mm_mlp0_w_.as(), w.h, {n_tok, 4 * E, 1e-5f});
        DevBuf<Ops> pa;
        carve.get(pa, size_t(n_tok) * (size_t(inter) + size_t(d.proj_dim)) * sizeof(float));
        float* mid = pa.template as<float>();
        float* y = mid + size_t(n_tok) * size_t(inter);
        Ops::template gemm<dev::Epilogue::BiasReluSqr>(proj_.mlp1.type,
                                                       {w.h, proj_.mlp1.buf.as(), nullptr, mid, n_tok, inter, 4 * E});
        Ops::template gemm<dev::Epilogue::Bias>(proj_.mlp3.type,
                                                {mid, proj_.mlp3.buf.as(), nullptr, y, n_tok, d.proj_dim, inter});
        return finish_copy(y, size_t(n_tok) * size_t(d.proj_dim));
    }

    std::vector<float> run_projector(const Plan& plan, Work<Ops>& w, Carve<Ops>& carve) {
        const TowerDims& d = tower_.dims();
        const int n_patches = plan.grid_w * plan.grid_h, n_tok = n_patches / 4, E = d.n_embd;
        if (d.kind == ProjectorKind::Pixtral) return run_proj_pixtral(plan, w, carve);
        if (d.kind == ProjectorKind::NemotronOmni) return run_proj_nemotron(plan, w, carve);
        DevBuf<Ops> y;
        carve.get(y, size_t(n_tok) * size_t(d.proj_dim) * sizeof(float));
        if (d.kind == ProjectorKind::Qwen3VlMerger) {
            Ops::layer_norm(w.x, post_w_.as(), post_b_.as(), w.h, {n_patches, E, d.eps});
            Ops::template gemm<dev::Epilogue::BiasGelu>(
                proj_.mm0.type, {w.h, proj_.mm0.buf.as(), mm0_b_.as(), w.att, n_tok, 4 * E, 4 * E});
            Ops::template gemm<dev::Epilogue::Bias>(
                proj_.mm2.type, {w.att, proj_.mm2.buf.as(), mm2_b_.as(), y.as(), n_tok, d.proj_dim, 4 * E});
        } else {
            Ops::merge_spatial({w.x, w.qkv, 1, plan.grid_w, plan.grid_h, E});
            Ops::template gemm<dev::Epilogue::BiasGeluErf>(
                proj_.mm1.type, {w.qkv, proj_.mm1.buf.as(), mm1_b_.as(), w.h, n_tok, 4 * E, 4 * E});
            Ops::template gemm<dev::Epilogue::Bias>(
                proj_.mm2.type, {w.h, proj_.mm2.buf.as(), mm2_b_.as(), y.as(), n_tok, d.proj_dim, 4 * E});
        }
        return finish_copy(y.as(), size_t(n_tok) * size_t(d.proj_dim));
    }

    const Mmproj& tower_;
    TowerPlacement where_;
    std::vector<LayerMats<Ops>> mats_;
    std::vector<LayerSmall<Ops>> tiny_;
    ProjMats<Ops> proj_;
    DevBuf<Ops> pre_ln_w_, pre_ln_b_, post_w_, post_b_, mm_input_norm_, img_break_, mm0_b_, mm1_b_, mm2_b_, mm_mlp0_w_;
    void* scratch_ = nullptr;
    size_t scratch_bytes_ = 0;
};

}  // namespace tona::vision::gpu_detail
