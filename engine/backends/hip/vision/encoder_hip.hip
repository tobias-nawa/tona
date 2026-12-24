// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// HIP tower encoder: see encoder_hip.h. Kernels in media/image/gpu/tower_kernels.h (shared with CUDA).
#include <hip/hip_runtime.h>

#include <format>
#include <stdexcept>

#include "backends/hip/vision/encoder_hip.h"
#include "media/image/gpu/tower_kernels.h"

#define HIPCHECK(x)                                                                                           \
    do {                                                                                                      \
        hipError_t err_ = (x);                                                                                \
        if (err_ != hipSuccess) throw std::runtime_error(std::format("{}: {}", #x, hipGetErrorString(err_))); \
    } while (0)

namespace tona::vision {

namespace {

// Device copy of a buffer, freed with the object
class DevBuf {
public:
    DevBuf() = default;
    explicit DevBuf(size_t bytes) { reset(bytes); }
    ~DevBuf() { (void)hipFree(p_); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : p_(o.p_), bytes_(o.bytes_) { o.p_ = nullptr, o.bytes_ = 0; }
    DevBuf& operator=(DevBuf&& o) noexcept {
        std::swap(p_, o.p_), std::swap(bytes_, o.bytes_);
        return *this;
    }
    void reset(size_t bytes) {
        (void)hipFree(p_);
        p_ = nullptr;
        bytes_ = bytes;
        if (bytes) HIPCHECK(hipMalloc(&p_, bytes));
    }
    void put(const void* host, size_t bytes) { HIPCHECK(hipMemcpy(p_, host, bytes, hipMemcpyHostToDevice)); }
    template <class T = float>
    T* as() const {
        return static_cast<T*>(p_);
    }
    size_t bytes() const { return bytes_; }

private:
    void* p_ = nullptr;
    size_t bytes_ = 0;
};

DevBuf upload_f32(const TensorInfo& t) {
    const std::vector<float> v = tensor_f32(t);
    DevBuf b(v.size() * 4);
    b.put(v.data(), b.bytes());
    return b;
}

// The four big matrices of a layer in their stored type
struct Mats {
    DevBuf qkv, out, up, down;
    int type = 0;
};

// Small parameters of a layer, always resident
struct Small {
    DevBuf ln1_w, ln1_b, qkv_b, out_b, ln2_w, ln2_b, up_b, down_b;
};

void upload_raw(DevBuf& b, const TensorInfo& t) {
    if (t.type != dev::kF32 && t.type != dev::kF16 && t.type != dev::kBF16)
        throw std::runtime_error("tensor " + t.name + " is not F32, F16 or BF16");
    if (b.bytes() != t.bytes) b.reset(t.bytes);
    b.put(t.data, t.bytes);
}

void upload_mats(Mats& m, const TowerLayer& l) {
    upload_raw(m.qkv, *l.qkv_w), upload_raw(m.out, *l.out_w), upload_raw(m.up, *l.up_w), upload_raw(m.down, *l.down_w);
    m.type = int(l.qkv_w->type);
    if (l.out_w->type != l.qkv_w->type || l.up_w->type != l.qkv_w->type || l.down_w->type != l.qkv_w->type)
        throw std::runtime_error("the matrices of a tower layer differ in type");
}

Small upload_small(const TowerLayer& l) {
    return {upload_f32(*l.ln1_w), upload_f32(*l.ln1_b), upload_f32(*l.qkv_b), upload_f32(*l.out_b),
            upload_f32(*l.ln2_w), upload_f32(*l.ln2_b), upload_f32(*l.up_b),  upload_f32(*l.down_b)};
}

template <dev::Epilogue E>
void gemm_t(int type, const dev::GemmArgs& a) {
    const dim3 grid((a.n + dev::kTile - 1) / dev::kTile, (a.m + dev::kTile - 1) / dev::kTile);
    if (type == dev::kF32)
        hipLaunchKernelGGL((dev::k_gemm<dev::kF32, E>), grid, dim3(256), 0, nullptr, a);
    else if (type == dev::kF16)
        hipLaunchKernelGGL((dev::k_gemm<dev::kF16, E>), grid, dim3(256), 0, nullptr, a);
    else
        hipLaunchKernelGGL((dev::k_gemm<dev::kBF16, E>), grid, dim3(256), 0, nullptr, a);
}

}  // namespace

struct HipEncoder::Impl {
    const Mmproj& tower;
    TowerPlacement where;
    std::vector<Mats> mats;  // all layers (Resident) or one (Streamed)
    std::vector<Small> tiny;
    DevBuf post_w, post_b, mm0_b, mm2_b;
    Mats mm;  // mm0 in .qkv, mm2 in .out
    int mm0_type = 0, mm2_type = 0;
    DevBuf patch_pos;

    Impl(const Mmproj& t, TowerPlacement w) : tower(t), where(w) {
        for (const TowerLayer& l : t.layers()) tiny.push_back(upload_small(l));
        mats.resize(w == TowerPlacement::Resident ? t.layers().size() : 1);
        if (w == TowerPlacement::Resident)
            for (size_t i = 0; i < mats.size(); i++) upload_mats(mats[i], t.layers()[i]);
        post_w = upload_f32(*t.post_ln_w), post_b = upload_f32(*t.post_ln_b);
        mm0_b = upload_f32(*t.mm0_b), mm2_b = upload_f32(*t.mm2_b);
        upload_raw(mm.qkv, *t.mm0_w), upload_raw(mm.out, *t.mm2_w);
        mm0_type = int(t.mm0_w->type);
        mm2_type = int(t.mm2_w->type);
    }
    std::vector<float> run(const Image& resized, const Plan& plan);
};

namespace {

// Scratch buffers of one image
struct Work {
    DevBuf x, h, qkv, att, up;
    Work(int n, const TowerDims& d)
        : x(size_t(n) * d.n_embd * 4),
          h(size_t(n) * d.n_embd * 4),
          qkv(size_t(n) * 3 * d.n_embd * 4),
          att(size_t(n) * d.n_embd * 4),
          up(size_t(n) * d.n_ff * 4) {}
};

void layer_norm(const float* x, const DevBuf& w, const DevBuf& b, float* y, int n, const TowerDims& d) {
    hipLaunchKernelGGL(dev::k_layer_norm, dim3(n), dim3(256), 0, nullptr, x, w.as(), b.as(), y, d.n_embd, d.eps);
}

void block(const TowerDims& d, int n, const Mats& m, const Small& s, const DevBuf& pos, Work& w) {
    const int E = d.n_embd;
    layer_norm(w.x.as(), s.ln1_w, s.ln1_b, w.h.as(), n, d);
    gemm_t<dev::Epilogue::Bias>(m.type, {w.h.as(), m.qkv.as(), s.qkv_b.as(), w.qkv.as(), n, 3 * E, E});
    hipLaunchKernelGGL(dev::k_rope, dim3(n), dim3(d.head_dim()), 0, nullptr,
                       dev::RopeArgs{w.qkv.as(), pos.as<int2>(), n, d.n_head, d.head_dim(), E});
    hipLaunchKernelGGL(dev::k_attention, dim3(n, d.n_head), dim3(dev::kAttnBlockThreads), dev::attn_dynamic_lds_bytes(),
                       nullptr, dev::AttnArgs{w.qkv.as(), w.att.as(), n, d.n_head, d.head_dim(), E});
    gemm_t<dev::Epilogue::BiasAdd>(m.type, {w.att.as(), m.out.as(), s.out_b.as(), w.x.as(), n, E, E});
    layer_norm(w.x.as(), s.ln2_w, s.ln2_b, w.h.as(), n, d);
    gemm_t<dev::Epilogue::BiasGelu>(m.type, {w.h.as(), m.up.as(), s.up_b.as(), w.up.as(), n, d.n_ff, E});
    gemm_t<dev::Epilogue::BiasAdd>(m.type, {w.up.as(), m.down.as(), s.down_b.as(), w.x.as(), n, E, d.n_ff});
}

}  // namespace

std::vector<float> HipEncoder::Impl::run(const Image& resized, const Plan& plan) {
    const TowerDims& d = tower.dims();
    if (!dev::attn_grid_valid(plan.grid_w, plan.grid_h)) throw std::invalid_argument("HipEncoder: invalid patch grid");
    if (!dev::attn_head_valid(d.n_embd, d.n_head)) throw std::runtime_error("HipEncoder: unsupported head size");
    const int n = plan.grid_w * plan.grid_h, E = d.n_embd;
    const auto order = patch_positions(plan);
    std::vector<int2> pos(order.size());
    for (size_t i = 0; i < order.size(); i++) pos[i] = {order[i].y, order[i].x};
    patch_pos.reset(pos.size() * sizeof(int2));
    patch_pos.put(pos.data(), pos.size() * sizeof(int2));
    Work w(n, d);
    const std::vector<float> x0 = embed_patches(tower, resized, plan);
    w.x.put(x0.data(), x0.size() * 4);
    for (size_t l = 0; l < tower.layers().size(); l++) {
        if (where == TowerPlacement::Streamed) upload_mats(mats[0], tower.layers()[l]);
        block(d, n, mats[where == TowerPlacement::Streamed ? 0 : l], tiny[l], patch_pos, w);
    }
    layer_norm(w.x.as(), post_w, post_b, w.h.as(), n, d);
    // Merge: 4 consecutive rows are one row of 4 E (the buffers are contiguous), then the 2-layer MLP
    gemm_t<dev::Epilogue::BiasGelu>(mm0_type, {w.h.as(), mm.qkv.as(), mm0_b.as(), w.att.as(), n / 4, 4 * E, 4 * E});
    DevBuf y(size_t(n / 4) * d.proj_dim * 4);
    gemm_t<dev::Epilogue::Bias>(mm2_type, {w.att.as(), mm.out.as(), mm2_b.as(), y.as(), n / 4, d.proj_dim, 4 * E});
    std::vector<float> out(size_t(n / 4) * d.proj_dim);
    HIPCHECK(hipGetLastError());
    HIPCHECK(hipMemcpy(out.data(), y.as(), out.size() * 4, hipMemcpyDeviceToHost));
    return out;
}

HipEncoder::HipEncoder(const Mmproj& tower, TowerPlacement where) : impl_(std::make_unique<Impl>(tower, where)) {}
HipEncoder::~HipEncoder() = default;

std::vector<float> HipEncoder::encode(const Image& resized, const Plan& plan) { return impl_->run(resized, plan); }

size_t HipEncoder::resident_bytes() const {
    size_t b = 0;
    for (const Mats& m : impl_->mats) b += m.qkv.bytes() + m.out.bytes() + m.up.bytes() + m.down.bytes();
    return b + impl_->mm.qkv.bytes() + impl_->mm.out.bytes();
}

}  // namespace tona::vision
