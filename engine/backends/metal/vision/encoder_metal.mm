// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Metal qwen3vl_merger vision tower encoder: maps the mmproj GGUF zero-copy in unified memory, reuses Metal's GEMM /
// mat-vec kernels (F32, F16, BF16, Q8_0) and the vision attention / norm / GELU kernels of mineru_tower.metal.
#include "backends/metal/vision/encoder_metal.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/metal/device.h"
#include "backends/metal/guards.h"
#include "backends/metal/kernels/params.h"
#include "backends/metal/matmul.h"
#include "backends/metal/weights.h"

namespace tona::vision {

namespace {

using metal::MtAttnBlock;
using metal::MtAttnParams;
using metal::MtEltParams;
using metal::MtNormParams;
using metal::MtQkvParams;

constexpr uint32_t kRowThreads = 256;
constexpr int kAttnQueries = 64;   // MT_ATTN_Q in kernels/models/mineru_tower.metal
constexpr uint32_t kActTanh = 2u;  // tanh GELU in mt_bias_act

MTLSize grid1(uint64_t n) { return MTLSizeMake(n, 1, 1); }

bool supported_gpu_shape(const TowerDims& d) {
    if (d.kind != ProjectorKind::Qwen3VlMerger) return false;
    const int hd = d.head_dim();
    return (hd == 64 || hd == 72 || hd == 80) && d.n_embd % 8 == 0 && d.n_ff % 8 == 0 && d.proj_dim % 8 == 0;
}

struct LayerMats {
    metal::Mat qkv, out, up, down;
};

struct LayerParams {
    metal::Buf ln1_w, ln1_b, qkv_b, out_b, ln2_w, ln2_b, up_b, down_b;
};

void gemm_or_mv(metal::Dispatch& d, const metal::Mat& m, const metal::Buf& x, const metal::Buf& y, uint32_t n) {
    metal::MvConfig c;
    c.gemm = true;
    metal::mv(d, c, m, x, y, static_cast<int>(n));
}

void dispatch_elt(metal::Dispatch& d, const char* kernel, std::initializer_list<metal::Buf> bufs, uint64_t count,
                  uint32_t cols, uint32_t act = 0) {
    d.run(kernel, bufs, MtEltParams{static_cast<uint32_t>(count), cols, act}, grid1((count + 255) / 256), grid1(256));
}

void wait_cb(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) throw std::runtime_error(std::string("Metal vision tower: ") + cb.error.description.UTF8String);
}

}  // namespace

struct MetalEncoder::Impl {
    const Mmproj& tower;
    bool gpu_ok = false;
    std::unique_ptr<metal::Device> dev;
    std::unique_ptr<metal::Weights> w;
    std::vector<LayerMats> mats;
    std::vector<LayerParams> params;
    metal::Mat mm0_w, mm2_w;
    metal::Buf post_w, post_b, mm0_b, mm2_b;

    explicit Impl(const Mmproj& t) : tower(t), gpu_ok(supported_gpu_shape(t.dims())) {
        if (!gpu_ok) return;
        dev = std::make_unique<metal::Device>();
        w = std::make_unique<metal::Weights>(*dev, t.gguf());
        for (const TowerLayer& l : t.layers()) {
            mats.push_back({w->mat(l.qkv_w), w->mat(l.out_w), w->mat(l.up_w), w->mat(l.down_w)});
            params.push_back({w->vec(l.ln1_w), w->vec(l.ln1_b), w->vec(l.qkv_b), w->vec(l.out_b), w->vec(l.ln2_w),
                              w->vec(l.ln2_b), w->vec(l.up_b), w->vec(l.down_b)});
        }
        post_w = w->vec(t.post_ln_w), post_b = w->vec(t.post_ln_b);
        mm0_w = w->mat(t.mm0_w), mm0_b = w->vec(t.mm0_b);
        mm2_w = w->mat(t.mm2_w), mm2_b = w->vec(t.mm2_b);
    }

    struct Work {
        metal::ScopedBuf x, y, z, out, qkv, cos, sin, blocks;
        uint32_t n_blocks = 0;
    };

    Work alloc_work(uint32_t n, const TowerDims& d, const std::vector<PatchPos>& order) {
        const auto E = static_cast<uint64_t>(d.n_embd), FF = static_cast<uint64_t>(d.n_ff);
        const auto proj = static_cast<uint64_t>(d.proj_dim), rows = uint64_t{n} / 4;
        const int hd = d.head_dim();
        std::vector<float> cos_t, sin_t;
        qwen3vl_rotary_tables(order, hd, cos_t, sin_t);
        std::vector<MtAttnBlock> blk;
        for (int q = 0; q < static_cast<int>(n); q += kAttnQueries)
            blk.push_back({q, std::min(kAttnQueries, static_cast<int>(n) - q), 0, static_cast<int>(n)});
        // +8 slack rows on qkv so simdgroup_load in mt_vit_attn stays in bounds when n % 8 != 0
        Work wk{metal::ScopedBuf(*dev, dev->floats(uint64_t{n} * E)),
                metal::ScopedBuf(*dev, dev->floats(uint64_t{n} * std::max<uint64_t>(3 * E, FF))),
                metal::ScopedBuf(*dev, dev->floats(std::max<uint64_t>(uint64_t{n} * E, rows * proj))),
                metal::ScopedBuf(*dev, dev->floats(rows * proj)),
                metal::ScopedBuf(*dev, dev->floats(((uint64_t{n} + 8) * 3 * E + 1) / 2)),
                metal::ScopedBuf(*dev, dev->floats(cos_t.size())),
                metal::ScopedBuf(*dev, dev->floats(sin_t.size())),
                metal::ScopedBuf(*dev, dev->floats(blk.size() * (sizeof(MtAttnBlock) / 4))),
                static_cast<uint32_t>(blk.size())};
        std::memcpy(wk.cos.get().f32(), cos_t.data(), cos_t.size() * sizeof(float));
        std::memcpy(wk.sin.get().f32(), sin_t.data(), sin_t.size() * sizeof(float));
        std::memcpy(wk.blocks.get().f32(), blk.data(), blk.size() * sizeof(MtAttnBlock));
        return wk;
    }

    void encode_layer(metal::Dispatch& d, size_t il, uint32_t n, const Work& wk) {
        const TowerDims& td = tower.dims();
        const auto E = static_cast<uint32_t>(td.n_embd), FF = static_cast<uint32_t>(td.n_ff);
        const auto hd = static_cast<uint32_t>(td.head_dim()), heads = static_cast<uint32_t>(td.n_head);
        const LayerMats& m = mats[il];
        const LayerParams& p = params[il];
        d.run("mt_layer_norm", {wk.x.get(), p.ln1_w, p.ln1_b, wk.z.get()}, MtNormParams{E, td.eps}, grid1(n),
              grid1(kRowThreads));
        gemm_or_mv(d, m.qkv, wk.z.get(), wk.y.get(), n);
        d.run("mt_qkv_post", {wk.y.get(), p.qkv_b, wk.cos.get(), wk.sin.get(), wk.qkv.get()},
              MtQkvParams{heads, hd, 1.0f / std::sqrt(static_cast<float>(hd))}, grid1(n), grid1(kRowThreads));
        d.run("mt_vit_attn_" + std::to_string(hd), {wk.qkv.get(), wk.z.get(), wk.blocks.get()}, MtAttnParams{heads},
              MTLSizeMake(wk.n_blocks, heads, 1), grid1(kRowThreads));
        gemm_or_mv(d, m.out, wk.z.get(), wk.y.get(), n);
        dispatch_elt(d, "mt_bias_residual", {wk.x.get(), wk.y.get(), p.out_b}, uint64_t{n} * E, E);
        d.run("mt_layer_norm", {wk.x.get(), p.ln2_w, p.ln2_b, wk.z.get()}, MtNormParams{E, td.eps}, grid1(n),
              grid1(kRowThreads));
        gemm_or_mv(d, m.up, wk.z.get(), wk.y.get(), n);
        dispatch_elt(d, "mt_bias_act", {wk.y.get(), p.up_b}, uint64_t{n} * FF, FF, kActTanh);
        gemm_or_mv(d, m.down, wk.y.get(), wk.z.get(), n);
        dispatch_elt(d, "mt_bias_residual", {wk.x.get(), wk.z.get(), p.down_b}, uint64_t{n} * E, E);
    }

    void encode_merger(metal::Dispatch& d, uint32_t n, const Work& wk) {
        const TowerDims& td = tower.dims();
        const auto E = static_cast<uint32_t>(td.n_embd), rows = n / 4;
        const uint32_t wide = 4 * E, proj = static_cast<uint32_t>(td.proj_dim);
        d.run("mt_layer_norm", {wk.x.get(), post_w, post_b, wk.z.get()}, MtNormParams{E, td.eps}, grid1(n),
              grid1(kRowThreads));
        gemm_or_mv(d, mm0_w, wk.z.get(), wk.y.get(), rows);
        dispatch_elt(d, "mt_bias_act", {wk.y.get(), mm0_b}, uint64_t{rows} * wide, wide, kActTanh);
        gemm_or_mv(d, mm2_w, wk.y.get(), wk.z.get(), rows);
        dispatch_elt(d, "mt_bias_out", {wk.z.get(), mm2_b, wk.out.get()}, uint64_t{rows} * proj, proj);
    }

    std::vector<float> run(const Image& resized, const Plan& plan) {
        if (!gpu_ok) return encode_ref(tower, resized, plan);
        const TowerDims& td = tower.dims();
        if (plan.grid_w <= 0 || plan.grid_h <= 0 || (plan.grid_w % 2) != 0 || (plan.grid_h % 2) != 0)
            throw std::invalid_argument("MetalEncoder: invalid patch grid");
        const auto n = static_cast<uint32_t>(plan.grid_w * plan.grid_h);
        const auto order = patch_positions(plan);
        const std::vector<float> x0 = embed_patches(tower, resized, plan);
        Work wk = alloc_work(n, td, order);
        std::memcpy(wk.x.get().f32(), x0.data(), x0.size() * sizeof(float));
        // One command buffer per layer keeps each dispatch far below macOS's 0.5 s limit (metal/AGENTS.md)
        for (size_t step = 0; step <= mats.size(); step++) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [dev->queue() commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                metal::ComputeEncoderGuard guard{enc};
                metal::Dispatch d{enc, *dev};
                if (step < mats.size())
                    encode_layer(d, step, n, wk);
                else
                    encode_merger(d, n, wk);
                guard.end();
                wait_cb(cb);
            }
        }
        const size_t total = size_t(n / 4) * size_t(td.proj_dim);
        const float* o = wk.out.get().f32();
        return std::vector<float>(o, o + total);
    }
};

MetalEncoder::MetalEncoder(const Mmproj& tower, TowerPlacement) : impl_(std::make_unique<Impl>(tower)) {}
MetalEncoder::~MetalEncoder() = default;

std::vector<float> MetalEncoder::encode(const Image& resized, const Plan& plan) { return impl_->run(resized, plan); }

}  // namespace tona::vision
