// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Metal vision tower of the MinerU reader: see tower.h
#include "backends/metal/models/mineru/tower.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#include "backends/metal/guards.h"
#include "backends/metal/kernels/params.h"
#include "backends/metal/matmul.h"
#include "backends/metal/models/mineru/pieces.h"
#include "backends/metal/weights.h"
#include "models/mineru/oracle_ops.h"

namespace tona::metal::mineru {

using namespace tona::mineru;

namespace {

constexpr uint32_t kRowThreads = 256;
constexpr int kAttnQueries = 64;  // queries of one attention block: MT_ATTN_Q of kernels/mineru_tower.metal

int pad32(int v) { return (v + 31) / 32 * 32; }

struct LayerMats {
    Mat qkv, out, up, down;  // q, k and v stacked into one [3 E][E] matrix
};

struct LayerParams {
    Buf ln1_w, ln1_b, qkv_b, out_b, ln2_w, ln2_b, up_b, down_b;
};

Mat f16_mat(const Buf& w, uint32_t rows, uint32_t k) {
    Mat m;
    m.w = w, m.kernel_type = "F16", m.k = k, m.rows = rows, m.row_bytes = k * 2;
    return m;
}

void copy_f16(const Buf& dst, const TensorInfo& t, size_t offset) {
    if (t.type != 1) throw GpuFailed("the tower of the reader needs F16 weights: " + t.name);
    std::memcpy(static_cast<uint8_t*>(host(dst)) + offset, t.data, t.bytes);
}

}  // namespace

std::vector<ReaderPiece> metal_tower_pieces(const ReaderBuild& b) {
    std::vector<ReaderPiece> out;
    for (const ReaderPiece& p : tona::mineru::tower_pieces(b))
        if (p.name != "work.h" && p.name != "work.att" && p.name != "work.up" && p.name != "work.patches")
            out.push_back(p);
    out.push_back({"work.z", int64_t{b.limits.max_patches} * b.vision->n_embd * 4});
    return out;
}

class MetalTower final : public GpuTower {
public:
    MetalTower(const ReaderBuild& b, std::shared_ptr<Device> dev)
        : hp_(*b.vision),
          vw_(*b.vision_weights),
          placement_(b.placement),
          limits_(b.limits),
          dev_(std::move(dev)),
          pieces_(*dev_, metal_tower_pieces(b)) {
        if (hp_.head_dim != 64 && hp_.head_dim != 80)
            throw GpuFailed("the reader tower has no attention for head size " + std::to_string(hp_.head_dim));
        upload();
    }
    std::vector<float> encode(const std::vector<TowerImage>& images, const std::atomic<bool>* cancel) override;
    void set_yield(const std::atomic<bool>* yield) override { yield_ = yield; }

private:
    void upload();
    void upload_params();
    void stage_layer(size_t il);
    void encode_layer(Dispatch& d, size_t il, uint32_t n);
    void encode_merger(Dispatch& d, uint32_t n);
    void prepare(const std::vector<TowerImage>& images, uint32_t n);
    std::vector<float> run_group(const std::vector<TowerImage>& images, const std::atomic<bool>* cancel);
    void gemm(Dispatch& d, const Mat& m, const Buf& x, const Buf& y, uint32_t n) {
        MvConfig c;
        c.gemm = true;
        try {
            mv(d, c, m, x, y, static_cast<int>(n));
        } catch (const std::exception& e) {
            throw GpuFailed(e.what());
        }
    }
    void elt(Dispatch& d, const char* kernel, std::initializer_list<Buf> bufs, uint64_t count, uint32_t cols,
             uint32_t act = 0) {
        d.run(kernel, bufs, MtEltParams{static_cast<uint32_t>(count), cols, act}, grid1((count + 255) / 256),
              grid1(256));
    }
    void layer_norm(Dispatch& d, const Buf& w, const Buf& b, uint32_t n) {
        d.run("mt_layer_norm", {x_, w, b, z_}, MtNormParams{static_cast<uint32_t>(hp_.n_embd), hp_.ln_eps}, grid1(n),
              grid1(kRowThreads));
    }
    Buf vec(const std::string& name, const std::vector<float>& v) {
        const Buf b = pieces_.take<float>(name.c_str(), static_cast<int64_t>(v.size()));
        std::memcpy(host(b), v.data(), v.size() * 4);
        return b;
    }

    VisionHparams hp_;
    VisionWeights vw_;
    GpuPlacement placement_;
    ReaderLimits limits_;
    std::shared_ptr<Device> dev_;
    Pieces pieces_;
    int kpad_ = 0;
    std::vector<LayerMats> mats_;  // all layers, or the two staging slots
    std::vector<LayerParams> params_;
    Mat patch_w_, mm0_w_, mm2_w_;
    Buf post_w_, post_b_, mm0_b_, mm2_b_;
    // Work: x the residual, y the widest product (and the patch input, the activation), z the normed rows and the
    // attention output, qkv the rotated q, k, v (F16)
    Buf x_, y_, z_, out_, cos_, sin_, qkv_, blocks_;
    uint32_t n_blocks_ = 0;
    const std::atomic<bool>* yield_ = nullptr;
};

static_assert(sizeof(MtAttnBlock) == 16, "the list of pieces counts attention blocks of 16 bytes");

void MetalTower::upload_params() {
    const auto f32 = [](const TensorInfo* t) { return ref::f32_vector(*t); };
    for (size_t i = 0; i < vw_.layers.size(); ++i) {
        const VisionLayerWeights& l = vw_.layers[i];
        const std::string p = "t" + std::to_string(i) + ".";
        std::vector<float> qkv_b = f32(l.q_b);
        for (const TensorInfo* t : {l.k_b, l.v_b}) {
            const std::vector<float> v = f32(t);
            qkv_b.insert(qkv_b.end(), v.begin(), v.end());
        }
        params_.push_back({vec(p + "ln1_w", f32(l.ln1_w)), vec(p + "ln1_b", f32(l.ln1_b)), vec(p + "qkv_b", qkv_b),
                           vec(p + "out_b", f32(l.out_b)), vec(p + "ln2_w", f32(l.ln2_w)),
                           vec(p + "ln2_b", f32(l.ln2_b)), vec(p + "up_b", f32(l.up_b)),
                           vec(p + "down_b", f32(l.down_b))});
    }
    post_w_ = vec("post_w", f32(vw_.post_ln_w)), post_b_ = vec("post_b", f32(vw_.post_ln_b));
    mm0_b_ = vec("mm0_b", f32(vw_.mm0_b)), mm2_b_ = vec("mm2_b", f32(vw_.mm2_b));
}

void MetalTower::upload() {
    const auto E = static_cast<uint32_t>(hp_.n_embd), FF = static_cast<uint32_t>(hp_.n_ff);
    const int64_t n = limits_.max_patches;
    kpad_ = pad32(3 * hp_.patch * hp_.patch);
    const bool resident = placement_ == GpuPlacement::Resident;
    const size_t layers = vw_.layers.size(), slots = resident ? layers : std::min<size_t>(2, layers);
    for (size_t i = 0; i < slots; ++i) {
        const std::string p = (resident ? "t" : "stage") + std::to_string(i) + ".";
        mats_.push_back({f16_mat(pieces_.take<uint16_t>((p + "qkv").c_str(), int64_t{3} * E * E), 3 * E, E),
                         f16_mat(pieces_.take<uint16_t>((p + "out").c_str(), int64_t{E} * E), E, E),
                         f16_mat(pieces_.take<uint16_t>((p + "up").c_str(), int64_t{FF} * E), FF, E),
                         f16_mat(pieces_.take<uint16_t>((p + "down").c_str(), int64_t{E} * FF), E, FF)});
    }
    upload_params();
    const auto kp = static_cast<uint32_t>(kpad_);
    patch_w_ = f16_mat(pieces_.take<uint16_t>("patch_w", int64_t{E} * kp), E, kp);
    mm0_w_ = f16_mat(pieces_.take<uint16_t>("mm0_w", int64_t{4} * E * 4 * E), 4 * E, 4 * E);
    mm2_w_ = f16_mat(pieces_.take<uint16_t>("mm2_w", int64_t{hp_.proj_dim} * 4 * E),
                     static_cast<uint32_t>(hp_.proj_dim), 4 * E);
    // the two temporal kernels act on the same frame: added once (merged_patch_weights reads rows of 588)
    const std::vector<float> merged = merged_patch_weights(vw_, hp_);
    const int cols = 3 * hp_.patch * hp_.patch;
    auto* pw = static_cast<_Float16*>(host(patch_w_.w));
    for (uint32_t r = 0; r < E; ++r)
        for (int c = 0; c < kpad_; ++c)
            pw[size_t{r} * kp + c] =
                static_cast<_Float16>(c < cols ? merged[size_t{r} * cols + static_cast<size_t>(c)] : 0.0f);
    copy_f16(mm0_w_.w, *vw_.mm0_w, 0);
    copy_f16(mm2_w_.w, *vw_.mm2_w, 0);
    if (resident)
        for (size_t i = 0; i < layers; ++i) stage_layer(i);
    x_ = pieces_.take<float>("work.x", n * E);
    y_ = pieces_.take<float>("work.y", n * std::max<int64_t>(3 * int64_t{E}, FF));
    out_ = pieces_.take<float>("work.out", n / 4 * hp_.proj_dim);
    cos_ = pieces_.take<float>("work.cos", n * hp_.head_dim / 2);
    sin_ = pieces_.take<float>("work.sin", n * hp_.head_dim / 2);
    qkv_ = pieces_.take<uint16_t>("work.qkv", n * 3 * E);
    blocks_ = pieces_.take<MtAttnBlock>("work.blocks", n / kAttnQueries + n / 4 + 1);
    z_ = pieces_.take<float>("work.z", n * E);
    pieces_.done();
}

// Layer il into its slot: its own when resident, the staging slot of its parity when streamed (the GPU is idle: every
// layer is waited for)
void MetalTower::stage_layer(size_t il) {
    const VisionLayerWeights& l = vw_.layers[il];
    const LayerMats& m = mats_[placement_ == GpuPlacement::Resident ? il : il % 2];
    const size_t e2 = size_t(hp_.n_embd) * hp_.n_embd * 2;
    copy_f16(m.qkv.w, *l.q, 0);
    copy_f16(m.qkv.w, *l.k, e2);
    copy_f16(m.qkv.w, *l.v, 2 * e2);
    copy_f16(m.out.w, *l.out, 0);
    copy_f16(m.up.w, *l.up, 0);
    copy_f16(m.down.w, *l.down, 0);
}

void MetalTower::encode_layer(Dispatch& d, size_t il, uint32_t n) {
    const auto E = static_cast<uint32_t>(hp_.n_embd), FF = static_cast<uint32_t>(hp_.n_ff);
    const LayerMats& m = mats_[placement_ == GpuPlacement::Resident ? il : il % 2];
    const LayerParams& p = params_[il];
    const auto hd = static_cast<uint32_t>(hp_.head_dim), heads = static_cast<uint32_t>(hp_.n_head);
    layer_norm(d, p.ln1_w, p.ln1_b, n);
    gemm(d, m.qkv, z_, y_, n);
    d.run("mt_qkv_post", {y_, p.qkv_b, cos_, sin_, qkv_}, MtQkvParams{heads, hd, 1.0f / std::sqrt(float(hd))}, grid1(n),
          grid1(kRowThreads));
    d.run("mt_vit_attn_" + std::to_string(hd), {qkv_, z_, blocks_}, MtAttnParams{heads},
          MTLSizeMake(n_blocks_, heads, 1), grid1(kRowThreads));
    gemm(d, m.out, z_, y_, n);
    elt(d, "mt_bias_residual", {x_, y_, p.out_b}, uint64_t{n} * E, E);
    layer_norm(d, p.ln2_w, p.ln2_b, n);
    gemm(d, m.up, z_, y_, n);
    elt(d, "mt_bias_act", {y_, p.up_b}, uint64_t{n} * FF, FF, 0);
    gemm(d, m.down, y_, z_, n);
    elt(d, "mt_bias_residual", {x_, z_, p.down_b}, uint64_t{n} * E, E);
}

// Four consecutive patches of the merge order are one row of the merger input
void MetalTower::encode_merger(Dispatch& d, uint32_t n) {
    const auto E = static_cast<uint32_t>(hp_.n_embd), rows = n / static_cast<uint32_t>(hp_.merge * hp_.merge);
    const uint32_t wide = E * static_cast<uint32_t>(hp_.merge * hp_.merge), proj = static_cast<uint32_t>(hp_.proj_dim);
    layer_norm(d, post_w_, post_b_, n);
    gemm(d, mm0_w_, z_, y_, rows);
    elt(d, "mt_bias_act", {y_, mm0_b_}, uint64_t{rows} * wide, wide, 1);
    gemm(d, mm2_w_, y_, z_, rows);
    elt(d, "mt_bias_out", {z_, mm2_b_, out_}, uint64_t{rows} * proj, proj);
}

// The patch rows (padded to kpad, F32 in y), the rotary tables and the attention blocks of the group
void MetalTower::prepare(const std::vector<TowerImage>& images, uint32_t n) {
    const int cols = 3 * hp_.patch * hp_.patch;
    auto* patches = static_cast<float*>(host(y_));
    std::memset(patches, 0, size_t{n} * kpad_ * 4);
    std::vector<float> cos_t, sin_t;
    std::vector<MtAttnBlock> blocks;
    int at = 0;
    for (const TowerImage& im : images) {
        const int count = im.grid_h * im.grid_w;
        for (int p = 0; p < count; ++p)
            std::memcpy(patches + size_t(at + p) * kpad_, im.patches.data() + size_t(p) * cols, size_t(cols) * 4);
        const RotaryTables rot = vision_rotary_tables(im.grid_h, im.grid_w, hp_);
        cos_t.insert(cos_t.end(), rot.cos.begin(), rot.cos.end());
        sin_t.insert(sin_t.end(), rot.sin.begin(), rot.sin.end());
        for (int q = 0; q < count; q += kAttnQueries)
            blocks.push_back({at + q, std::min(kAttnQueries, count - q), at, at + count});
        at += count;
    }
    std::memcpy(host(cos_), cos_t.data(), cos_t.size() * 4);
    std::memcpy(host(sin_), sin_t.data(), sin_t.size() * 4);
    std::memcpy(host(blocks_), blocks.data(), blocks.size() * sizeof(MtAttnBlock));
    n_blocks_ = static_cast<uint32_t>(blocks.size());
}

// One command buffer per layer, each waited for: it stays far under the backend's 0.5 s (AGENTS.md), a streamed layer
// is copied while the GPU is idle, and `cancel` or the yield flag stop between two layers
std::vector<float> MetalTower::run_group(const std::vector<TowerImage>& images, const std::atomic<bool>* cancel) {
    int64_t total = 0;
    for (const TowerImage& im : images) total += int64_t{im.grid_h} * im.grid_w;
    if (total > limits_.max_patches) throw GpuFailed("more patches than the reader tower was planned for");
    const auto n = static_cast<uint32_t>(total);
    prepare(images, n);
    const size_t layers = vw_.layers.size();
    for (size_t step = 0; step <= layers; ++step) {
        if (step < layers && placement_ == GpuPlacement::Streamed) stage_layer(step);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [dev_->queue() commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ComputeEncoderGuard guard{enc};
            Dispatch d{enc, *dev_};
            if (step == 0) gemm(d, patch_w_, y_, x_, n);
            if (step < layers)
                encode_layer(d, step, n);
            else
                encode_merger(d, n);
            guard.end();
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) throw GpuFailed(std::string("Metal reader tower: ") + cb.error.description.UTF8String);
        }
        if ((cancel && cancel->load(std::memory_order_relaxed)) || (yield_ && yield_->load(std::memory_order_relaxed)))
            return {};
    }
    const size_t rows = n / static_cast<uint32_t>(hp_.merge * hp_.merge) * static_cast<size_t>(hp_.proj_dim);
    const auto* o = static_cast<const float*>(host(out_));
    return std::vector<float>(o, o + rows);
}

std::vector<float> MetalTower::encode(const std::vector<TowerImage>& images, const std::atomic<bool>* cancel) {
    std::vector<float> out;
    std::vector<TowerImage> group;
    int64_t in_group = 0;
    auto flush = [&] {
        if (group.empty()) return true;
        const std::vector<float> rows = run_group(group, cancel);
        if (rows.empty()) return false;
        out.insert(out.end(), rows.begin(), rows.end());
        group.clear(), in_group = 0;
        return true;
    };
    for (const TowerImage& im : images) {
        const int64_t count = int64_t{im.grid_h} * im.grid_w;
        if (in_group + count > limits_.max_patches && !flush()) return {};
        group.push_back(im);
        in_group += count;
    }
    return flush() ? out : std::vector<float>{};
}

std::unique_ptr<GpuTower> make_tower(const ReaderBuild& build, std::shared_ptr<Device> dev) {
    try {
        return std::make_unique<MetalTower>(build, std::move(dev));
    } catch (const GpuFailed&) {
        throw;
    } catch (const std::exception& e) {
        throw GpuFailed(e.what());
    }
}

}  // namespace tona::metal::mineru
