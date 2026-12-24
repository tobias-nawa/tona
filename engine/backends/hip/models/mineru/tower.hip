// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// HIP vision tower of the MinerU reader: see tower.h. Passes in tower_kernels.h, matrix products in kernels/gemm.
#include <algorithm>
#include <cstring>
#include <format>

#include "backends/hip/kernels/gemm/gemm.h"
#include "backends/hip/models/mineru/arena.h"
#include "backends/hip/models/mineru/tower.h"
#include "backends/hip/models/mineru/tower_kernels.h"
#include "models/mineru/oracle_ops.h"

namespace tona::gpu::mineru {

namespace {

using namespace tona::mineru;

// Matrices of one layer on the card, the three attention kernels stacked into one [3 E][E] matrix
struct Mats {
    _Float16 *qkv, *out, *up, *down;
};

struct Params {
    float *ln1_w, *ln1_b, *qkv_b, *out_b, *ln2_w, *ln2_b, *up_b, *down_b;
};

void copy_f16(_Float16* dst, const TensorInfo& t, size_t offset_bytes, hipStream_t st) {
    if (t.type != 1) throw GpuFailed("the tower of the reader needs F16 weights: " + t.name);
    check(hipMemcpyAsync(reinterpret_cast<uint8_t*>(dst) + offset_bytes, t.data, t.bytes, hipMemcpyHostToDevice, st),
          "weights to the card");
}

std::vector<float> stacked(const TensorInfo* a, const TensorInfo* b, const TensorInfo* c) {
    std::vector<float> v;
    for (const TensorInfo* t : {a, b, c}) {
        const std::vector<float> p = ref::f32_vector(*t);
        v.insert(v.end(), p.begin(), p.end());
    }
    return v;
}

// Work area of one call
struct Work {
    float *x, *y, *out, *cos_t, *sin_t;
    _Float16 *h, *qkv, *att, *up, *patches;
    AttnBlock* blocks;
};

}  // namespace

class HipTower final : public GpuTower {
public:
    HipTower(const ReaderBuild& b, const GpuArena& lent)
        : hp_(*b.vision),
          vw_(*b.vision_weights),
          placement_(b.placement),
          limits_(b.limits),
          arena_(lent, tower_pieces(b)) {
        check(hipStreamCreateWithFlags(&st_, hipStreamNonBlocking), "stream");
        try {
            upload();
        } catch (...) {
            (void)hipStreamDestroy(st_);
            throw;
        }
    }
    ~HipTower() override { (void)hipStreamDestroy(st_); }

    std::vector<float> encode(const std::vector<TowerImage>& images, const std::atomic<bool>* cancel) override;
    void set_yield(const std::atomic<bool>* yield) override { yield_ = yield; }

private:
    void upload();
    void stage_layer(size_t il);
    void run_layer(size_t il, int64_t n, const Work& w);
    void merger(int64_t n, const Work& w);
    void launch_attention(const Work& w, int heads);
    std::vector<float> run_group(const std::vector<TowerImage>& images, const std::atomic<bool>* cancel);
    void gemm(const _Float16* x, const _Float16* w, float* y, int64_t t, int n, int k) {
        tona::gpu::gemm_f16(x, w, y, {static_cast<int>(t), n, k}, st_);
    }

    VisionHparams hp_;
    VisionWeights vw_;
    GpuPlacement placement_;
    ReaderLimits limits_;
    Arena arena_;
    hipStream_t st_ = nullptr;
    int kpad_ = 0;
    std::vector<Mats> mats_;  // all layers, or the two staging buffers
    std::vector<Params> params_;
    _Float16 *patch_w_ = nullptr, *mm0_w_ = nullptr, *mm2_w_ = nullptr;
    float *post_w_ = nullptr, *post_b_ = nullptr, *mm0_b_ = nullptr, *mm2_b_ = nullptr;
    Work work_{};
    int n_blocks_ = 0;
    const std::atomic<bool>* yield_ = nullptr;  // a chat wants the card: stop between two layers like `cancel`
};

static_assert(sizeof(AttnBlock) == 16 && kAttnQueries == 64,
              "the list of pieces counts blocks of 16 bytes per 64 queries");

int64_t tower_bytes(const ReaderBuild& b) { return pieces_bytes(tower_pieces(b)); }

void HipTower::upload() {
    const int64_t E = hp_.n_embd, FF = hp_.n_ff, n = limits_.max_patches;
    kpad_ = pad32(3 * hp_.patch * hp_.patch);
    const bool resident = placement_ == GpuPlacement::Resident;
    const size_t layers = vw_.layers.size(), slots = resident ? layers : std::min<size_t>(2, layers);
    for (size_t i = 0; i < slots; ++i) {
        const std::string p = (resident ? "t" : "stage") + std::to_string(i) + ".";
        mats_.push_back(
            {arena_.take<_Float16>((p + "qkv").c_str(), 3 * E * E), arena_.take<_Float16>((p + "out").c_str(), E * E),
             arena_.take<_Float16>((p + "up").c_str(), FF * E), arena_.take<_Float16>((p + "down").c_str(), E * FF)});
    }
    for (size_t i = 0; i < layers; ++i) {
        const VisionLayerWeights& l = vw_.layers[i];
        const std::string p = "t" + std::to_string(i) + ".";
        const auto up = [&](const char* name, const std::vector<float>& v) {
            return upload_f32(arena_, p + name, v, st_);
        };
        params_.push_back({up("ln1_w", ref::f32_vector(*l.ln1_w)), up("ln1_b", ref::f32_vector(*l.ln1_b)),
                           up("qkv_b", stacked(l.q_b, l.k_b, l.v_b)), up("out_b", ref::f32_vector(*l.out_b)),
                           up("ln2_w", ref::f32_vector(*l.ln2_w)), up("ln2_b", ref::f32_vector(*l.ln2_b)),
                           up("up_b", ref::f32_vector(*l.up_b)), up("down_b", ref::f32_vector(*l.down_b))});
    }
    post_w_ = upload_f32(arena_, "post_w", ref::f32_vector(*vw_.post_ln_w), st_);
    post_b_ = upload_f32(arena_, "post_b", ref::f32_vector(*vw_.post_ln_b), st_);
    mm0_b_ = upload_f32(arena_, "mm0_b", ref::f32_vector(*vw_.mm0_b), st_);
    mm2_b_ = upload_f32(arena_, "mm2_b", ref::f32_vector(*vw_.mm2_b), st_);
    patch_w_ = arena_.take<_Float16>("patch_w", E * kpad_);
    mm0_w_ = arena_.take<_Float16>("mm0_w", 4 * E * 4 * E);
    mm2_w_ = arena_.take<_Float16>("mm2_w", int64_t{hp_.proj_dim} * 4 * E);
    const std::vector<float> merged = merged_patch_weights(vw_, hp_);
    std::vector<_Float16> padded(static_cast<size_t>(E * kpad_), (_Float16)0.0f);
    const int cols = 3 * hp_.patch * hp_.patch;
    for (int64_t r = 0; r < E; ++r) {
        for (int c = 0; c < cols; ++c)
            padded[static_cast<size_t>(r * kpad_ + c)] = (_Float16)merged[static_cast<size_t>(r * cols + c)];
    }
    check(hipMemcpyAsync(patch_w_, padded.data(), padded.size() * 2, hipMemcpyHostToDevice, st_), "patch kernel");
    copy_f16(mm0_w_, *vw_.mm0_w, 0, st_);
    copy_f16(mm2_w_, *vw_.mm2_w, 0, st_);
    if (resident) {
        for (size_t i = 0; i < layers; ++i) stage_layer(i);
    }
    work_.x = arena_.take<float>("work.x", n * E);
    work_.y = arena_.take<float>("work.y", n * std::max<int64_t>(3 * E, FF));
    work_.out = arena_.take<float>("work.out", n / 4 * hp_.proj_dim);
    work_.cos_t = arena_.take<float>("work.cos", n * hp_.head_dim / 2);
    work_.sin_t = arena_.take<float>("work.sin", n * hp_.head_dim / 2);
    work_.h = arena_.take<_Float16>("work.h", n * E);
    work_.qkv = arena_.take<_Float16>("work.qkv", n * 3 * E);
    work_.att = arena_.take<_Float16>("work.att", n * E);
    work_.up = arena_.take<_Float16>("work.up", n * FF);
    work_.patches = arena_.take<_Float16>("work.patches", n * kpad_);
    work_.blocks = arena_.take<AttnBlock>("work.blocks", n / kAttnQueries + n / 4 + 1);
    arena_.done();
    check(hipStreamSynchronize(st_), "weights to the card");
}

// Layer il into its slot: its own when resident, the staging buffer of its parity when streamed
void HipTower::stage_layer(size_t il) {
    const VisionLayerWeights& l = vw_.layers[il];
    const Mats& m = mats_[placement_ == GpuPlacement::Resident ? il : il % 2];
    const size_t e2 = static_cast<size_t>(hp_.n_embd) * hp_.n_embd * 2;
    copy_f16(m.qkv, *l.q, 0, st_);
    copy_f16(m.qkv, *l.k, e2, st_);
    copy_f16(m.qkv, *l.v, 2 * e2, st_);
    copy_f16(m.out, *l.out, 0, st_);
    copy_f16(m.up, *l.up, 0, st_);
    copy_f16(m.down, *l.down, 0, st_);
}

void HipTower::run_layer(size_t il, int64_t n, const Work& w) {
    const int E = hp_.n_embd, FF = hp_.n_ff, heads = hp_.n_head;
    const Mats& m = mats_[placement_ == GpuPlacement::Resident ? il : il % 2];
    const Params& p = params_[il];
    const int64_t cnt = n * E;
    const int grid = static_cast<int>(std::min<int64_t>((cnt + 255) / 256, 8192));
    hipLaunchKernelGGL(k_layer_norm_half, dim3(static_cast<unsigned>(n)), dim3(kRowThreads), 0, st_, w.x, p.ln1_w,
                       p.ln1_b, w.h, E, hp_.ln_eps);
    gemm(w.h, m.qkv, w.y, n, 3 * E, E);
    hipLaunchKernelGGL(k_qkv_post, dim3(static_cast<unsigned>(n)), dim3(kRowThreads), 0, st_,
                       QkvArgs{w.y, p.qkv_b, w.cos_t, w.sin_t, w.qkv, heads, hp_.head_dim,
                               1.0f / std::sqrt(static_cast<float>(hp_.head_dim))});
    launch_attention(w, heads);
    gemm(w.att, m.out, w.y, n, E, E);
    hipLaunchKernelGGL(k_bias_residual, dim3(grid), dim3(256), 0, st_, w.x, w.y, p.out_b, cnt, E);
    hipLaunchKernelGGL(k_layer_norm_half, dim3(static_cast<unsigned>(n)), dim3(kRowThreads), 0, st_, w.x, p.ln2_w,
                       p.ln2_b, w.h, E, hp_.ln_eps);
    gemm(w.h, m.up, w.y, n, FF, E);
    const int64_t up_cnt = n * FF;
    hipLaunchKernelGGL(k_bias_act_half, dim3(static_cast<unsigned>(std::min<int64_t>((up_cnt + 255) / 256, 8192))),
                       dim3(256), 0, st_, w.y, p.up_b, w.up, up_cnt, FF, Act::QuickGelu);
    gemm(w.up, m.down, w.y, n, E, FF);
    hipLaunchKernelGGL(k_bias_residual, dim3(grid), dim3(256), 0, st_, w.x, w.y, p.down_b, cnt, E);
}

void HipTower::launch_attention(const Work& w, int heads) {
    const dim3 grid(static_cast<unsigned>(n_blocks_), static_cast<unsigned>(heads)), block(kAttnThreads);
    switch (hp_.head_dim) {
        case 16:
            hipLaunchKernelGGL((k_vit_attention<16>), grid, block, 0, st_, w.qkv, w.att, w.blocks, heads);
            break;
        case 64:
            hipLaunchKernelGGL((k_vit_attention<64>), grid, block, 0, st_, w.qkv, w.att, w.blocks, heads);
            break;
        case 80:
            hipLaunchKernelGGL((k_vit_attention<80>), grid, block, 0, st_, w.qkv, w.att, w.blocks, heads);
            break;
        default:
            throw GpuFailed("the reader tower has no attention for head size " + std::to_string(hp_.head_dim));
    }
}

void HipTower::merger(int64_t n, const Work& w) {
    const int E = hp_.n_embd, rows = static_cast<int>(n / (hp_.merge * hp_.merge)), wide = E * hp_.merge * hp_.merge;
    hipLaunchKernelGGL(k_layer_norm_half, dim3(static_cast<unsigned>(n)), dim3(kRowThreads), 0, st_, w.x, post_w_,
                       post_b_, w.h, E, hp_.ln_eps);
    // four consecutive patches of the merge order are one row of the merger input
    gemm(w.h, mm0_w_, w.y, rows, wide, wide);
    const int64_t hid = int64_t{rows} * wide;
    hipLaunchKernelGGL(k_bias_act_half, dim3(static_cast<unsigned>(std::min<int64_t>((hid + 255) / 256, 8192))),
                       dim3(256), 0, st_, w.y, mm0_b_, w.att, hid, wide, Act::GeluErf);
    gemm(w.att, mm2_w_, w.y, rows, hp_.proj_dim, wide);
    const int64_t outn = int64_t{rows} * hp_.proj_dim;
    hipLaunchKernelGGL(k_bias_out, dim3(static_cast<unsigned>(std::min<int64_t>((outn + 255) / 256, 8192))), dim3(256),
                       0, st_, w.y, mm2_b_, w.out, outn, hp_.proj_dim);
}

std::vector<float> HipTower::run_group(const std::vector<TowerImage>& images, const std::atomic<bool>* cancel) {
    const int E = hp_.n_embd, cols = 3 * hp_.patch * hp_.patch;
    int64_t n = 0;
    for (const TowerImage& im : images) n += int64_t{im.grid_h} * im.grid_w;
    if (n > limits_.max_patches) throw GpuFailed("more patches than the reader tower was planned for");
    std::vector<_Float16> patches(static_cast<size_t>(n * kpad_), (_Float16)0.0f);
    std::vector<float> cos_t, sin_t;
    std::vector<AttnBlock> blocks;
    int64_t at = 0;
    for (const TowerImage& im : images) {
        const int64_t count = int64_t{im.grid_h} * im.grid_w;
        for (int64_t p = 0; p < count; ++p) {
            for (int c = 0; c < cols; ++c) {
                patches[static_cast<size_t>((at + p) * kpad_ + c)] =
                    (_Float16)im.patches[static_cast<size_t>(p * cols + c)];
            }
        }
        const RotaryTables rot = vision_rotary_tables(im.grid_h, im.grid_w, hp_);
        cos_t.insert(cos_t.end(), rot.cos.begin(), rot.cos.end());
        sin_t.insert(sin_t.end(), rot.sin.begin(), rot.sin.end());
        for (int64_t q = 0; q < count; q += kAttnQueries) {
            blocks.push_back({static_cast<int>(at + q), static_cast<int>(std::min<int64_t>(kAttnQueries, count - q)),
                              static_cast<int>(at), static_cast<int>(at + count)});
        }
        at += count;
    }
    n_blocks_ = static_cast<int>(blocks.size());
    check(hipMemcpyAsync(work_.patches, patches.data(), patches.size() * 2, hipMemcpyHostToDevice, st_), "patches");
    check(hipMemcpyAsync(work_.cos_t, cos_t.data(), cos_t.size() * 4, hipMemcpyHostToDevice, st_), "rotary");
    check(hipMemcpyAsync(work_.sin_t, sin_t.data(), sin_t.size() * 4, hipMemcpyHostToDevice, st_), "rotary");
    check(hipMemcpyAsync(work_.blocks, blocks.data(), blocks.size() * sizeof(AttnBlock), hipMemcpyHostToDevice, st_),
          "blocks");
    gemm(work_.patches, patch_w_, work_.x, n, E, kpad_);
    for (size_t il = 0; il < vw_.layers.size(); ++il) {
        if (placement_ == GpuPlacement::Streamed) stage_layer(il);
        run_layer(il, n, work_);
        check(hipStreamSynchronize(st_), "tower layer");  // a launch never runs longer than one layer
        check(hipGetLastError(), "tower layer");
        if ((cancel && cancel->load(std::memory_order_relaxed)) || (yield_ && yield_->load(std::memory_order_relaxed)))
            return {};
    }
    merger(n, work_);
    std::vector<float> out(static_cast<size_t>(n / (hp_.merge * hp_.merge)) * hp_.proj_dim);
    check(hipMemcpyAsync(out.data(), work_.out, out.size() * 4, hipMemcpyDeviceToHost, st_), "rows");
    check(hipStreamSynchronize(st_), "rows");
    return out;
}

std::vector<float> HipTower::encode(const std::vector<TowerImage>& images, const std::atomic<bool>* cancel) {
    std::vector<float> out;
    std::vector<TowerImage> group;
    int64_t in_group = 0;
    bool stopped = false;
    auto flush = [&] {
        if (group.empty() || stopped) return;
        std::vector<float> rows = run_group(group, cancel);
        stopped = rows.empty();
        out.insert(out.end(), rows.begin(), rows.end());
        group.clear();
        in_group = 0;
    };
    for (const TowerImage& im : images) {
        const int64_t count = int64_t{im.grid_h} * im.grid_w;
        if (in_group + count > limits_.max_patches) flush();
        group.push_back(im);
        in_group += count;
    }
    flush();
    return stopped ? std::vector<float>{} : out;
}

std::unique_ptr<tona::mineru::GpuTower> make_tower(const ReaderBuild& build, const GpuArena& arena) {
    return std::make_unique<HipTower>(build, arena);
}

}  // namespace tona::gpu::mineru
