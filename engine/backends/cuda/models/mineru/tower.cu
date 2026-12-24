// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA vision tower of the MinerU reader: see tower.h. Passes in models/mineru/gpu/reader_kernels.h, the matrix product
// and the attention tile in tower_kernels.h.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>

#include "backends/cuda/cuda.h"
#include "backends/cuda/models/mineru/arena.h"
#include "backends/cuda/models/mineru/text.h"
#include "backends/cuda/models/mineru/tower.h"
#include "backends/cuda/models/mineru/tower_kernels.h"
#include "base/env.h"
#include "core/memory/vram_reserve.h"
#include "models/mineru/oracle_ops.h"

namespace tona::cuda::reader {

namespace {

using namespace tona::mineru;

int pad32(int v) { return (v + 31) / 32 * 32; }

// Matrices of one layer on the card, the three attention kernels stacked into one [3 E][E] matrix
struct Mats {
    __half *qkv, *out, *up, *down;
};

struct Params {
    float *ln1_w, *ln1_b, *qkv_b, *out_b, *ln2_w, *ln2_b, *up_b, *down_b;
};

void copy_f16(__half* dst, const TensorInfo& t, size_t offset_bytes, cudaStream_t st) {
    if (t.type != 1) throw GpuFailed("the tower of the reader needs F16 weights: " + t.name);
    check(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(dst) + offset_bytes, t.data, t.bytes, cudaMemcpyHostToDevice, st),
          "weights to the card");
}

float* upload_f32(Arena& a, const std::string& name, const std::vector<float>& v, cudaStream_t st) {
    float* p = a.take<float>(name, static_cast<int64_t>(v.size()));
    check(cudaMemcpyAsync(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice, st), "parameters to the card");
    return p;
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
    __half *h, *qkv, *att, *up, *patches;
    AttnBlock* blocks;
};

}  // namespace

class CudaTower final : public GpuTower {
public:
    CudaTower(const ReaderBuild& b, const GpuArena& lent)
        : hp_(*b.vision),
          vw_(*b.vision_weights),
          placement_(b.placement),
          limits_(b.limits),
          arena_(lent, tower_pieces(b)) {
        check(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking), "stream");
        try {
            upload();
        } catch (...) {
            (void)cudaStreamDestroy(st_);
            throw;
        }
    }
    ~CudaTower() override { (void)cudaStreamDestroy(st_); }

    std::vector<float> encode(const std::vector<TowerImage>& images, const std::atomic<bool>* cancel) override;

private:
    void upload();
    void stage_layer(size_t il);
    void run_layer(size_t il, int64_t n, const Work& w);
    void merger(int64_t n, const Work& w);
    void launch_attention(const Work& w, int heads);
    std::vector<float> run_group(const std::vector<TowerImage>& images, const std::atomic<bool>* cancel);
    void gemm(const __half* x, const __half* w, float* y, int64_t t, int n, int k) {
        const dim3 grid(static_cast<unsigned>((n + kGemmTile - 1) / kGemmTile),
                        static_cast<unsigned>((t + kGemmTile - 1) / kGemmTile));
        k_gemm_f16<<<grid, kGemmThreads, 0, st_>>>(x, w, y, static_cast<int>(t), n, k);
    }

    VisionHparams hp_;
    VisionWeights vw_;
    GpuPlacement placement_;
    ReaderLimits limits_;
    Arena arena_;
    cudaStream_t st_ = nullptr;
    int kpad_ = 0;
    std::vector<Mats> mats_;  // all layers, or the two staging buffers
    std::vector<Params> params_;
    __half *patch_w_ = nullptr, *mm0_w_ = nullptr, *mm2_w_ = nullptr;
    float *post_w_ = nullptr, *post_b_ = nullptr, *mm0_b_ = nullptr, *mm2_b_ = nullptr;
    Work work_{};
    int n_blocks_ = 0;
};

int64_t tower_bytes(const ReaderBuild& b) { return mineru::pieces_bytes(tower_pieces(b)); }

void CudaTower::upload() {
    const int64_t E = hp_.n_embd, FF = hp_.n_ff, n = limits_.max_patches;
    kpad_ = pad32(3 * hp_.patch * hp_.patch);
    const bool resident = placement_ == GpuPlacement::Resident;
    const size_t layers = vw_.layers.size(), slots = resident ? layers : std::min<size_t>(2, layers);
    for (size_t i = 0; i < slots; ++i) {
        const std::string at = resident ? "t" + std::to_string(i) : "stage" + std::to_string(i);
        mats_.push_back({arena_.take<__half>(at + ".qkv", 3 * E * E), arena_.take<__half>(at + ".out", E * E),
                         arena_.take<__half>(at + ".up", FF * E), arena_.take<__half>(at + ".down", E * FF)});
    }
    for (size_t i = 0; i < vw_.layers.size(); ++i) {
        const VisionLayerWeights& l = vw_.layers[i];
        const std::string t = "t" + std::to_string(i);
        params_.push_back({upload_f32(arena_, t + ".ln1_w", ref::f32_vector(*l.ln1_w), st_),
                           upload_f32(arena_, t + ".ln1_b", ref::f32_vector(*l.ln1_b), st_),
                           upload_f32(arena_, t + ".qkv_b", stacked(l.q_b, l.k_b, l.v_b), st_),
                           upload_f32(arena_, t + ".out_b", ref::f32_vector(*l.out_b), st_),
                           upload_f32(arena_, t + ".ln2_w", ref::f32_vector(*l.ln2_w), st_),
                           upload_f32(arena_, t + ".ln2_b", ref::f32_vector(*l.ln2_b), st_),
                           upload_f32(arena_, t + ".up_b", ref::f32_vector(*l.up_b), st_),
                           upload_f32(arena_, t + ".down_b", ref::f32_vector(*l.down_b), st_)});
    }
    post_w_ = upload_f32(arena_, "post_w", ref::f32_vector(*vw_.post_ln_w), st_);
    post_b_ = upload_f32(arena_, "post_b", ref::f32_vector(*vw_.post_ln_b), st_);
    mm0_b_ = upload_f32(arena_, "mm0_b", ref::f32_vector(*vw_.mm0_b), st_);
    mm2_b_ = upload_f32(arena_, "mm2_b", ref::f32_vector(*vw_.mm2_b), st_);
    patch_w_ = arena_.take<__half>("patch_w", E * kpad_);
    mm0_w_ = arena_.take<__half>("mm0_w", 4 * E * 4 * E);
    mm2_w_ = arena_.take<__half>("mm2_w", int64_t{hp_.proj_dim} * 4 * E);
    const std::vector<float> merged = merged_patch_weights(vw_, hp_);
    std::vector<__half> padded(static_cast<size_t>(E * kpad_), __float2half(0.0f));
    const int cols = 3 * hp_.patch * hp_.patch;
    for (int64_t r = 0; r < E; ++r) {
        for (int c = 0; c < cols; ++c)
            padded[static_cast<size_t>(r * kpad_ + c)] = __float2half(merged[static_cast<size_t>(r * cols + c)]);
    }
    check(cudaMemcpyAsync(patch_w_, padded.data(), padded.size() * 2, cudaMemcpyHostToDevice, st_), "patch kernel");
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
    work_.h = arena_.take<__half>("work.h", n * E);
    work_.qkv = arena_.take<__half>("work.qkv", n * 3 * E);
    work_.att = arena_.take<__half>("work.att", n * E);
    work_.up = arena_.take<__half>("work.up", n * FF);
    work_.patches = arena_.take<__half>("work.patches", n * kpad_);
    work_.blocks = arena_.take<AttnBlock>("work.blocks", n / kAttnQueries + n / 4 + 1);
    arena_.done();
    check(cudaStreamSynchronize(st_), "weights to the card");
}

// Layer il into its slot: its own when resident, the staging buffer of its parity when streamed
void CudaTower::stage_layer(size_t il) {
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

void CudaTower::run_layer(size_t il, int64_t n, const Work& w) {
    const int E = hp_.n_embd, FF = hp_.n_ff, heads = hp_.n_head;
    const Mats& m = mats_[placement_ == GpuPlacement::Resident ? il : il % 2];
    const Params& p = params_[il];
    const int64_t cnt = n * E;
    const int grid = static_cast<int>(std::min<int64_t>((cnt + 255) / 256, 8192));
    k_layer_norm_half<<<dim3(static_cast<unsigned>(n)), dim3(kRowThreads), 0, st_>>>(w.x, p.ln1_w, p.ln1_b, w.h, E,
                                                                                     hp_.ln_eps);
    gemm(w.h, m.qkv, w.y, n, 3 * E, E);
    k_qkv_post<<<dim3(static_cast<unsigned>(n)), dim3(kRowThreads), 0, st_>>>(
        QkvArgs{w.y, p.qkv_b, w.cos_t, w.sin_t, w.qkv, heads, hp_.head_dim,
                1.0f / std::sqrt(static_cast<float>(hp_.head_dim))});
    launch_attention(w, heads);
    gemm(w.att, m.out, w.y, n, E, E);
    k_bias_residual<<<dim3(grid), dim3(256), 0, st_>>>(w.x, w.y, p.out_b, cnt, E);
    k_layer_norm_half<<<dim3(static_cast<unsigned>(n)), dim3(kRowThreads), 0, st_>>>(w.x, p.ln2_w, p.ln2_b, w.h, E,
                                                                                     hp_.ln_eps);
    gemm(w.h, m.up, w.y, n, FF, E);
    const int64_t up_cnt = n * FF;
    k_bias_act_half<<<dim3(static_cast<unsigned>(std::min<int64_t>((up_cnt + 255) / 256, 8192))), dim3(256), 0, st_>>>(
        w.y, p.up_b, w.up, up_cnt, FF, Act::QuickGelu);
    gemm(w.up, m.down, w.y, n, E, FF);
    k_bias_residual<<<dim3(grid), dim3(256), 0, st_>>>(w.x, w.y, p.down_b, cnt, E);
}

void CudaTower::launch_attention(const Work& w, int heads) {
    const dim3 grid(static_cast<unsigned>(n_blocks_), static_cast<unsigned>(heads)), block(kAttnQueries);
    switch (hp_.head_dim) {
        case 16:
            k_vit_attention<16><<<grid, block, 0, st_>>>(w.qkv, w.att, w.blocks, heads);
            break;
        case 64:
            k_vit_attention<64><<<grid, block, 0, st_>>>(w.qkv, w.att, w.blocks, heads);
            break;
        case 80:
            k_vit_attention<80><<<grid, block, 0, st_>>>(w.qkv, w.att, w.blocks, heads);
            break;
        default:
            throw GpuFailed("the reader tower has no attention for head size " + std::to_string(hp_.head_dim));
    }
}

void CudaTower::merger(int64_t n, const Work& w) {
    const int E = hp_.n_embd, rows = static_cast<int>(n / (hp_.merge * hp_.merge)), wide = E * hp_.merge * hp_.merge;
    k_layer_norm_half<<<dim3(static_cast<unsigned>(n)), dim3(kRowThreads), 0, st_>>>(w.x, post_w_, post_b_, w.h, E,
                                                                                     hp_.ln_eps);
    // four consecutive patches of the merge order are one row of the merger input
    gemm(w.h, mm0_w_, w.y, rows, wide, wide);
    const int64_t hid = int64_t{rows} * wide;
    k_bias_act_half<<<dim3(static_cast<unsigned>(std::min<int64_t>((hid + 255) / 256, 8192))), dim3(256), 0, st_>>>(
        w.y, mm0_b_, w.att, hid, wide, Act::GeluErf);
    gemm(w.att, mm2_w_, w.y, rows, hp_.proj_dim, wide);
    const int64_t outn = int64_t{rows} * hp_.proj_dim;
    k_bias_out<<<dim3(static_cast<unsigned>(std::min<int64_t>((outn + 255) / 256, 8192))), dim3(256), 0, st_>>>(
        w.y, mm2_b_, w.out, outn, hp_.proj_dim);
}

std::vector<float> CudaTower::run_group(const std::vector<TowerImage>& images, const std::atomic<bool>* cancel) {
    const int E = hp_.n_embd, cols = 3 * hp_.patch * hp_.patch;
    int64_t n = 0;
    for (const TowerImage& im : images) n += int64_t{im.grid_h} * im.grid_w;
    if (n > limits_.max_patches) throw GpuFailed("more patches than the reader tower was planned for");
    std::vector<__half> patches(static_cast<size_t>(n * kpad_), __float2half(0.0f));
    std::vector<float> cos_t, sin_t;
    std::vector<AttnBlock> blocks;
    int64_t at = 0;
    for (const TowerImage& im : images) {
        const int64_t count = int64_t{im.grid_h} * im.grid_w;
        for (int64_t p = 0; p < count; ++p) {
            for (int c = 0; c < cols; ++c) {
                patches[static_cast<size_t>((at + p) * kpad_ + c)] =
                    __float2half(im.patches[static_cast<size_t>(p * cols + c)]);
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
    check(cudaMemcpyAsync(work_.patches, patches.data(), patches.size() * 2, cudaMemcpyHostToDevice, st_), "patches");
    check(cudaMemcpyAsync(work_.cos_t, cos_t.data(), cos_t.size() * 4, cudaMemcpyHostToDevice, st_), "rotary");
    check(cudaMemcpyAsync(work_.sin_t, sin_t.data(), sin_t.size() * 4, cudaMemcpyHostToDevice, st_), "rotary");
    check(cudaMemcpyAsync(work_.blocks, blocks.data(), blocks.size() * sizeof(AttnBlock), cudaMemcpyHostToDevice, st_),
          "blocks");
    gemm(work_.patches, patch_w_, work_.x, n, E, kpad_);
    for (size_t il = 0; il < vw_.layers.size(); ++il) {
        if (placement_ == GpuPlacement::Streamed) stage_layer(il);
        run_layer(il, n, work_);
        check(cudaStreamSynchronize(st_), "tower layer");  // a launch never runs longer than one layer
        check(cudaGetLastError(), "tower layer");
        if (cancel && cancel->load(std::memory_order_relaxed)) return {};
    }
    merger(n, work_);
    std::vector<float> out(static_cast<size_t>(n / (hp_.merge * hp_.merge)) * hp_.proj_dim);
    check(cudaMemcpyAsync(out.data(), work_.out, out.size() * 4, cudaMemcpyDeviceToHost, st_), "rows");
    check(cudaStreamSynchronize(st_), "rows");
    return out;
}

std::vector<float> CudaTower::encode(const std::vector<TowerImage>& images, const std::atomic<bool>* cancel) {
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
    return std::make_unique<CudaTower>(build, arena);
}

}  // namespace tona::cuda::reader

namespace tona::cuda {

mineru::GpuParts build_reader(const mineru::ReaderBuild& b) {
    mineru::GpuParts parts;
    if (b.placement == mineru::GpuPlacement::None) return parts;
    // Memory lent by the owner of the card holds the tower first, the text model after it
    mineru::GpuArena tower_arena = b.arena, text_arena = b.arena;
    if (b.arena.base) {
        const size_t tower = (static_cast<size_t>(reader::tower_bytes(b)) + 255) / 256 * 256;
        tower_arena.bytes = tower;
        text_arena.base = static_cast<uint8_t*>(b.arena.base) + tower;
        text_arena.bytes = b.arena.bytes > tower ? b.arena.bytes - tower : 0;
    }
    parts.tower = reader::make_tower(b, tower_arena);
    parts.text = reader::make_text(b, text_arena);
    return parts;
}

// The one range build_reader carves: the tower first, the text model after it, each rounded to 256 bytes
size_t reader_arena_bytes(const mineru::ReaderBuild& b) {
    return static_cast<size_t>((reader::tower_bytes(b) + 255) / 256 * 256 + reader::text_bytes(b));
}

// The card reads pages only when asked for (TONA_READER_GPU=1) until its memory comes from the engine (lent between
// passes); without it the reader stays on the CPU path
bool reader_probe(std::string& why) {
    if (!env::flag("TONA_READER_GPU")) {
        why = "TONA_READER_GPU is not set";
        return false;
    }
    return probe(why);
}

// Free memory of the card minus the reserve of the desktop; the reader never takes the last of it
int64_t reader_available() {
    size_t free_bytes = 0, total = 0;
    if (cudaMemGetInfo(&free_bytes, &total) != cudaSuccess) return 0;
    const backend::VramReserveConfig cfg =
        backend::VramReserveConfig::from_env(backend::priority(), static_cast<int64_t>(total));
    return static_cast<int64_t>(free_bytes) - cfg.floor_bytes;
}

}  // namespace tona::cuda
