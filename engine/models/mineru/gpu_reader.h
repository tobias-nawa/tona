// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The GPU path of the page reader, shared by all backends: what a backend has to provide (a vision tower and a text
// model that run batched on the device), how much memory they need, where the weights sit, and the engine that
// composes them with the CPU path. A backend implements GpuTower and GpuText with its own kernels only; shapes,
// byte counts, rotary tables and the merged patch weights come from here, so every backend computes the same thing.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "models/mineru/engine.h"
#include "models/mineru/hparams.h"
#include "models/mineru/image_prep.h"

namespace tona::mineru {

// A failure of the GPU path (allocation, launch, device lost). The loop catches it, drops the GPU parts and reads the
// request again on the CPU path, so a page is never lost to a GPU problem.
struct GpuFailed : std::runtime_error {
    explicit GpuFailed(const std::string& what) : std::runtime_error(what) {}
};

enum class GpuPlacement {
    Resident,  // all tower weights in device memory between two images
    Streamed,  // one layer at a time from host memory into a staging buffer
    None,      // no room: the CPU path
};

// Sizes the plan derives from the model files, never constants of one card
struct ReaderLimits {
    int max_patches = 0;  // the largest image the preprocessing makes (kMaxPixels / patch^2)
    int max_seqs = 16;    // sequences of one batched run
    int max_rows = 0;     // rows of one text pass: half the context
    int kv_tokens = 0;    // positions of the shared cache: two full contexts
};
ReaderLimits reader_limits(const TextHparams& text, const VisionHparams& vision);

// Device bytes of the reader, by part. Weights are the stored tensors (F16 tower, Q8_0 text); the tower of the F16 file
// is used as stored. Work areas are activations, per image of max_patches patches and per pass of max_rows rows.
struct ReaderBytes {
    int64_t tower_weights = 0;  // all layers
    int64_t tower_fixed = 0;    // the patch embedding and the merger, on the card in both placements
    int64_t tower_layer = 0;    // the largest layer: the staging buffer of the streamed placement
    int64_t tower_params = 0;   // biases and norms (F32), always on the card
    int64_t tower_work = 0;
    int64_t text_weights = 0;
    int64_t text_kv = 0;
    int64_t text_work = 0;

    int64_t resident() const {
        return tower_weights + tower_fixed + tower_params + tower_work + text_weights + text_kv + text_work;
    }
    int64_t streamed() const {
        return 2 * tower_layer + tower_fixed + tower_params + tower_work + text_weights + text_kv + text_work;
    }
};
ReaderBytes reader_bytes(const TextHparams& text, const TextWeights& tw, const VisionHparams& vision,
                         const VisionWeights& vw, const ReaderLimits& limits);

// The placement for `available` bytes: resident when everything fits, streamed when the layer buffers do, else None.
GpuPlacement choose_placement(const ReaderBytes& need, int64_t available);

// Device memory the reader may use. A backend that allocates for itself gets base == nullptr; memory lent by the engine
// that owns the card is a range the reader carves its buffers from and gives back untouched.
// Positions one row of the text model may see on the card: k_text_attention keeps one F32 score per position in the
// local memory of the work group (64 KB on RDNA, 48 KB of it for the scores), the rest holds its fixed arrays
constexpr int kTextMaxVisible = 48 * 1024 / 4;

struct GpuArena {
    void* base = nullptr;
    size_t bytes = 0;
};

// Patch rows of one image as the tower takes them: still images repeat their frame, so the two temporal kernels act on
// the same pixels and are added once at load (merged_patch_weights); the input is the first frame, [n, 3 * patch^2].
std::vector<float> first_frame_patches(const PreparedImage& img, const VisionHparams& hp);
// patch_embd[0] + patch_embd[1] as [n_embd, 3 * patch^2] floats
std::vector<float> merged_patch_weights(const VisionWeights& w, const VisionHparams& hp);
// cos and sin of the rotary angles of an image, [n, head_dim / 2] each, evaluated as the oracle does
struct RotaryTables {
    std::vector<float> cos, sin;
};
RotaryTables vision_rotary_tables(int grid_h, int grid_w, const VisionHparams& hp);

// One image of a tower call
struct TowerImage {
    int grid_h = 0, grid_w = 0;
    std::vector<float> patches;  // first_frame_patches
};

class GpuTower {
public:
    virtual ~GpuTower() = default;
    // Rows for the language model of all images in order, [sum of n / merge^2, proj_dim]; empty when `cancel` stopped
    // it. The attention of an image never sees the patches of another. Throws GpuFailed.
    virtual std::vector<float> encode(const std::vector<TowerImage>& images, const std::atomic<bool>* cancel) = 0;
    // A second flag that stops encode() between two layers like `cancel` (a chat that wants the card); the pointer
    // stays valid for the following encode() calls. Null clears it. A tower without it just runs to its end.
    virtual void set_yield(const std::atomic<bool>* /*yield*/) {}
};

class GpuText {
public:
    virtual ~GpuText() = default;
    virtual int max_seqs() const = 0;
    virtual size_t n_vocab() const = 0;
    virtual void reset(int n_seqs) = 0;
    // As Engine::forward_seqs; throws KvFull when the shared cache has no room for the rows, GpuFailed otherwise
    virtual std::vector<const float*> forward(const std::vector<SeqChunk>& chunks) = 0;
};

struct GpuParts {
    std::unique_ptr<GpuTower> tower;  // null: the tower stays on the CPU
    std::unique_ptr<GpuText> text;    // null: the text model stays on the CPU
};

// What a backend gets to build its parts
struct ReaderBuild {
    const TextHparams* text = nullptr;
    const TextWeights* text_weights = nullptr;
    const VisionHparams* vision = nullptr;
    const VisionWeights* vision_weights = nullptr;
    ReaderLimits limits;
    GpuPlacement placement = GpuPlacement::None;
    GpuArena arena;
};

// What the owner of the card offers a loading reader: how many bytes it may use, the range when the memory is lent, and
// the backend's builder. Model::load takes the placement from `available`; a builder that throws leaves the CPU path.
struct GpuOffer {
    int64_t available = 0;
    GpuArena arena;
    std::function<GpuParts(const ReaderBuild&)> build;
    std::function<size_t(const ReaderBuild&)> bytes;  // the arena the builder needs for the placement of the build
    std::shared_ptr<class GpuHost> host;  // set: the memory is lent per use (gpu_host.h) and `arena` is not used
};

// The CPU engine for everything the parts do not take (embedding rows always), the parts for the rest.
std::unique_ptr<Engine> make_gpu_engine(std::unique_ptr<Engine> cpu, GpuParts parts, const VisionHparams& vision);

}  // namespace tona::mineru
