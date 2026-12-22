// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// KV cache bytes per context position of every model Tona offers, on each GPU backend, and the number of conversations
// each backend runs for it: one table that the setup (installer/core/setup/kv_plan.cpp) and the tests of the backends
// read, so a change of a cache format is one edit here. Backend-free math, no includes beyond the standard library.
//
// A row is derived from the attention layout of the model (layers that keep a cache, KV heads, head size) and the
// element format of the backend, with the same formulas as the engine's buffers:
//   HIP     int8 with one f32 scale per 32 values: models/qwen35moe/buffers.cpp, qwen4exp/buffers.cpp,
//           nemotron_h/buffers.cpp; FP16 for Inkling (runtime/inkling/decode.hip) and Ministral (ministral3/forward.h);
//           NVFP4 for Bienenelfe (kolibri1/buffers.cpp)
//   CUDA    F16: backends/cuda/plan.h SeqLayout::kv_row (Ornith, Coder, Qwen4), nemotron_h/nh_plan.h, ik_backend.cu,
//           ministral3/forward.cu, kolibri1/plan.h
//   Metal   f32 (FP16 only with TONA_METAL_KV_FP16=1): qwen35moe/runner.mm, qwen4exp/seq.mm (plus the raw indexer key),
//           nemotron_h/pass.h
// The layouts are the GGUF headers of the shipped files. A cache format of a model that changes (int8 for Inkling and
// Ministral, the KV split of Ornith, Bolt and the Coder on CUDA) is one row or one placement here.
#pragma once

#include <cstdint>
#include <string_view>

namespace tona::kvrows {

enum class Backend { Hip, Cuda, Metal };

// Where the cache of a conversation lives, which decides what limits the context
//   Ram     pinned host memory (HIP Ornith family: the hot head in VRAM is a few percent of the cache)
//   Vram    all cells in graphics memory next to the weights: the card limits the context
//   Split   a VRAM head and pinned RAM for the rest (as Ram for the context, see backends/hip/runtime/kv_place.h)
//   Unified one memory (Metal): the working set limits the context
enum class Placement { Ram, Vram, Split, Unified };

constexpr int64_t row_bytes_f16(int n_kv, int head_dim) { return int64_t{n_kv} * 2 * head_dim * 2; }
constexpr int64_t row_bytes_f32(int n_kv, int head_dim) { return int64_t{n_kv} * 2 * head_dim * 4; }
// int8 values and one f32 scale per 32 of them, K and V
constexpr int64_t row_bytes_int8(int n_kv, int head_dim) {
    return int64_t{n_kv} * 2 * head_dim + int64_t{n_kv} * 2 * (head_dim / 32) * 4;
}

struct Layout {
    int layers;  // attention layers that keep a cache (Inkling: global visits of the looped stack, Ministral: all)
    int n_kv;
    int head_dim;
};

struct BackendRow {
    int64_t pos_bytes;      // KV bytes per context position, all layers of the main model
    int64_t drafter_bytes;  // the drafter's cache per position when it has one that grows with the context
    Placement placement;
    // The share of the graphics memory the cache may take when `placement` is Vram, so the experts keep the rest
    // (the planners of the engine: models/inkling/vram_plan.h offload branch 25 % of what is left after the dense
    // weights; backends/hip/runtime/kv_place.h kOrnithFamilyKv 13.5 % of the free memory); 0: no share, the
    // engine's rule is "all that is left" (Ministral)
    double vram_share;
    bool share_after_base;  // the share applies to the memory after the dense weights, else to all of it
    int max_agents;         // conversations the backend runs at once for this model
};

struct Model {
    std::string_view id;
    Layout layout;
    BackendRow hip, cuda, metal;
};

constexpr int kMaxAgentsAll = 4;
// Inkling's cache rows at the decision of #1636: FP16 K and V of 8 global visits (8 x 8 heads x 128 x 2 x 2)
constexpr int64_t kInklingRow = int64_t{8} * row_bytes_f16(8, 128);
// DSpark: one global layer of 8 KV heads in FP16 (backends/hip/runtime/inkling/dspark.hip)
constexpr int64_t kInklingDrafterRow = row_bytes_f16(8, 128);
constexpr double kInklingVramShare = 0.25;  // models/inkling/vram_plan.h plan_offload
constexpr double kOrnithFamilyVramShare = 0.135;

// The Ornith family on HIP keeps the cache in pinned RAM (a hot head in VRAM); on CUDA it is VRAM only until the KV
// split of the CUDA backend lands: then the placement of those rows is Split. The MTP head adds one layer of the same
// row.
constexpr BackendRow hip_ram(int64_t row, int64_t mtp) { return {row, mtp, Placement::Ram, 0.0, false, kMaxAgentsAll}; }
constexpr BackendRow cuda_vram(int64_t row, int64_t mtp, int agents = kMaxAgentsAll) {
    return {row, mtp, Placement::Vram, kOrnithFamilyVramShare, false, agents};
}
constexpr BackendRow metal_unified(int64_t row, int64_t mtp, int agents = kMaxAgentsAll) {
    return {row, mtp, Placement::Unified, 0.0, false, agents};
}

constexpr Layout kCoderLayout{12, 2, 256};
constexpr Layout kOrnithLayout{10, 2, 256};  // Qwen4 has the same attention layers
constexpr Layout kBoltLayout{8, 2, 128};
constexpr Layout kInklingLayout{8, 8, 128};
constexpr Layout kMinistralLayout{40, 8, 128};
// 4 owning sparse layers with 4 KV heads; NVFP4 takes 72 bytes per head and layer for K and V each (576 per layer)
constexpr Layout kBienenelfeLayout{4, 4, 128};

constexpr int64_t row_of(const Layout& l, int64_t (*per_layer)(int, int)) {
    return l.layers * per_layer(l.n_kv, l.head_dim);
}
// Rows in bytes per position. The CUDA rows of the Ornith family are 1.78 times the HIP rows (F16 against int8); the
// MTP layer is one more layer of the family's layout. Metal: Qwen4 and the Coder add the raw f32 indexer key (512 bytes
// per layer, seq.mm), the MTP layer there is the same (the Ornith one is assumed equal: not read to the line).
inline constexpr Model kModels[] = {
    {"coder-iq1_m", kCoderLayout, hip_ram(row_of(kCoderLayout, row_bytes_int8), row_bytes_int8(2, 256)),
     cuda_vram(row_of(kCoderLayout, row_bytes_f16), row_bytes_f16(2, 256)),
     metal_unified(row_of(kCoderLayout, row_bytes_f32) + 12 * 512, row_bytes_f32(2, 256) + 512)},
    {"ornith-1.5-35b-a3b", kOrnithLayout, hip_ram(row_of(kOrnithLayout, row_bytes_int8), row_bytes_int8(2, 256)),
     cuda_vram(row_of(kOrnithLayout, row_bytes_f16), row_bytes_f16(2, 256)),
     metal_unified(row_of(kOrnithLayout, row_bytes_f32), row_bytes_f32(2, 256))},
    {"qwen4-35b-a3b", kOrnithLayout, hip_ram(row_of(kOrnithLayout, row_bytes_int8), row_bytes_int8(2, 256)),
     cuda_vram(row_of(kOrnithLayout, row_bytes_f16), row_bytes_f16(2, 256)),
     metal_unified(row_of(kOrnithLayout, row_bytes_f32) + 10 * 512, row_bytes_f32(2, 256) + 512)},
    // Bolt: the LiLiCorr drafter keeps a fixed ring (window 1,024), nothing that grows with the context
    {"nemotron-bolt-74b-a9b-24gb", kBoltLayout, hip_ram(row_of(kBoltLayout, row_bytes_int8), 0),
     cuda_vram(row_of(kBoltLayout, row_bytes_f16), 0), metal_unified(row_of(kBoltLayout, row_bytes_f32), 0)},
    // Inkling: one conversation on HIP and CUDA (backend.h, ik_backend.cu). The Metal engine clamps to one only while a
    // drafter runs (inkling2/backend.mm seqs_from_env), so the table keeps the engine's maximum there.
    {"inkling-2-mini-iq3_s",
     kInklingLayout,
     {kInklingRow, kInklingDrafterRow, Placement::Vram, kInklingVramShare, true, 1},
     {kInklingRow, kInklingDrafterRow, Placement::Vram, kInklingVramShare, true, 1},
     {kInklingRow, kInklingDrafterRow, Placement::Unified, 0.0, false, kMaxAgentsAll}},
    // Ministral 3: dense, the whole cache next to the weights; one conversation on HIP and CUDA
    {"ministral-3-14b",
     kMinistralLayout,
     {row_of(kMinistralLayout, row_bytes_f16), 0, Placement::Vram, 0.0, true, 1},
     {row_of(kMinistralLayout, row_bytes_f16), 0, Placement::Vram, 0.0, true, 1},
     {row_of(kMinistralLayout, row_bytes_f16), 0, Placement::Unified, 0.0, false, kMaxAgentsAll}},
    {"bienenelfe-1.1-iq2_xs",
     kBienenelfeLayout,
     {2304, 0, Placement::Vram, 0.0, false, kMaxAgentsAll},
     {2304, 0, Placement::Vram, 0.0, false, kMaxAgentsAll},
     {2304, 0, Placement::Unified, 0.0, false, kMaxAgentsAll}},
    {"bienenelfe-1.1-q4_k_m",
     kBienenelfeLayout,
     {2304, 0, Placement::Vram, 0.0, false, kMaxAgentsAll},
     {2304, 0, Placement::Vram, 0.0, false, kMaxAgentsAll},
     {2304, 0, Placement::Unified, 0.0, false, kMaxAgentsAll}},
};

// The row of a model on a backend; the Coder's for an id without one (as the installer's memory table)
constexpr const Model& model_of(std::string_view id) {
    for (const Model& m : kModels)
        if (m.id == id) return m;
    return kModels[0];
}

constexpr const BackendRow& row_for(const Model& m, Backend b) {
    return b == Backend::Hip ? m.hip : b == Backend::Cuda ? m.cuda : m.metal;
}

}  // namespace tona::kvrows
