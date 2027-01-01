// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// KV cache bytes per context position of every model Tona offers, on each GPU backend, and the number of conversations
// each backend runs for it: one table that the setup (installer/core/setup/kv_plan.cpp) and the tests of the backends
// read, so a change of a cache format is one edit here. Backend-free math; the int8 row is the one of models/kv_int8.h.
//
// A row is derived from the attention layout of the model (layers that keep a cache, KV heads, head size) and the
// element format of the backend, with the same formulas as the engine's buffers:
//   HIP     int8 with one f32 scale per 32 values: models/qwen35moe/buffers.cpp, qwen4exp/buffers.cpp,
//           nemotron_h/buffers.cpp and Ministral (ministral3/forward.hip); Inkling 4 bit for K and V
//           (runtime/inkling/decode.hip, models/inkling/kv_platform.h);
//           NVFP4 for Bienenelfe (kolibri1/buffers.cpp)
//   CUDA    int8 (TONA_KV_FORMAT=f16 selects F16): backends/cuda/plan.h SeqLayout::kv_row (Ornith, Coder, Qwen4),
//           nemotron_h/nh_plan.h, Inkling (ik_backend.cu) and Ministral (ministral3/forward.cu); the Ornith family
//           places the cache by backends/cuda/kv_plan.h (VRAM head, pinned RAM for the rest); NVFP4 for
//           Bienenelfe (kolibri1/plan.h)
//   Metal   int8 planes for Ornith and Bolt (backends/metal/kv_q8.h; the start format of models/kv_choice.h
//           ornith_family_rows, which the engine resolves too), F16 for Qwen4 and the Coder (qwen4exp/seq.mm; the
//           start format of int8_card_rows, which backends/metal/switches.h reads), so the plan and the engine cannot
//           differ; TONA_METAL_KV_FP16=0 is a diagnostic that brings f32 back); Qwen4 and the
//           Coder add the indexer pool of qwen4exp/seq.mm (one f32 row of idx_dim per block of idx_block positions and
//           layer) and their MTP layer the raw indexer key (idx_dim f32 per position); int4 for Inkling, int8 for
//           Ministral
// The layouts are the hyperparameters of the shipped files;
// engine/backends/cuda/tests/cache_rule/test_setup_plan_matrix.cpp derives each from them with the engine's own
// functions (is_attn, is_qsa, the visit list of the loop) and the Ornith CUDA row from compute_seq_layout. A cache
// format or placement that changes is one line in the block "formats and placements" below.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string_view>

#include "models/inkling/kv_platform.h"
#include "models/kv_choice.h"
#include "models/kv_int8.h"
#include "models/ministral3/kv_platform.h"

namespace tona::kvrows {

enum class Backend { Hip, Cuda, Metal };

// Where the cache of a conversation lives, which decides what limits the context
//   Ram     pinned host memory (HIP Ornith family: the hot head in VRAM is a few percent of the cache)
//   Vram    all cells in graphics memory next to the weights: the card limits the context
//   Split   a VRAM head and pinned RAM for the rest (as Ram for the context, see backends/hip/runtime/kv_place.h)
//   Unified one memory (Metal): the working set limits the context
enum class Placement { Ram, Vram, Split, Unified };

enum class Fmt { Int8, Int4, K8V4, F16, F32 };

constexpr int64_t row_bytes_f16(int n_kv, int head_dim) { return int64_t{n_kv} * 2 * head_dim * 2; }
constexpr int64_t row_bytes_f32(int n_kv, int head_dim) { return int64_t{n_kv} * 2 * head_dim * 4; }
// int8 values and one f32 scale per 32 of them, K and V: the row of the engine (models/kv_int8.h), one formula
constexpr int64_t row_bytes_int8(int n_kv, int head_dim) { return tona::kv8::row_bytes(n_kv, head_dim); }

// 4 bit for K and V with the same scales: the K4V4 row of the engine
constexpr int64_t row_bytes_int4(int n_kv, int head_dim) {
    return tona::kv8::row_bytes(n_kv, head_dim, tona::kv8::kInt4);
}

// K at 8 bit and V at 4 bit: the K8V4 row of the engine (Ministral on HIP)
constexpr int64_t row_bytes_k8v4(int n_kv, int head_dim) {
    return tona::kv8::row_bytes(n_kv, head_dim, tona::kv8::kK8V4);
}

constexpr int64_t row_bytes(Fmt f, int n_kv, int head_dim) {
    return f == Fmt::Int8   ? row_bytes_int8(n_kv, head_dim)
           : f == Fmt::Int4 ? row_bytes_int4(n_kv, head_dim)
           : f == Fmt::K8V4 ? row_bytes_k8v4(n_kv, head_dim)
           : f == Fmt::F16  ? row_bytes_f16(n_kv, head_dim)
                            : row_bytes_f32(n_kv, head_dim);
}

// Formats and placements, one line each (Hip, Cuda, Metal)
// The Ornith family: the start formats of its row of models/kv_choice.h, the same constants the engines read
// Inkling: the platform's default format of models/inkling/kv_platform.h (the line to change after a platform's proof)
constexpr Fmt fmt_of(tona::kv8::StateFormat f) {
    return f == tona::kv8::StateFormat::Int4   ? Fmt::Int4
           : f == tona::kv8::StateFormat::K8V4 ? Fmt::K8V4
           : f == tona::kv8::StateFormat::F16  ? Fmt::F16
                                               : Fmt::Int8;
}
inline constexpr tona::kv8::ModelFormats kFamilyFormats = tona::kv8::int8_card_rows("");
inline constexpr Fmt kOrnithFamilyHip = fmt_of(kFamilyFormats.start[tona::kv8::platform_index(tona::KvPlatform::Hip)]);
inline constexpr Fmt kOrnithFamilyCuda =
    fmt_of(kFamilyFormats.start[tona::kv8::platform_index(tona::KvPlatform::Cuda)]);
inline constexpr Fmt kOrnithFamilyMetal =
    fmt_of(kFamilyFormats.start[tona::kv8::platform_index(tona::KvPlatform::Metal)]);
// Ornith and Bolt on a Mac: their own row (models/kv_choice.h ornith_family_rows), int8 planes
inline constexpr Fmt kOrnithBoltMetal =
    fmt_of(tona::kv8::ornith_family_rows("").start[tona::kv8::platform_index(tona::KvPlatform::Metal)]);
inline constexpr Fmt kInklingHip = fmt_of(tona::inkling::kKvDefaultHip);
inline constexpr Fmt kInklingCuda = fmt_of(tona::inkling::kKvDefaultCuda);
inline constexpr Fmt kMinistralHip = fmt_of(tona::ministral3::kKvDefaultHip);
inline constexpr Fmt kMinistralCuda = fmt_of(tona::ministral3::kKvDefaultCuda);
inline constexpr Fmt kInklingMetal = fmt_of(tona::inkling::kKvDefaultMetal);
inline constexpr Fmt kMinistralMetal = fmt_of(tona::ministral3::kKvDefaultMetal);
// The CUDA Ornith family: a VRAM head and pinned RAM for the rest, like HIP (then the RAM limits the context)
inline constexpr int kOrnithFamilyCudaPlaceIsSplit = 1;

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
    // Bytes per position that live in graphics memory whatever `placement` says: the pooled indexer rows of Qwen4 and
    // the Coder (the engines allocate them in VRAM only, beside the split or RAM-backed cache). Counted against the
    // card and never against the RAM limit.
    int64_t vram_only_bytes = 0;
    // The same for the drafter, while one runs: its pool and, where the engine keeps the MTP layer's K and V whole in
    // graphics memory (CUDA: backends/cuda/models/qwen4exp/q4_mtp.cu, core/memory/kv_place.h "MTP layer stays whole"),
    // those too, so `drafter_bytes` then holds nothing and the RAM side does not count them
    int64_t drafter_vram_bytes = 0;
    // The engine keeps the first cells of every cache layer in graphics memory (core/memory/kv_place.h KvSplit, policy
    // kOrnithFamilyKvPolicy) and only the cells above that head in pinned RAM. HIP: qwen35moe and nemotron_h call
    // plan_kv_split; qwen4exp has no head (whole cache pinned above 0.4 GB). CUDA: backends/cuda/kv_plan.h.
    bool hot_head = false;
    // Conversations while a drafter runs, where that is fewer than `max_agents` (0: the same). Inkling on Metal shares
    // one DSpark state between slots, so the engine clamps TONA_SEQS to one with the drafter on
    // (backends/metal/models/inkling2/backend.mm seqs_from_env).
    int max_agents_drafter = 0;
};

constexpr BackendRow with_drafter_agents(BackendRow r, int n) {
    r.max_agents_drafter = n;
    return r;
}

struct Model {
    std::string_view id;
    Layout layout;
    BackendRow hip, cuda, metal;
};

constexpr int kMaxAgentsAll = 4;
constexpr double kInklingVramShare = 0.25;        // models/inkling/vram_plan.h plan_offload
constexpr double kOrnithFamilyVramShare = 0.135;  // core/memory/kv_place.h kOrnithFamilyKvPolicy once the split is in

// The indexer of Qwen4 and the Coder (qwen4exp): one f32 key of idx_dim values per position in the raw buffer of the
// MTP layer, and one pooled f32 row of idx_dim per block of idx_block positions in every attention layer
// (backends/metal/models/qwen4exp/seq.mm alloc_qsa_bufs; models/qwen4exp/qwen4exp.cpp checks idx_dim == 128, the block
// size comes from the file and is 4 in the shipped ones)
struct Indexer {
    int dim;
    int block;
};
constexpr Indexer kQsaIndexer{128, 4};
constexpr Indexer kNoIndexer{0, 1};
constexpr int64_t indexer_pool_bytes(const Indexer& x) { return int64_t{x.dim} * 4 / x.block; }
constexpr int64_t indexer_raw_bytes(const Indexer& x) { return int64_t{x.dim} * 4; }
// Pool bytes of one layer for max_ctx positions: one row per full block plus the one in progress. The CUDA planner
// (backends/cuda/models/qwen4exp/q4_plan.h idx_pool_bytes) and the setup both take their pool size from here.
constexpr int64_t indexer_pool_total(int64_t max_ctx, int block, int dim) {
    return (std::max<int64_t>(1, max_ctx) / std::max(1, block) + 1) * dim * 4;
}
// Per position over the layers that carry a pool: every cache layer (the MTP layer's own pool is the drafter's)
constexpr int64_t indexer_vram_only(const Layout& l, const Indexer& x) { return l.layers * indexer_pool_bytes(x); }

constexpr Layout kCoderLayout{12, 2, 256};
constexpr Layout kOrnithLayout{10, 2, 256};  // Qwen4 has the same attention layers
constexpr Layout kBoltLayout{8, 2, 128};
constexpr Layout kInklingLayout{8, 8, 128};  // 4 global layers, two of them in the loop of 3 visits: 8 visits
constexpr Layout kMinistralLayout{40, 8, 128};
// 4 owning sparse layers with 4 KV heads; NVFP4 takes 72 bytes per head and layer for K and V each (576 per layer)
constexpr Layout kBienenelfeLayout{4, 4, 128};

constexpr int64_t row_of(const Layout& l, Fmt f) { return l.layers * row_bytes(f, l.n_kv, l.head_dim); }
// One layer of the family's layout: the MTP head
constexpr int64_t layer_of(const Layout& l, Fmt f) { return row_bytes(f, l.n_kv, l.head_dim); }

// The Ornith family keeps the cache in pinned RAM with a hot head in VRAM on HIP and, when the whole cache does not fit
// the card, on CUDA
// `mtp_whole`: the MTP layer's K and V stay whole in VRAM (qwen35moe: plan_kv_split puts the MTP layer first in the
// budget, in RAM only when the budget cannot hold it); otherwise they follow the main cache into RAM (qwen4exp:
// kv_host_ above 0.4 GB)
constexpr BackendRow hip_ram(const Layout& l, bool mtp, const Indexer& x = kNoIndexer, bool mtp_whole = false,
                             bool head = false) {
    const int64_t mtp_kv = mtp ? layer_of(l, kOrnithFamilyHip) : 0;
    return {row_of(l, kOrnithFamilyHip),
            mtp_whole ? 0 : mtp_kv,
            Placement::Ram,
            0.0,
            false,
            kMaxAgentsAll,
            indexer_vram_only(l, x),
            (mtp_whole ? mtp_kv : 0) + (mtp ? indexer_pool_bytes(x) : 0),
            head};
}
constexpr BackendRow cuda_family(const Layout& l, bool mtp, int agents = kMaxAgentsAll, const Indexer& x = kNoIndexer) {
    const bool split = kOrnithFamilyCudaPlaceIsSplit != 0;
    return {row_of(l, kOrnithFamilyCuda),
            // the MTP cache (the trunk's format, KvShape::mtp_row) is whole in VRAM: with the split it is
            // drafter_vram_bytes, else it is the cache the rows count against the card
            !split && mtp ? layer_of(l, kOrnithFamilyCuda) : 0, split ? Placement::Split : Placement::Vram,
            split ? 0.0 : kOrnithFamilyVramShare, false, agents, indexer_vram_only(l, x),
            mtp ? (split ? layer_of(l, kOrnithFamilyCuda) : 0) + indexer_pool_bytes(x) : 0, split};
}
// Metal: Qwen4 and the Coder keep the pooled indexer rows next to every cache layer, and their MTP layer the raw key
// too (qwen4exp/seq.mm: "raw only for the MTP head's layers"); the cache format is the start format of the family row
// too (qwen4exp/seq.mm: "raw only for the MTP head's layers"); `f` is the start format of the model's row
constexpr BackendRow metal_family(const Layout& l, const Indexer& x, bool mtp, Fmt f = kOrnithFamilyMetal) {
    return {row_of(l, f) + int64_t{l.layers} * indexer_pool_bytes(x),
            mtp ? layer_of(l, f) + indexer_pool_bytes(x) + indexer_raw_bytes(x) : 0,
            Placement::Unified,
            0.0,
            false,
            kMaxAgentsAll};
}
// Rows that the engine plans itself (Inkling: models/inkling/vram_plan.h and the CUDA counterpart, Ministral: all that
// is left after the weights); `share` is the planner's cap for the cache
constexpr BackendRow engine_vram(const Layout& l, Fmt f, int64_t drafter, double share, bool after_base,
                                 int agents = 1) {
    return {row_of(l, f), drafter, Placement::Vram, share, after_base, agents};
}
constexpr BackendRow unified(const Layout& l, Fmt f, int64_t drafter) {
    return {row_of(l, f), drafter, Placement::Unified, 0.0, false, kMaxAgentsAll};
}
// Bienenelfe: NVFP4 on every backend
constexpr BackendRow nvfp4(Placement p) { return {int64_t{4} * 576, 0, p, 0.0, false, kMaxAgentsAll}; }

// DSpark: one global layer of 8 KV heads in FP16 (backends/hip/runtime/inkling/dspark.hip)
constexpr int64_t kInklingDrafterRow = row_bytes_f16(8, 128);

// Bolt: the LiLiCorr drafter keeps a fixed ring (window 1,024), nothing that grows with the context. With a drafter the
// HIP Mega runtime runs one sequence (runtime/mega_build_slots.cpp: "if (drafter_) n_seqs_ = 1") and CUDA the same
// (nemotron_h/nh_backend.cu), so HIP and CUDA say one; the Metal backend takes TONA_SEQS as given. Inkling and
// Ministral: two on HIP (regions of one cache, kv_regions.h), one on CUDA; the Metal engine of Inkling clamps to one
// only while a drafter runs (inkling2/backend.mm seqs_from_env), so the table keeps the engine's maximum there.
inline constexpr Model kModels[] = {
    {"coder-iq1_m", kCoderLayout, hip_ram(kCoderLayout, true, kQsaIndexer),
     cuda_family(kCoderLayout, true, kMaxAgentsAll, kQsaIndexer), metal_family(kCoderLayout, kQsaIndexer, true)},
    {"ornith-1.5-35b-a3b", kOrnithLayout, hip_ram(kOrnithLayout, true, kNoIndexer, true, true),
     cuda_family(kOrnithLayout, true), metal_family(kOrnithLayout, kNoIndexer, true, kOrnithBoltMetal)},
    {"qwen4-35b-a3b", kOrnithLayout, hip_ram(kOrnithLayout, true, kQsaIndexer),
     cuda_family(kOrnithLayout, true, kMaxAgentsAll, kQsaIndexer), metal_family(kOrnithLayout, kQsaIndexer, true)},
    {"nemotron-bolt-74b-a9b-24gb",
     kBoltLayout,
     {row_of(kBoltLayout, kOrnithFamilyHip), 0, Placement::Ram, 0.0, false, 1, 0, 0, true},
     cuda_family(kBoltLayout, false, 1),
     metal_family(kBoltLayout, kNoIndexer, false, kOrnithBoltMetal)},
    {"inkling-2-mini-iq3_s", kInklingLayout,
     engine_vram(kInklingLayout, kInklingHip, kInklingDrafterRow, kInklingVramShare, true, 2),
     engine_vram(kInklingLayout, kInklingCuda, kInklingDrafterRow, kInklingVramShare, true),
     with_drafter_agents(unified(kInklingLayout, kInklingMetal, kInklingDrafterRow), 1)},
    {"ministral-3-14b", kMinistralLayout, engine_vram(kMinistralLayout, kMinistralHip, 0, 0.0, true, 2),
     engine_vram(kMinistralLayout, kMinistralCuda, 0, 0.0, true), unified(kMinistralLayout, kMinistralMetal, 0)},
    {"bienenelfe-1.1-iq2_xs", kBienenelfeLayout, nvfp4(Placement::Vram), nvfp4(Placement::Vram),
     nvfp4(Placement::Unified)},
    {"bienenelfe-1.1-q4_k_m", kBienenelfeLayout, nvfp4(Placement::Vram), nvfp4(Placement::Vram),
     nvfp4(Placement::Unified)},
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

// Conversations the backend of a model runs at once, with or without a drafter. The installer offers exactly this many
// agents, and a backend that has one slot says so with a static_assert on it, so a table row cannot promise slots the
// engine does not have.
constexpr int engine_slots(std::string_view id, Backend b, bool drafter = false) {
    const BackendRow& r = row_for(model_of(id), b);
    return drafter && r.max_agents_drafter > 0 ? r.max_agents_drafter : r.max_agents;
}

// Two conversations in regions of one cache (kv_regions.h): the second takes rows of the same cache, so a setup charges
// one copy of the cache however many agents it offers. Metal does not use KvRegions.
constexpr bool one_cache_for_all(std::string_view id, Backend b) {
    return b != Backend::Metal && (id == "ministral-3-14b" || id == "inkling-2-mini-iq3_s") && engine_slots(id, b) > 1;
}

}  // namespace tona::kvrows
