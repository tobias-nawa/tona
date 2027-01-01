// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host-side numbers shared by Metal passes: the RoPE table, the buffer windows over the weight files, arena budgets,
// and chunk/tile sizing. Plain C++, tested without a GPU (tests/test_metal_host.cpp).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "gguf/gguf.h"
#include "models/rope_yarn.h"

namespace tona::metal {

// [cos 0..n_rot/2 | sin 0..n_rot/2] of position pos, with YaRN and its mscale, computed in double as ref.cpp rope()
inline std::vector<float> rope_table(int64_t n_rot, int64_t pos, float base) {
    const int64_t half = n_rot / 2;
    const tona::rope::YarnTable& yarn = tona::rope::yarn_active(base, (int)n_rot);
    std::vector<float> cs(n_rot);
    for (int64_t i = 0; i < half; i++) {
        const auto [c, s] = tona::rope::pair_cos_sin(yarn, n_rot, pos, base, i);
        cs[i] = (float)c;
        cs[half + i] = (float)s;
    }
    return cs;
}

// [cos 0..n_rot/2 | sin 0..n_rot/2] for interleaved M-RoPE (sections 11, 11, 10: pair i uses t, h, w by i % 3),
// matching CUDA (backends/cuda/kernels/mrope.h) and HIP (kernels/mega_dev.h rope_axis_pos).
inline std::vector<float> mrope_table(int64_t n_rot, int32_t t, int32_t h, int32_t w, float base) {
    const int64_t half = n_rot / 2;
    const int32_t axes[3] = {t, h, w};
    const tona::rope::YarnTable& yarn = tona::rope::yarn_active(base, (int)n_rot);
    std::vector<float> cs(n_rot);
    for (int64_t i = 0; i < half; i++) {
        const auto [c, s] = tona::rope::pair_cos_sin(yarn, n_rot, axes[i % 3], base, i);
        cs[i] = (float)c;
        cs[half + i] = (float)s;
    }
    return cs;
}

struct Window {
    const uint8_t* base;
    uint64_t bytes;
};

// Page-aligned windows over one file's tensors (sorted by address), each at most `limit` bytes and holding whole
// tensors: one buffer may not exceed maxBufferLength (20.1 GB on the M1 Max 32 GB, less than a 20.4 GB model;
// research/measurements/2026-11-11-mac-synth.md). Windows may overlap by part of a page. A tensor more than `max_gap`
// bytes after the window's end opens a new one: with the arena the routed experts between the tensors stay out of the
// buffers, which a command buffer would otherwise hold in its working set.
inline std::vector<Window> windows(const std::vector<const TensorInfo*>& ts, uint64_t limit, uint64_t page,
                                   uint64_t max_gap = UINT64_MAX) {
    std::vector<Window> out;
    for (const TensorInfo* t : ts) {
        const uint8_t* end = t->data + t->bytes;
        const bool adjacent = !out.empty() && (uintptr_t)t->data - (uintptr_t)out.back().base <=
                                                  out.back().bytes + std::min(max_gap, limit);
        if (adjacent && (uint64_t)(end - out.back().base) <= limit) {
            out.back().bytes = std::max<uint64_t>(out.back().bytes, (end - out.back().base + page - 1) / page * page);
            continue;
        }
        const uint8_t* base = (const uint8_t*)((uintptr_t)t->data / page * page);
        if ((uint64_t)(end - base) > limit)
            throw std::runtime_error("Metal: tensor " + t->name + " exceeds one buffer");
        out.push_back({base, (end - base + page - 1) / page * page});
    }
    return out;
}

// The memory at the arena's start (TONA_METAL_ARENA_GB=auto), in bytes
struct MemNow {
    uint64_t ram = 0;          // physical memory
    uint64_t taken = 0;        // wired, anonymous and compressed pages of all processes, ours included
    uint64_t mapped = 0;       // our weights outside the arena: file pages that must stay resident
    uint64_t keep = 0;         // left for the rest of the process, stashed prompts, the page cache and the user
    uint64_t working_set = 0;  // the GPU's recommended working set
    uint64_t gpu = 0;          // our buffers without the arena, mappings included
    uint64_t slack = 0;        // headroom in the working set
    uint64_t max_buffer = 0;   // the arena is one buffer
};

// The arena takes what neither other programs nor the rest of the engine hold: page cache counts as free (it is
// reclaimed first), anonymous memory of other programs does not (taking it means compressing it)
inline int64_t arena_auto_budget(const MemNow& m) {
    const auto left = [](uint64_t a, uint64_t b) { return a > b ? (int64_t)(a - b) : (int64_t)0; };
    return std::min(
        {left(m.ram, m.taken + m.mapped + m.keep), left(m.working_set, m.gpu + m.slack), (int64_t)m.max_buffer});
}

// Cap Kolibri sparse-attention score scratch to min(32 MiB, 2% of recommendedMaxWorkingSetSize), matching CUDA
// kScoreBufCap, so 256K-context runs cannot allocate 2 GiB for one scratch buffer.
inline uint32_t kolibri_score_batch(uint64_t max_ctx, uint32_t cap, uint64_t working_set) {
    constexpr uint64_t kScoreBufCap = 32ull << 20;
    const uint64_t limit = working_set > 0 ? std::min(kScoreBufCap, working_set / 50u) : kScoreBufCap;
    const uint64_t row_bytes = std::max<uint64_t>(1u, max_ctx) * 4u;
    return (uint32_t)std::clamp<uint64_t>(limit / row_bytes, 1u, std::max<uint32_t>(1u, cap));
}

// With the governor the start budget only sets where planning ends: the fill (backend::fill_step) and the governor's
// growth go on while free RAM stays above the reserve, so the arena is planned up to what the GPU's working set
// leaves. Its blocks (at most 32 MB each) lift the one-buffer limit
inline int64_t arena_ceiling(const MemNow& m) {
    return m.working_set > m.gpu + m.slack ? (int64_t)(m.working_set - m.gpu - m.slack) : 0;
}

// Continuous prefill chunk sizing from MTLDevice.recommendedMaxWorkingSetSize (~12 MiB per chunk token, aligned to 32,
// clamped to [256, cap_default]). Yields 2048 on >= 24 GiB working sets (M1 Max 26.8 GiB), ~896 on 16 GB Macs, and
// ~448 on 8 GB Macs, avoiding 0.9+ GB prefill scratch pressure on smaller unified-memory Macs.
// The largest FP16 copy of a weight matrix that a prefill GEMM dequantizes into one shared scratch (matmul.mm
// use_dequant_gemm; Q4K stays below 36 MB). The backend allocates it at the load, so no request allocates later.
inline constexpr uint64_t kDequantGemmLimitBytes = 80ull << 20;

inline int metal_prefill_chunk(uint64_t working_set, int cap_default = 2048) {
    const int hi = std::max(256, cap_default);
    if (working_set == 0) return hi;
    const uint64_t raw = (working_set / (12ull << 20)) / 32u * 32u;
    return (int)std::clamp<uint64_t>(raw, 256u, (uint64_t)hi);
}

// Select mvg2_ (MB=2) over mvg_ (MB=4) for grouped routed experts: avoids B=3..4 register spills in 8/16-lane Q6K and
// wide Q4K (k >= 1024), and halves register pressure for all types at b = 2 (slots <= 2 * n_used, max 2 slots/expert).
inline bool mvg_use_mb2(const std::string& kernel_type, uint32_t k, uint32_t slots, uint32_t n_used,
                        uint32_t mvg_split) {
    if (mvg_split == 1u || mvg_split == 2u) return true;
    if (kernel_type == "Q6K" || (kernel_type == "Q4K" && k >= 1024u)) return true;
    return slots <= 2u * std::max(1u, n_used);
}

// Compacted MoE prefill GEMM tile width: use GT=16 (gemmxg16) when average tokens/expert <= 24, else GT=64 (gemmxg).
inline uint32_t gemm_moe_split(uint32_t slots, uint32_t n_expert) {
    return slots <= 24u * std::max(1u, n_expert) ? 16u : 64u;
}

// Metal arena memory-pressure governor and purgeable pin blocks default on for desktop coexistence unless explicitly
// opted out (=0) or running under TONA_DETERMINISTIC=1.
inline bool metal_arena_govern_enabled(const char* env_val, bool deterministic) {
    if (env_val && *env_val) return std::strcmp(env_val, "0") != 0;
    return !deterministic;
}

inline bool metal_arena_purgeable_enabled(const char* env_val, bool govern) {
    if (!govern) return false;
    if (env_val && *env_val) return std::strcmp(env_val, "0") != 0;
    return true;
}

}  // namespace tona::metal
