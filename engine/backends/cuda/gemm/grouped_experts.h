// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The experts of a batched MoE prefill as grouped tensor-core GEMMs (kernels/ik_expert_gemm.h): the tokens of each
// expert in tiles of 32 or 64, all tiles of a matrix kind in one launch. One class for the three prefill engines; the
// same kernels run for experts in VRAM slots and for staged (streamed) ones, so a result does not depend on residency.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <utility>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/gemm/moe_tc_weights.h"
#include "backends/cuda/kernels/ik_expert_gemm.h"

namespace tona::cuda {

bool ikx_launch_silu(uint32_t type, int bm, const IkxArgs& a, int n_tasks, cudaStream_t st);
bool ikx_launch_silu_only(uint32_t type, int bm, const IkxArgs& a, int n_tasks, cudaStream_t st);
bool ikx_launch_mul_act(uint32_t type, int bm, const IkxArgs& a, int n_tasks, cudaStream_t st);
bool ikx_launch_relu2(uint32_t type, int bm, const IkxArgs& a, int n_tasks, cudaStream_t st);
bool ikx_launch_scatter(uint32_t type, int bm, const IkxArgs& a, int n_tasks, cudaStream_t st);

// The weights of one layer's experts: expert slot s at ptr + s * eb. gate == nullptr: one up matrix, relu^2
// (Nemotron-H). Optional row_u/eb_u/type_u describe `up` when gate and up use different quant types or strides.
struct GxWeights {
    const uint8_t *gate, *up, *down;
    int64_t row_gu, eb_gu, row_d, eb_d;
    uint32_t type_gu, type_d;
    int64_t row_u = 0, eb_u = 0;
    uint32_t type_u = 0;
};

inline bool gx_mixed_up(const GxWeights& w) {
    if (!w.gate || (w.row_u <= 0 && w.eb_u <= 0 && !w.type_u)) return false;
    return w.type_u != w.type_gu || (w.row_u > 0 && w.row_u != w.row_gu) || (w.eb_u > 0 && w.eb_u != w.eb_gu);
}

// d_in: width of the activations (and of the gate and up inputs), eff: expert width, d_out: width of the output
struct GxShape {
    int d_in, eff, d_out;
};

struct GxCall {
    GxWeights w;
    GxShape shape;
    const __half* x16;       // [token][d_in]
    const int32_t* all_idx;  // device: token of each entry of the flat list (experts one after the other)
    const float* all_w;      // device: router weight of each entry
    int64_t* moe_acc;        // [token][d_out], fixed point
    const std::vector<std::pair<int, int>>* experts;  // (expert, slot of its weights)
    const std::vector<int>* counts;                   // entries of each expert (index: expert)
    const std::vector<int>* offsets;                  // first entry of each expert in the flat list
    int bm = 0;                                       // tokens per tile (32 or 64); 0: by the entries per expert
};

// Gate and up must agree in type, row and expert stride (they share one tile); false otherwise
inline bool gx_from_tc(const TcWeights& t, GxWeights& out) {
    if (t.type_g != t.type_u || t.row_g != t.row_u || t.eb_g != t.eb_u) return false;
    out = {t.gate, t.up, t.down, t.row_g, t.eb_g, t.row_d, t.eb_d, t.type_g, t.type_d};
    return true;
}

// Entries per expert and the first entry of each in the flat list, from the buckets of a layer
template <class Bucket>
void gx_counts(const std::vector<Bucket>& buckets, std::vector<int>& counts, std::vector<int>& offsets) {
    counts.resize(buckets.size());
    offsets.resize(buckets.size());
    for (size_t e = 0; e < buckets.size(); ++e) {
        counts[e] = static_cast<int>(buckets[e].toks.size());
        offsets[e] = buckets[e].offset;
    }
}

class GroupedExperts {
public:
    // max_entries: most entries of a pass (tokens * experts per token), max_eff: widest expert
    // `scratch`: workspace of the engine that is free during the expert phase (the F32 buffers of the per-expert path)
    // for the activations; nullptr or too small: an own allocation
    void init(size_t max_entries, size_t max_eff, size_t n_expert, void* scratch = nullptr, size_t scratch_bytes = 0);
    bool ready() const { return act_.bytes() > 0; }
    // Before init(): the task lists are read by the kernels from mapped host memory (no copy engine use)
    void set_mapped(bool on) { mapped_ = on; }
    static bool supported(const GxWeights& w, const GxShape& s);
    // False: not taken (types, shapes or capacity); the caller keeps its other path
    bool run(const GxCall& c, cudaStream_t st);

private:
    bool build_tasks(const GxCall& c, int bm, IkGemmTask* tasks, size_t& n) const;
    static constexpr int kRegions = 8;
    DevBuf act_, tasks_dev_;
    PinnedBuf tasks_host_;
    cudaEvent_t ev_[kRegions] = {};
    size_t tasks_cap_ = 0;
    int next_region_ = 0;
    bool mapped_ = false;

public:
    GroupedExperts() = default;
    ~GroupedExperts();
    GroupedExperts(const GroupedExperts&) = delete;
    GroupedExperts& operator=(const GroupedExperts&) = delete;
};

}  // namespace tona::cuda
