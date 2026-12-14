// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Kolibri 1.1 prefill sequence and GPU kernel launchers (models/kolibri1/prefill_layer.cpp, prefill_kernels.hip).
#pragma once

#include <any>
#include <cstdint>
#include <memory>
#include <vector>

#include "backends/hip/kernels/prefill_run.h"
#include "backends/hip/models/kolibri1/pool_mask_table.h"

namespace tona::gpu {

struct Kolibri1PfRes {
    std::vector<const float*> norm_attn, post_attn, norm_ffn, post_ffn;
    const float* head_norm = nullptr;
    std::vector<_Float16*> ring;
    std::vector<uint8_t*> blk_sum;
    std::vector<float*> raw_k0;
    std::vector<PfW> dense_gate, dense_up, dense_down;
    std::vector<const float*> router_bias;
    std::vector<std::vector<float>> router_bias_host;
    // Persistent per-slot Stage-1 block pool masks outside the per-step phase arena (lazily allocated above 16K ctx)
    SlotPoolMaskTable pool_masks;

    uint8_t* ensure_pool_mask(int slot, size_t bytes, hipStream_t st);
    static Kolibri1PfRes& reset(std::any& store, size_t n_layer);
    static Kolibri1PfRes& mut(std::any& store) { return std::any_cast<Kolibri1PfRes&>(store); }
    static const Kolibri1PfRes& of(const std::any& store) { return std::any_cast<const Kolibri1PfRes&>(store); }
};

struct KolibriSandwichPfArgs {
    float* R;
    const float* y;       // nullable
    const float* w_post;  // nullable
    const float* w_next;  // nullable
    _Float16* out16;      // nullable when w_next == nullptr
    int d;
    float eps;
};

struct KolibriSlidingPfArgs {
    float *q, *k;
    const float *v, *q_norm, *k_norm;
    _Float16* ring;
    _Float16* o16;
    int64_t pos0;
    int n, nh, nkv, win, rcap;
    float eps, rope_base;
};

struct KolibriSparsePfArgs {
    float *q, *k;
    const float *v, *q_norm, *k_norm;
    uint8_t* kv;
    uint8_t* blk_sum;
    float* raw_k0;
    uint8_t* sel_mask;   // per-token key selection mask [n][max_ctx] in the phase arena
    uint8_t* pool_mask;  // persistent Stage-1 block mask [n][max_blk] (nullable when pos0 + n <= pblks * pblk)
    float* scores;
    _Float16* o16;
    int64_t pos0;
    int n, nh, nkv, owns_kv, is_pool, topk, pblk, pblks, max_blk, max_ctx;
    float eps;
};

struct KolibriRoutePfArgs {
    const float* rl;
    const float* bias;
    int32_t* sel;
    float* sw;
    int32_t* cnt;
    int n, E, ne, max_e;
};

struct KolibriMoeSumPfArgs {
    const float* O;
    const int32_t* rowmap;
    const float* sw;
    const float* sho;
    float* y;
    int n, d, ne;
};

void launch_kolibri_sandwich16(const KolibriSandwichPfArgs& a, int n, hipStream_t st);
void launch_kolibri_sliding_prefill(const KolibriSlidingPfArgs& a, hipStream_t st);
void launch_kolibri_sparse_prefill(const KolibriSparsePfArgs& a, hipStream_t st);
bool launch_kolibri_sliding_wmma(const KolibriSlidingPfArgs& a, hipStream_t st);
bool launch_kolibri_sparse_score_wmma(const KolibriSparsePfArgs& a, hipStream_t st);
bool launch_kolibri_sparse_attn_wmma(const KolibriSparsePfArgs& a, hipStream_t st);
void launch_kolibri_route_raw(const KolibriRoutePfArgs& a, hipStream_t st);
void launch_kolibri_moe_sum(const KolibriMoeSumPfArgs& a, hipStream_t st);

struct Kolibri1PrefillTag {};
const PrefillSequence& kolibri1_prefill_sequence();

}  // namespace tona::gpu
