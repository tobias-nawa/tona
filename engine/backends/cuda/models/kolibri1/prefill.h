// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Batched Tensor-Core prefill engine for Kolibri 1.1 (kolibri1) on CUDA:
// sm_89+ FP8 / sm_80+ FP16 dense projections, GQA-12 shared-KV sliding & NVFP4 sparse attention,
// and GroupedExperts resident/offloaded MoE prefill.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/gemm/dense_gemm.h"
#include "backends/cuda/gemm/grouped_experts.h"
#include "backends/cuda/models/kolibri1/offload.h"
#include "backends/cuda/models/kolibri1/state.h"
#include "backends/cuda/models/kolibri1/weights.h"
#include "core/backend_types.h"
#include "models/kolibri1/kolibri1.h"

namespace tona::cuda::kolibri {

class KolibriPrefillEngine {
public:
    KolibriPrefillEngine(const DeviceInfo& dev, const KolibriWeights& w, const Kolibri1Hparams& h,
                         const KolibriSeqLayout& layout, int64_t max_ctx);
    ~KolibriPrefillEngine();
    KolibriPrefillEngine(const KolibriPrefillEngine&) = delete;
    KolibriPrefillEngine& operator=(const KolibriPrefillEngine&) = delete;

    // Backend::prefill_abort(), asked at each chunk boundary of prefill() (chunks are synchronous: nothing in flight)
    void set_stop(const std::function<bool()>* stop) { stop_ = stop; }
    int chunk_size() const { return chunk_; }
    size_t allocated_bytes() const { return dev_bytes_; }
    int64_t router_nans() const { return nan_rows_; }

    void prefill(KolibriSeqState& st, KolibriOffload* offload, const int32_t* tokens, int n, std::vector<float>* nll,
                 cudaStream_t stream);

private:
    const std::function<bool()>* stop_ = nullptr;
    struct ExpBucket {
        std::vector<int32_t> toks;
        std::vector<float> ws;
        int offset = 0;
    };

    void alloc_workspace();
    void proj(const DevMat& mat, const __half* x16, float* y, int n, cudaStream_t st);
    void run_sliding(KolibriSeqState& st, const KolibriDevLayer& dl, uint32_t l, int n, cudaStream_t s);
    void run_sparse(KolibriSeqState& st, const KolibriDevLayer& dl, uint32_t l, int n, cudaStream_t s);
    void run_dense_ffn(const KolibriDevLayer& dl, int n, cudaStream_t s);
    void run_moe(const KolibriDevLayer& dl, KolibriOffload* offload, int n, cudaStream_t s);
    void run_shared_expert(const KolibriDevMoe& dm, int n, cudaStream_t s);
    void build_moe_buckets(const KolibriDevLayer& dl, KolibriOffload* offload, int n,
                           std::vector<std::pair<int, int>>& vram_exps, std::vector<int>& host_exps);
    void run_host_experts(const KolibriDevMoe& dm, const std::vector<int>& host_exps, const std::vector<int>& counts,
                          const std::vector<int>& offsets, cudaStream_t s);
    void enqueue_host_batch(const KolibriHostMoeExps& he, const std::vector<int>& host_exps, size_t start, size_t cnt,
                            int buf_idx);
    void compute_nll(const int32_t* tokens, int n, int off, int m, std::vector<float>& nll, cudaStream_t s);

    const KolibriWeights& w_;
    Kolibri1Hparams h_;
    KolibriSeqLayout layout_;
    int64_t max_ctx_ = 0;
    int chunk_ = 1024;
    int score_batch_ = 1024;
    int dense_sub_ = 256;
    size_t dev_bytes_ = 0;
    int64_t nan_rows_ = 0;

    DevBuf toks_, r_, y_, x16_, w_sc_, inv_freq_;
    DevBuf q_, k_, v_, pf_k_, pf_v_, pf_k0_;
    DevBuf q_route_, pool_mask_, scores_, cells_, n_cells_, step_;
    DevBuf dg_, du_, router_logits_, exp_ids_, exp_w_, nan_dev_;
    DevBuf moe_acc_, all_idx_, all_w_, sh_d_, logits_;
    DevBuf stage_raw_[2];
    size_t stage_exp_stride_ = 0, stage_up_off_ = 0, stage_down_off_ = 0;
    PinnedBuf h_toks_, h_ids_, h_w_, h_all_idx_, h_all_w_, h_logits_, h_nan_;
    CudaStream copy_stream_;
    CudaEvent ev_route_;
    CudaEvent ev_stage_[2], ev_free_[2];
    GroupedExperts gx_;
    std::vector<ExpBucket> buckets_;
};

}  // namespace tona::cuda::kolibri
