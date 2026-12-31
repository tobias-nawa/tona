// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Chunked Tensor-Core cuBLASLt prefill engine for nemotron_h_moe (Bolt 74B: Mamba-2 + TC FA2 + uneven Latent MoE).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <utility>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/gemm/dense_gemm.h"
#include "backends/cuda/gemm/grouped_experts.h"
#include "backends/cuda/models/nemotron_h/nh_seq.h"
#include "backends/cuda/models/nemotron_h/nh_weights.h"
#include "backends/cuda/prefill/kv_cold_stage_run.h"
#include "backends/cuda/prefill/prefill.h"
#include "backends/cuda/prefill/prefill_tap.h"
#include "core/image_rows.h"
#include "core/prefill_yield.h"

namespace tona::cuda {

// Drafter features of a prefill: inputs of `layers` for the tokens at positions >= base go to feat[position - base]
struct NhPrefillTaps {
    float* feat = nullptr;
    const std::vector<int64_t>* layers = nullptr;
    int64_t base = 0;
};

struct NhPrefillRunReq {
    NhSeqState* seq = nullptr;
    const int32_t* tokens = nullptr;
    int n = 0;
    std::vector<float>* nll = nullptr;
    NhOffloadEngine* offload = nullptr;
    const NhPrefillTaps* taps = nullptr;
    const std::function<bool()>* stop = nullptr;   // Backend::prefill_abort(), asked at each chunk boundary
    const backend::ImageRows* rows = nullptr;      // rows of the images in the prompt, or null (Bolt has no RoPE)
    const backend::PrefillYield* yield = nullptr;  // the others' turn between layers (null: none)
};

class NhPrefillEngine {
public:
    NhPrefillEngine(const NemotronHMoeModel& m, const NhWeights& w, int chunk_size, int64_t max_ctx, cudaStream_t st,
                    const ColdStageSpec& stage = {});
    ~NhPrefillEngine();

    bool available() const { return chunk_size_ > 0; }
    int chunk_size() const { return chunk_size_; }
    size_t allocated_bytes() const { return alloc_bytes_; }
    void run(const NhPrefillRunReq& req, cudaStream_t st);

private:
    backend::PrefillTapSink tap_;  // TONA_TAP_OUT (test): the residual after each block of the prefill
    struct RawMat {
        uint32_t type = 0;
        const uint8_t* ptr = nullptr;
        int64_t row_bytes = 0;
        int out_rows = 0;
        int k = 0;
    };
    struct ExpPtrs {
        const uint8_t* u = nullptr;
        const uint8_t* d = nullptr;
    };
    struct Workspace {
        int32_t* toks = nullptr;
        void* step = nullptr;
        int* nan = nullptr;
        float* R = nullptr;
        float* xn = nullptr;
        __half* xn16 = nullptr;
        __half* w_f16 = nullptr;
        __half* a_f16 = nullptr;
        // Phase A (Mamba-2)
        float* zxbcdt = nullptr;
        float* conv_out = nullptr;
        float* ssm_y = nullptr;
        // Phase B (Attention)
        float* at_q = nullptr;
        float* at_out = nullptr;
        float* at_k = nullptr;
        float* at_v = nullptr;
        // Phase C (Latent MoE)
        float* sh_down = nullptr;
        float* xl = nullptr;
        __half* xl16 = nullptr;
        int64_t* moe_acc = nullptr;
        float* y_lat = nullptr;
        float* y0 = nullptr;
        float* router = nullptr;
        int* exp_ids = nullptr;
        float* exp_w = nullptr;
        int32_t* all_idx = nullptr;
        float* all_w = nullptr;
        uint8_t* stage_raw[2] = {nullptr, nullptr};
    };

    // nh_prefill_yield.cu: the others' turn between two layers of a chunk, or between two chunks
    void yield_after_layer(const NhPrefillRunReq& req, backend::PrefillYieldState& ys, uint32_t l, int nt,
                           cudaStream_t st);
    void yield_after_chunk(const NhPrefillRunReq& req, backend::PrefillYieldState& ys, bool more, cudaStream_t st);
    void yield_to_others(const NhPrefillRunReq& req, backend::PrefillYieldState& ys, int live_tokens, cudaStream_t st);
    void bind_workspace(uint8_t* base, size_t cap);
    void gemm_raw(const RawMat& rm, const __half* x_f16, float* y_f32, int m_tok, cudaStream_t st);
    void gemm_mat(const DevMat& mat, const __half* x_f16, float* y_f32, int m_tok, cudaStream_t st);
    void run_block(const NhPrefillRunReq& req, uint32_t l, int nt, int64_t pos0, cudaStream_t st);
    void run_mamba_layer(NhSeqState& seq, uint32_t l, uint32_t m_idx, int n_tok, cudaStream_t st);
    void run_attn_layer(NhSeqState& seq, uint32_t l, uint32_t a_idx, int n_tok, int64_t pos0, cudaStream_t st);
    struct ExpJob {
        int exp = 0;
        ExpPtrs ep{};
    };
    void run_one_expert(const NhDevMoe& dm, const ExpPtrs& ep, const ExpBucket& bk, cudaStream_t st);
    void run_one_expert_slice(const NhDevMoe& dm, const ExpJob& job, int s_idx, size_t max_slice_a);
    void finish_moe_layer(const NhDevMoe& dm, int n_tok, cudaStream_t st);
    bool run_grouped(const NhDevMoe& dm, const GxWeights& gw, const std::vector<std::pair<int, int>>& experts,
                     cudaStream_t st);
    void run_experts_parallel(const NhDevMoe& dm, const std::vector<ExpJob>& jobs, cudaStream_t st);
    void enqueue_host_batch(const NhHostMoeExps& he, const std::vector<int>& host_exps, size_t start, size_t cnt,
                            int buf_idx);
    void build_buckets(int moe_idx, int n_tok, NhOffloadEngine* offload, std::vector<std::pair<int, int>>& vram_exps,
                       std::vector<int>& host_exps, cudaStream_t st);
    void run_moe_layer(uint32_t l, int n_tok, NhOffloadEngine* offload, cudaStream_t st);
    // The embeddings of the chunk [off, off + nt) in m_.R; an image row replaces the table row of a virtual id
    void check_prompt_ids(const NhPrefillRunReq& req) const;
    void embed_chunk(const NhPrefillRunReq& req, int off, int nt, cudaStream_t st);
    void tap_features(const NhPrefillTaps& t, uint32_t l, int nt, int64_t pos0, cudaStream_t st);
    void compute_chunk_nll(int n_tok, int global_off, int total_n, const int32_t* all_toks, std::vector<float>& nll,
                           cudaStream_t st);

    const NhWeights& w_;
    NemotronHparams h_;
    int chunk_size_ = 0;
    StageTimer prof_;  // TONA_PREFILL_STAGES=1: GPU time per stage of a Bolt prefill chunk (prefill_stages.h)
    int64_t max_ctx_ = 0;
    uint32_t max_nkv_ = 1;
    bool borrow_ = false;
    ColdStageRun stage_;  // the cold KV cells of the attention layer being run, on the card (kv_cold_stage_run.h)
    template <class Args>
    void bind_cold(NhSeqState& seq, uint32_t a_idx, Args& args) const {
        bind_kv_cold(seq, a_idx, args);
        stage_.bind_args(args);
    }
    std::vector<uint32_t> mamba_idx_map_;
    std::vector<uint32_t> attn_idx_map_;
    GroupedExperts gx_;
    bool own_moe_ = true;
    DevBuf pool_;
    Workspace m_{};
    std::vector<int32_t> host_toks_;
    size_t stage_exp_stride_ = 0;
    size_t stage_down_off_ = 0;
    PinnedBuf h_exp_ids_, h_exp_w_, h_all_idx_, h_all_w_;
    PinnedBuf yield_save_;  // the residual of the chunk while the others run
    CudaStream copy_stream_;
    CudaStream moe_streams_[kExpertStreams];
    cudaEvent_t ev_moe_start_ = nullptr;
    cudaEvent_t ev_moe_done_[kExpertStreams] = {};
    cudaEvent_t ev_stage_[2] = {nullptr, nullptr};
    cudaEvent_t ev_free_[2] = {nullptr, nullptr};
    size_t w_f16_elems_ = 0;
    size_t a_f16_elems_ = 0;
    size_t y0_elems_ = 0;
    std::vector<ExpBucket> buckets_;
    size_t alloc_bytes_ = 0;
};

}  // namespace tona::cuda
