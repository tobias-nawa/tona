// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Chunked Tensor-Core prefill engine (cuBLASLt FP16 + Tensor-Core FlashAttention-2 + double-buffered PCIe MoE).
// Aliases non-overlapping phase buffers into a single pool that borrows tail expert-arena VRAM during prefill.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/gemm/dense_gemm.h"
#include "backends/cuda/gemm/grouped_experts.h"
#include "backends/cuda/gemm/moe_tc_weights.h"
#include "backends/cuda/mtp.h"
#include "backends/cuda/offload/offload.h"
#include "backends/cuda/prefill/kv_cold_stage_run.h"
#include "backends/cuda/prefill/prefill_early.h"
#include "backends/cuda/prefill/prefill_stages.h"
#include "backends/cuda/prefill/prefill_tap.h"
#include "backends/cuda/seq.h"
#include "backends/cuda/weights.h"
#include "core/backend_types.h"
#include "core/image_rows.h"
#include "core/prefill_yield.h"
#include "models/qwen35moe/qwen35moe.h"

namespace tona::cuda {

namespace kern {
struct MoeTcTask;
}

struct ExpBucket {
    std::vector<int32_t> toks;
    std::vector<float> ws;
    int offset = 0;
};

// A batch of expert tasks already on the device
struct PreTasks {
    kern::MoeTcTask* d = nullptr;
    int n = 0;
};

struct RawMat {
    uint32_t type = 0;
    const uint8_t* ptr = nullptr;
    int64_t rb = 0;
    int out_rows = 0;
    int k = 0;
};

struct ExpPtrs {
    const uint8_t* g = nullptr;
    const uint8_t* u = nullptr;
    const uint8_t* d = nullptr;
};

// At a chunk boundary of a prefill that queued its chunks on a stream: when the predicate says stop, wait for what is
// queued (seq.pos and seq.tokens already count it) and throw PrefillAborted
inline void stop_prefill_if_asked(const std::function<bool()>* stop, cudaStream_t st, const char* what) {
    if (!backend::prefill_stop_requested(stop)) return;
    cuda_check(cudaStreamSynchronize(st), what);
    throw backend::PrefillAborted();
}

struct PrefillReq {
    int slot = 0;
    SeqState* seq = nullptr;
    const int32_t* tokens = nullptr;
    int n = 0;
    std::vector<float>* nll = nullptr;
    OffloadEngine* offload = nullptr;
    MtpEngine* mtp = nullptr;
    const std::function<bool()>* stop = nullptr;   // Backend::prefill_abort(), asked at each chunk boundary
    const backend::ImageRows* rows = nullptr;      // rows and M-RoPE positions of the images in the prompt, or null
    const backend::PrefillYield* yield = nullptr;  // the others' turn between layers (null: none)
};

struct PfMem {
    int32_t* toks = nullptr;
    void* step = nullptr;
    int* nan = nullptr;
    float* H = nullptr;
    __half* xn_f16 = nullptr;
    __half* w_f16 = nullptr;
    __half* a_f16 = nullptr;
    // Phase A (DeltaNet)
    float* dn_qkv = nullptr;
    float* dn_conv = nullptr;
    float* dn_gate = nullptr;
    float* dn_ba = nullptr;
    // Phase B (GQA Attention)
    float* at_qfull = nullptr;
    float* at_q = nullptr;
    float* at_gate = nullptr;
    float* at_k = nullptr;
    float* at_v = nullptr;
    // Phase C (MoE + MTP KV + NLL)
    float* xn_f32 = nullptr;
    float* sh_down = nullptr;
    int64_t* moe_acc = nullptr;
    float* y0 = nullptr;
    float* y1 = nullptr;
    float* router = nullptr;
    int* exp_ids = nullptr;
    float* exp_w = nullptr;
    int32_t* all_idx = nullptr;
    float* all_w = nullptr;
    uint8_t* stage_raw[2] = {nullptr, nullptr};
};

// Where a prefill stands when it gives way: live is true after a layer (the hidden state of the chunk is in the
// workspace and goes to the host), false between chunks; next_layer and next_tokens are what the early copy goes on
// with
struct YieldAt {
    bool live = false;
    uint32_t next_layer = 0;
    int next_tokens = 0;
};

class PrefillEngine {
public:
    PrefillEngine(const Weights& w, const Qwen35Hparams& h, int chunk_size, cudaStream_t st, bool has_watchdog = false,
                  const ColdStageSpec& stage = {});
    ~PrefillEngine();
    PrefillEngine(const PrefillEngine&) = delete;
    PrefillEngine& operator=(const PrefillEngine&) = delete;

    bool available() const { return chunk_size_ > 0; }
    int chunk_size() const { return available() ? chunk_size_ : 0; }
    size_t allocated_bytes() const { return alloc_bytes_; }
    bool borrowed() const { return borrowed_; }

    void run(const PrefillReq& req, cudaStream_t st);

private:
    backend::PrefillTapSink tap_;  // TONA_TAP_OUT (test): the residual after each layer of the prefill
    size_t bind_workspace(uint8_t* base);
    void alloc_buffers();
    void gemm_mat(const DevMat& mat, const __half* x_f16, float* y_f32, int n_tok, cudaStream_t st);
    void gemm_raw(const RawMat& mat, const __half* x_f16, float* y_f32, int n_tok, cudaStream_t st);
    void run_deltanet_layer(SeqState& seq, uint32_t l, uint32_t dn_idx, int n_tok, cudaStream_t st);
    void run_attn_layer(SeqState& seq, uint32_t l, uint32_t attn_idx, int n_tok, int64_t pos0, cudaStream_t st);
    // The embeddings of the image rows of a chunk and its M-RoPE axes (a prompt with images only)
    void check_prompt_ids(const PrefillReq& req) const;
    void embed_chunk(const PrefillReq& req, int off, int nt, int64_t pos0, cudaStream_t st);
    void embed_image_rows(const PrefillReq& req, int off, int nt, cudaStream_t st);
    const int32_t* upload_axes(const backend::ImageRows* rows, int64_t pos0, int nt, cudaStream_t st);
    void attn_out_proj(const DevAttn& at, float* attn_out, int n_tok, cudaStream_t st);
    void run_one_expert(const DevMoe& moe, const ExpPtrs& ep, const ExpBucket& bk, cudaStream_t st);
    void run_one_expert_slice(const DevMoe& moe, const ExpPtrs& ep, const ExpBucket& bk, int sidx);
    void run_vram_experts(const DevMoe& moe, const std::vector<std::pair<int, int>>& vram_exps, cudaStream_t st);
    bool moe_tc_eligible(const DevMoe& moe, size_t n_vram_exps) const;
    int build_moe_tc_tasks(const std::vector<std::pair<int, int>>& experts, int& max_end, kern::MoeTcTask* tasks);
    bool launch_tc_batch(const TcWeights& w, const PreTasks& t, cudaStream_t st);
    bool preupload_tasks(const std::vector<std::vector<std::pair<int, int>>>& batches, cudaStream_t st);
    std::vector<std::vector<std::pair<int, int>>> plan_tc_batches(const std::vector<std::pair<int, int>>& vram_exps,
                                                                  const std::vector<std::pair<int, int>>& early_hit,
                                                                  const std::vector<int>& host_exps) const;
    bool run_experts_tc(const TcWeights& w, const std::vector<std::pair<int, int>>& experts, cudaStream_t st);
    bool run_vram_experts_tc(const DevMoe& moe, const std::vector<std::pair<int, int>>& vram_exps, cudaStream_t st);
    void run_staged_batch(const DevMoe& moe, const uint8_t* raw, const std::vector<std::pair<int, int>>& batch,
                          cudaStream_t st);
    void run_late_experts(const DevMoe& moe, const HostLayerExps& he, const std::vector<int>& host_exps,
                          cudaStream_t st);
    void early_init(size_t pool_bytes);
    void early_destroy();
    void early_begin(const PrefillReq& req);
    void early_issue(uint32_t l, int n_tok, int visit);
    void early_next(uint32_t l, int n_tok, int n_after);
    void early_report() const;
    // prefill_yield.cu
    void yield_after_layer(const PrefillReq& req, backend::PrefillYieldState& ys, cudaStream_t st, uint32_t l, int nt);
    void yield_after_chunk(const PrefillReq& req, backend::PrefillYieldState& ys, cudaStream_t st, bool more);
    void yield_to_others(const PrefillReq& req, backend::PrefillYieldState& ys, cudaStream_t st, const YieldAt& at);
    int borrowed_evict_layers() const;
    size_t bump_stage(uint8_t* base, size_t off);
    void run_chunk_layers(const PrefillReq& req, backend::PrefillYieldState& ys, int nt, int64_t pos0, cudaStream_t st);
    template <class Args>
    void bind_cold(SeqState& seq, uint32_t attn_idx, Args& args) const {
        bind_kv_cold(seq, attn_idx, args);
        stage_.bind_args(args);
    }
    void split_early(std::vector<int>& host_exps, std::vector<std::pair<int, int>>& hit);
    void run_early_experts(const DevMoe& moe, const std::vector<std::pair<int, int>>& hit, cudaStream_t st);
    void enqueue_host_batch(const HostLayerExps& he, const std::vector<int>& host_exps, size_t start, size_t cnt,
                            int buf_idx);
    void build_buckets(uint32_t l, int n_tok, OffloadEngine* offload, std::vector<std::pair<int, int>>& vram_exps,
                       std::vector<int>& host_exps, cudaStream_t st);
    void run_moe_layer(uint32_t l, int n_tok, OffloadEngine* offload, cudaStream_t st);
    void run_layer(const PrefillReq& req, uint32_t l, int nt, int64_t pos0, cudaStream_t st);
    void run_mtp_kv_batch(int slot, int n_tok, int64_t pos0, MtpEngine& mtp, cudaStream_t st);
    void compute_chunk_nll(int n_tok, int global_off, int total_n, const int32_t* all_toks, std::vector<float>& nll,
                           cudaStream_t st);

    const Weights& w_;
    Qwen35Hparams h_;
    int chunk_size_ = 0;
    bool has_watchdog_ = false;
    bool flash_tc_ = true;
    bool moe_tc_ = true;
    GroupedExperts gx_;
    bool own_moe_ = true;
    bool run_grouped(const TcWeights& tw, const std::vector<std::pair<int, int>>& experts, cudaStream_t st);
    bool borrowed_ = false;
    ColdStageRun stage_;  // the cold KV cells of the attention layer being run, on the card (kv_cold_stage_run.h)
    size_t w_f16_elems_ = 0;
    size_t a_f16_elems_ = 0;
    size_t y_elems_ = 0;
    CudaStream copy_stream_;
    CudaStream moe_streams_[kExpertStreams];
    cudaEvent_t ev_moe_go_ = nullptr;
    cudaEvent_t ev_moe_done_[kExpertStreams] = {};
    cudaEvent_t ev_stage_[2] = {nullptr, nullptr};
    cudaEvent_t ev_free_[2] = {nullptr, nullptr};
    size_t stage_exp_stride_ = 0;
    cudaEvent_t ev_tasks_[2] = {};  // the host task list of region i is free again (its copy has run)
    int tasks_region_ = 0;
    EarlyBank early_;
    CudaStream early_stream_;
    OffloadEngine* early_offload_ = nullptr;
    bool early_on_ = false;  // this request copies the streamed experts of the next layer early
    int visit_ = 0;          // MoE layers run in this request, so the bank parity of the layer being run
    uint32_t cur_layer_ = 0;
    int early_after_ = 0;        // tokens of the next chunk, 0 when this is the last
    std::vector<PreTasks> pre_;  // task lists of the batches of this layer, in run order
    size_t pre_next_ = 0;
    bool pre_active_ = false;
    cudaEvent_t ev_pre_ = nullptr;  // the task lists of this layer are on the device: the early copy may start
    StageTimer prof_;
    bool stage_host_ = false;  // the experts being run are the streamed ones (labels of the stage table)
    size_t tasks_cap_ = 0;     // entries of one region of h_moe_tasks_
    size_t stage_up_off_ = 0;
    size_t stage_down_off_ = 0;

    DevBuf pool_buf_;
    PfMem m_;
    DevBuf axes_dev_;                    // [chunk_size_][3] (t, h, w), allocated at the first image prompt
    const int32_t* cur_axes_ = nullptr;  // the axes of the chunk being run, null: plain positions
    std::vector<int32_t> host_toks_;
    PinnedBuf yield_save_;  // toks and H of the workspace while the others use the borrowed expert slots
    PinnedBuf h_exp_ids_, h_exp_w_, h_all_idx_, h_all_w_, h_moe_tasks_;
    std::vector<ExpBucket> buckets_;
    std::vector<uint32_t> dn_idx_map_;
    std::vector<uint32_t> attn_idx_map_;
    size_t alloc_bytes_ = 0;
};

}  // namespace tona::cuda
