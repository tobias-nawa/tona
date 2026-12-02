// Chunked Tensor-Core prefill engine for qwen4exp (HC + PLE + DeltaNet + QSA TC/sparse + double-buffered PCIe MoE).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "backends/cuda/cublaslt.h"
#include "backends/cuda/device.h"
#include "backends/cuda/grouped_experts.h"
#include "backends/cuda/prefill.h"
#include "backends/cuda/q4_mtp.h"
#include "backends/cuda/q4_seq.h"
#include "backends/cuda/q4_weights.h"
#include "base/env.h"
#include "models/qwen4exp/qwen4exp.h"

namespace tona::cuda {

// Streamed experts per staged batch. A grouped call needs enough tiles to fill the GPU, so a wider batch than 8 may pay
// (TONA_CUDA_STAGE_BATCH, 2 to 64; the staging buffers grow with it)
inline int q4_stage_batch() {
    static const int v = static_cast<int>(std::clamp<int64_t>(env::integer("TONA_CUDA_STAGE_BATCH", 16), 2, 64));
    return v;
}

struct Q4PrefillReq {
    int slot = 0;
    Q4SeqState* seq = nullptr;
    const int32_t* tokens = nullptr;
    int n = 0;
    std::vector<float>* nll = nullptr;
    Q4OffloadEngine* offload = nullptr;
    Q4MtpEngine* mtp = nullptr;
};

struct Q4PfMem {
    int32_t* toks = nullptr;
    void* step = nullptr;
    int* nan = nullptr;
    float* R = nullptr;
    float* xn = nullptr;
    float* mixed = nullptr;
    __half* mixed16 = nullptr;
    __half* w_f16 = nullptr;
    __half* a_f16 = nullptr;
    float* inject = nullptr;
    // Phase A (PLE / HC tmp / DeltaNet)
    float* dn_qkv = nullptr;
    float* dn_conv = nullptr;
    float* dn_gate = nullptr;
    float* dn_ba = nullptr;
    // Phase B (QSA)
    float* at_qfull = nullptr;
    float* at_q = nullptr;
    float* at_gate = nullptr;
    float* at_k = nullptr;
    float* at_v = nullptr;
    float* idx_k_raw = nullptr;
    float* idx_q = nullptr;
    float* idx_scores = nullptr;
    int32_t* idx_cells = nullptr;
    int32_t* idx_ncells = nullptr;
    // Phase C (MoE + MTP KV + NLL)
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

class Q4PrefillEngine {
public:
    Q4PrefillEngine(const Qwen4ExpModel& model, const Q4Weights& w, int chunk_size, int64_t max_ctx, cudaStream_t st);
    ~Q4PrefillEngine();
    Q4PrefillEngine(const Q4PrefillEngine&) = delete;
    Q4PrefillEngine& operator=(const Q4PrefillEngine&) = delete;

    bool available() const { return chunk_size_ > 0 && lt_.available(); }
    int chunk_size() const { return available() ? chunk_size_ : 0; }
    size_t allocated_bytes() const { return alloc_bytes_; }
    bool borrowed() const { return borrowed_; }

    void run(const Q4PrefillReq& req, cudaStream_t st);

private:
    size_t bind_workspace(uint8_t* base);
    void alloc_buffers();
    void gemm_mat(const DevMat& mat, const __half* x_f16, float* y_f32, int n_tok, cudaStream_t st);
    void gemm_raw(const RawMat& mat, const __half* x_f16, float* y_f32, int n_tok, cudaStream_t st, int canon_m = 0);
    void gemm_raw_run(const RawMat& mat, const __half* x_f16, float* y_f32, int n_tok, cudaStream_t st, int canon_m);
    void run_gr(const DevGR& gr, float* R_buf, float* inj_out, int n_tok, cudaStream_t st);
    void run_ple_layer(Q4SeqState& seq, const int32_t* chunk_toks, int n_tok, cudaStream_t st);
    void run_deltanet_layer(Q4SeqState& seq, uint32_t l, uint32_t dn_idx, int n_tok, cudaStream_t st);
    void run_qsa_sparse_attn(Q4SeqState& seq, const DevQsa& qsa, uint32_t qsa_idx, int n_tok, int64_t pos0,
                             cudaStream_t st);
    void run_qsa_layer(Q4SeqState& seq, uint32_t l, uint32_t qsa_idx, int n_tok, int64_t pos0, cudaStream_t st);
    void run_one_expert(const DevMoe& moe, const ExpPtrs& ep, const ExpBucket& bk, cudaStream_t st);
    void enqueue_host_batch(const HostLayerExps& he, const std::vector<int>& host_exps, size_t start, size_t cnt,
                            int buf_idx);
    void build_buckets(uint32_t l, int n_tok, Q4OffloadEngine* offload, std::vector<std::pair<int, int>>& vram_exps,
                       std::vector<int>& host_exps, cudaStream_t st);
    bool run_grouped(const DevMoe& moe, const GxWeights& gw, const std::vector<std::pair<int, int>>& experts,
                     cudaStream_t st);
    void run_moe_layer(uint32_t l, int n_tok, Q4OffloadEngine* offload, cudaStream_t st);
    void run_mtp_kv_batch(int slot, int n_tok, int64_t pos0, Q4MtpEngine& mtp, cudaStream_t st);
    void compute_chunk_nll(int n_tok, int global_off, int total_n, const int32_t* all_toks, std::vector<float>& nll,
                           cudaStream_t st);

    const Qwen4ExpModel& model_;
    const Q4Weights& w_;
    Hparams h_;
    int chunk_size_ = 0;
    int score_stride_ = 0;
    int max_cells_ = 0;
    bool flash_tc_ = true;
    bool borrowed_ = false;
    CublasLt lt_;
    GroupedExperts gx_;
    bool own_moe_ = true;
    CudaStream copy_stream_;
    cudaEvent_t ev_stage_[2] = {nullptr, nullptr};
    cudaEvent_t ev_free_[2] = {nullptr, nullptr};
    size_t stage_exp_stride_ = 0;
    size_t stage_up_off_ = 0;
    size_t stage_down_off_ = 0;

    DevBuf pool_buf_;
    Q4PfMem m_;
    PinnedBuf h_ple_, h_exp_ids_, h_exp_w_, h_all_idx_, h_all_w_;
    std::vector<ExpBucket> buckets_;
    std::vector<uint32_t> dn_idx_map_;
    std::vector<uint32_t> qsa_idx_map_;
    size_t alloc_bytes_ = 0;
};

}  // namespace tona::cuda
