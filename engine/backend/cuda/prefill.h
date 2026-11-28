// Chunked Tensor-Core prefill engine (cuBLASLt FP16 + double-buffered async PCIe expert streaming) for qwen35moe.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "backend/cuda/cublaslt.h"
#include "backend/cuda/device.h"
#include "backend/cuda/mtp.h"
#include "backend/cuda/offload.h"
#include "backend/cuda/seq.h"
#include "backend/cuda/weights.h"
#include "model/qwen35moe.h"

namespace tona::cuda {

struct ExpBucket {
    std::vector<int32_t> toks;
    std::vector<float> ws;
    int offset = 0;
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

struct PrefillReq {
    int slot = 0;
    SeqState* seq = nullptr;
    const int32_t* tokens = nullptr;
    int n = 0;
    std::vector<float>* nll = nullptr;
    OffloadEngine* offload = nullptr;
    MtpEngine* mtp = nullptr;
};

class PrefillEngine {
public:
    PrefillEngine(const Weights& w, const Qwen35Hparams& h, int chunk_size, cudaStream_t st);
    ~PrefillEngine();
    PrefillEngine(const PrefillEngine&) = delete;
    PrefillEngine& operator=(const PrefillEngine&) = delete;

    bool available() const { return chunk_size_ > 0 && lt_.available(); }
    int chunk_size() const { return available() ? chunk_size_ : 0; }
    size_t allocated_bytes() const { return alloc_bytes_; }

    void run(const PrefillReq& req, cudaStream_t st);

private:
    void alloc_buffers();
    void gemm_mat(const DevMat& mat, const __half* x_f16, float* y_f32, int n_tok, cudaStream_t st);
    void gemm_raw(const RawMat& mat, const __half* x_f16, float* y_f32, int n_tok, cudaStream_t st);
    void run_deltanet_layer(SeqState& seq, uint32_t l, uint32_t dn_idx, int n_tok, cudaStream_t st);
    void run_attn_layer(SeqState& seq, uint32_t l, uint32_t attn_idx, int n_tok, int64_t pos0, cudaStream_t st);
    void run_one_expert(const DevMoe& moe, const ExpPtrs& ep, const ExpBucket& bk, cudaStream_t st);
    void enqueue_host_batch(const HostLayerExps& he, const std::vector<int>& host_exps, size_t start, size_t cnt,
                            int buf_idx);
    void build_buckets(uint32_t l, int n_tok, OffloadEngine* offload, std::vector<std::pair<int, int>>& vram_exps,
                       std::vector<int>& host_exps, cudaStream_t st);
    void run_moe_layer(uint32_t l, int n_tok, OffloadEngine* offload, cudaStream_t st);
    void run_mtp_kv_batch(int slot, int n_tok, int64_t pos0, MtpEngine& mtp, cudaStream_t st);
    void compute_chunk_nll(int n_tok, int global_off, int total_n, const int32_t* all_toks, std::vector<float>& nll,
                           cudaStream_t st);

    const Weights& w_;
    Qwen35Hparams h_;
    int chunk_size_ = 0;
    bool fp16_acc_ = false;
    CublasLt lt_;
    CudaStream copy_stream_;
    cudaEvent_t ev_stage_[2] = {nullptr, nullptr};
    cudaEvent_t ev_free_[2] = {nullptr, nullptr};
    size_t stage_exp_stride_ = 0;
    size_t stage_up_off_ = 0;
    size_t stage_down_off_ = 0;

    DevBuf d_toks_, d_step_, d_H_, d_xn_f16_, d_xn_f32_, d_w_f16_, d_c_f16_, d_a_f16_;
    DevBuf d_y0_, d_y1_, d_moe_acc_;
    DevBuf d_q_, d_gate_, d_k_, d_v_, d_dn_ba_;
    DevBuf d_router_, d_exp_ids_, d_exp_w_, d_nan_;
    DevBuf d_all_idx_, d_all_w_;
    DevBuf stage_raw_[2];

    PinnedBuf h_exp_ids_, h_exp_w_, h_all_idx_, h_all_w_;
    std::vector<ExpBucket> buckets_;
    std::vector<uint32_t> dn_idx_map_;
    std::vector<uint32_t> attn_idx_map_;
    size_t alloc_bytes_ = 0;
};

}  // namespace tona::cuda
