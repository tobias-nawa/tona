// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Chunked Tensor-Core prefill engine for qwen4exp (HC + PLE + DeltaNet + QSA TC/sparse + double-buffered PCIe MoE).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/gemm/dense_gemm.h"
#include "backends/cuda/gemm/expert_ring.h"
#include "backends/cuda/gemm/grouped_experts.h"
#include "backends/cuda/models/qwen4exp/q4_mtp.h"
#include "backends/cuda/models/qwen4exp/q4_plan.h"
#include "backends/cuda/models/qwen4exp/q4_seq.h"
#include "backends/cuda/models/qwen4exp/q4_weights.h"
#include "backends/cuda/prefill.h"
#include "backends/cuda/prefill/kv_cold_stage.h"
#include "backends/cuda/prefill_tap.h"
#include "base/env.h"
#include "core/prefill_yield.h"
#include "models/qwen4exp/qwen4exp.h"

namespace tona::cuda {

namespace kern {
struct QsaScoreArgs;
}

// Streamed experts per staged batch. A grouped call needs enough tiles to fill the GPU, so a wider batch than 8 may pay
// (TONA_CUDA_STAGE_BATCH, 2 to 64; the staging buffers grow with it)
inline int q4_stage_batch() {
    static const int v = static_cast<int>(std::clamp<int64_t>(env::integer("TONA_CUDA_STAGE_BATCH", 16), 2, 64));
    return v;
}

// The prefetch ring the planner reserved inside the prefill pool (depth 0: none)
struct Q4PfPlan {
    int depth = 0, experts = 0;
    int sweep = 1;  // chunks per sweep: the layers run over all of them, one copy of a layer's experts serves them
    // Scratch for the cold KV cells of one layer during the prefill (kv_cold_stage.h); 0 cells: reads them over PCIe
    int64_t stage_cells = 0;
    size_t stage_k_one = 0, stage_v_one = 0;  // bytes of one cell of one layer in the K and the V tensor
};

// State that lives from a chunk's attention half to its expert half: with two lanes the attention half of the next
// chunk of a sweep runs while the host handles the routing of the previous one
struct PfLane {
    PinnedBuf h_ids, h_w, h_all_idx, h_all_w;
    float* mixed = nullptr;
    __half* mixed16 = nullptr;
    float* inject = nullptr;
    float* sh_down = nullptr;
    int64_t* moe_acc = nullptr;
    CudaEvent routed;
};

// One layer of a prefill as the diagnostic sees it
struct PfLayerTimes {
    size_t n_host = 0, n_vram = 0;
    std::chrono::steady_clock::time_point t0, t1, t2;
};

struct PfDiag {
    double sync_ms = 0, bucket_ms = 0, issue_ms = 0;
    long host_exps = 0, vram_exps = 0, layers = 0, nonres = 0;
    std::vector<std::pair<CudaEvent, CudaEvent>> ev;
    std::vector<uint32_t> ev_layer;  // layer of each event pair
};

struct Q4PrefillReq {
    int slot = 0;
    Q4SeqState* seq = nullptr;
    const int32_t* tokens = nullptr;
    int n = 0;
    std::vector<float>* nll = nullptr;
    Q4OffloadEngine* offload = nullptr;
    Q4MtpEngine* mtp = nullptr;
    const std::function<bool()>* stop = nullptr;   // Backend::prefill_abort(), asked between sweeps
    const backend::ImageRows* rows = nullptr;      // rows and M-RoPE positions of the images in the prompt, or null
    const backend::PrefillYield* yield = nullptr;  // the others' turn between layers (null: none)
};

struct Q4PfMem {
    int32_t* toks = nullptr;
    void* step = nullptr;
    int* nan = nullptr;
    float* R = nullptr;   // residual streams of the chunk being run: inside R0
    float* R0 = nullptr;  // the residual streams of all chunks of a sweep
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
    uint8_t* stage_k = nullptr;  // the cold cells of the layer being run, as in the host buffer (cell - hot)
    uint8_t* stage_v = nullptr;
};

class Q4PrefillEngine {
public:
    Q4PrefillEngine(const Qwen4ExpModel& model, const Q4Weights& w, int chunk_size, int64_t max_ctx, cudaStream_t st,
                    Q4PfPlan ring_plan);
    ~Q4PrefillEngine();
    Q4PrefillEngine(const Q4PrefillEngine&) = delete;
    Q4PrefillEngine& operator=(const Q4PrefillEngine&) = delete;

    bool available() const { return chunk_size_ > 0; }
    int chunk_size() const { return available() ? chunk_size_ : 0; }
    size_t allocated_bytes() const { return alloc_bytes_; }
    bool borrowed() const { return borrowed_; }

    void run(const Q4PrefillReq& req, cudaStream_t st);

private:
    backend::PrefillTapSink tap_;  // TONA_TAP_OUT (test): the residual streams after each layer of the prefill
    size_t bind_workspace(uint8_t* base);
    void alloc_buffers();
    void gemm_mat(const DevMat& mat, const __half* x_f16, float* y_f32, int n_tok, cudaStream_t st);
    void gemm_raw(const RawMat& mat, const __half* x_f16, float* y_f32, int n_tok, cudaStream_t st);
    void run_gr(const DevGR& gr, float* R_buf, float* inj_out, int n_tok, cudaStream_t st);
    void run_ple_layer(Q4SeqState& seq, const int32_t* chunk_toks, int n_tok, cudaStream_t st);
    void run_deltanet_layer(Q4SeqState& seq, uint32_t l, uint32_t dn_idx, int n_tok, cudaStream_t st);
    void run_qsa_sparse_attn(Q4SeqState& seq, const DevQsa& qsa, uint32_t qsa_idx, int n_tok, int64_t pos0,
                             cudaStream_t st);
    void qsa_score_topk(const kern::QsaScoreArgs& sa, int n_tok, int n_pool_max, cudaStream_t st);
    void run_qsa_layer(Q4SeqState& seq, uint32_t l, uint32_t qsa_idx, int n_tok, int64_t pos0, cudaStream_t st);
    void run_one_expert(const DevMoe& moe, const ExpPtrs& ep, const ExpBucket& bk, cudaStream_t st);
    void enqueue_host_batch(const HostLayerExps& he, const std::vector<int>& host_exps, size_t start, size_t cnt,
                            int buf_idx);
    void build_buckets(uint32_t l, int n_tok, Q4OffloadEngine* offload, std::vector<std::pair<int, int>>& vram_exps,
                       std::vector<int>& host_exps, cudaStream_t st);
    bool run_grouped(const DevMoe& moe, const GxWeights& gw, const std::vector<std::pair<int, int>>& experts,
                     cudaStream_t st);
    void moe_experts(uint32_t l, int n_tok, Q4OffloadEngine* offload, cudaStream_t st);
    void moe_finish(const DevMoe& moe, int n_tok, cudaStream_t st);
    void moe_tail(const Q4PrefillReq& req, uint32_t l, cudaStream_t st);
    void tail_prefetch(uint32_t l, Q4OffloadEngine* offload);
    void run_tail_vram(const DevMoe& moe, std::vector<std::vector<std::pair<int, int>>>& vram, cudaStream_t st);
    void run_staged_tail_slot(const DevMoe& moe, const std::vector<int>& host_union, int slot, size_t base, size_t cnt,
                              cudaStream_t st);
    void run_staged_tail(const DevMoe& moe, const HostLayerExps& he, const std::vector<int>& host_union, size_t start,
                         cudaStream_t st);
    void sweep_layer(const Q4PrefillReq& req, uint32_t l, bool pipe, cudaStream_t st);
    void tap_sweep_layer(uint32_t l, cudaStream_t st);
    void sweep_attn(const Q4PrefillReq& req, uint32_t l, int c, cudaStream_t st);
    // The cold KV cells of a QSA layer in the scratch for the length of the layer (q4_prefill_stage.cu)
    size_t bump_stage(uint8_t* base, size_t off);
    void stage_begin(Q4SeqState& seq, uint32_t qsa_idx, cudaStream_t st);
    void stage_end(Q4SeqState& seq, uint32_t qsa_idx, cudaStream_t st);
    void stage_barrier(cudaStream_t st);
    template <class... A>
    void bind_stage(A&... args) const {
        if (!stage_active_) return;
        ((args.kv_k_cold = reinterpret_cast<__half*>(m_.stage_k),
          args.kv_v_cold = reinterpret_cast<__half*>(m_.stage_v)),
         ...);
    }
    void log_stage_choice() const;
    void moe_chunk(const Q4PrefillReq& req, uint32_t l, int c, cudaStream_t st);
    void debug_hash(uint32_t l, int c, int nt, cudaStream_t st);
    size_t sweep_chunks() const { return static_cast<size_t>(std::max(1, ring_plan_.sweep)); }
    void run_sweep(const Q4PrefillReq& req, int s0, backend::PrefillYieldState& ys, cudaStream_t st);
    // q4_prefill_yield.cu: the others' turn between two layers of a sweep, or between two sweeps
    struct YieldKeep;
    void yield_after_layer(const Q4PrefillReq& req, backend::PrefillYieldState& ys, uint32_t l, cudaStream_t st);
    void yield_after_sweep(const Q4PrefillReq& req, backend::PrefillYieldState& ys, bool more, cudaStream_t st);
    void yield_to_others(const Q4PrefillReq& req, backend::PrefillYieldState& ys, bool live, size_t next_step,
                         cudaStream_t st);
    void park_for_others(YieldKeep& keep, bool live, cudaStream_t st);
    void take_back(const Q4PrefillReq& req, YieldKeep& keep, bool live, size_t next_step, cudaStream_t st);
    std::vector<std::vector<int>> ring_lists(const Q4OffloadEngine* offload) const;
    size_t ring_steps(const Q4PrefillReq& req) const;
    void sweep_tail(const Q4PrefillReq& req, int s0, int n_chunks, int64_t base_pos, cudaStream_t st);
    size_t ring_bytes() const;
    size_t bind_ring(uint8_t* base, size_t end);
    void moe_route(const DevMoe& moe, int n_tok, cudaStream_t st);
    void run_staged_experts(const DevMoe& moe, const HostLayerExps& he, const std::vector<int>& host_exps,
                            cudaStream_t st);
    const uint8_t* ring_batch_of(const std::vector<int>& host_exps, std::vector<std::pair<int, int>>& batch);
    void diag_layer(uint32_t l, Q4OffloadEngine* offload, const PfLayerTimes& t, cudaStream_t st);
    void ring_begin(const Q4PrefillReq& req);
    void ring_end(cudaStream_t st, bool check_error = true);
    void ring_configure();
    void alloc_lanes(size_t max_assign);
    void bind_lane(int c);
    void run_ring_experts(const DevMoe& moe, const uint8_t* buf, const std::vector<std::pair<int, int>>& batch,
                          cudaStream_t st);
    void ring_step(cudaStream_t st);
    void diag_report(const PfDiag& diag, double wall_ms) const;
    void run_mtp_kv_batch(int slot, const int32_t* toks, int n_tok, int64_t pos0, Q4MtpEngine& mtp, cudaStream_t st);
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
    ColdStager stager_;
    bool stage_active_ = false;  // the layer being run reads and writes the scratch
    bool stage_short_logged_ = false;
    GroupedExperts gx_;
    bool own_moe_ = true;
    CudaStream copy_stream_;
    std::unique_ptr<PfDiag> pf_diag_;
    std::chrono::steady_clock::time_point t_run0_;
    Q4PfPlan ring_plan_;
    uint8_t* ring_mem_ = nullptr;  // inside the pool
    ExpertRing ring_;
    bool ring_on_ = false;
    bool pf_mapped_ = false;  // small per-layer arrays read by the kernels from mapped host memory, no DMA copy
    struct Sweep {
        int s0 = 0, span = 0, n_chunks = 0;
        int64_t base_pos = 0;
        size_t r_stride = 0;
        std::vector<char> ple_done;
    } sw_;
    PinnedBuf yield_save_;  // the residual streams of the sweep while the others run
    PinnedBuf h_toks_;      // tokens of a sweep, read by the kernels from mapped memory
    // Images in the prompt: the M-RoPE axes of the tokens of a sweep and the (t, h, w) of the first member of the pool
    // block that each token completes, [span][3] each, allocated at the first image prompt. cur_* are those of the
    // chunk being run (null: plain positions)
    DevBuf axes_dev_, pool_axes_dev_;
    const int32_t* cur_axes_ = nullptr;
    const int32_t* cur_pool_axes_ = nullptr;
    // Replaces the table rows of the virtual ids of chunk c in m_.mixed and uploads the axes of the sweep
    bool check_prompt_ids(const Q4PrefillReq& req) const;
    void embed_image_rows(const Q4PrefillReq& req, int c, int nt, cudaStream_t st);
    void upload_sweep_axes(const Q4PrefillReq& req, cudaStream_t st);
    bool ring_last_chunk_ = true;
    size_t sweep_end_step_ = 0;
    size_t step_ = 0;  // layer step of the prefill (chunk * layers + layer), the key of the ring
    CudaEvent ev_stage_[2];
    CudaEvent ev_free_[2];
    size_t stage_exp_stride_ = 0;
    size_t stage_up_off_ = 0;
    size_t stage_down_off_ = 0;

    DevBuf pool_buf_;
    Q4PfMem m_;
    PinnedBuf h_ple_;
    std::vector<PfLane> lane_;  // one per chunk of a sweep (at least two)
    std::vector<std::vector<ExpBucket>>
        tail_buckets_;            // per chunk, for a layer whose experts are staged once per sweep
    std::vector<int> tail_pref_;  // non-resident experts prefetched into stage_raw[0..1] during sweep_attn
    int cur_ = 0;                 // lane of the chunk being handled
    bool pipelined_ = false;      // two lanes: the attention half of a chunk overlaps the routing of the one before
    Q4PfMem m_def_;               // the pool's own pointers, which the lanes replace while a layer runs
    std::vector<ExpBucket> buckets_;
    std::vector<uint32_t> dn_idx_map_;
    std::vector<uint32_t> qsa_idx_map_;
    size_t alloc_bytes_ = 0;
};

}  // namespace tona::cuda
