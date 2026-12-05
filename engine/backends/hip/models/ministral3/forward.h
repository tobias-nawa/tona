// HIP forward engine for mistral3 (Ministral 3 14B Instruct): resident weights in one VRAM arena, FP16 KV caches,
// HIP-graphed fused int8-quantized decode with GQA FlashDecoding, and tiled FlashAttention-2 + WMMA gemm_q wide
// prefill.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "backends/hip/kernels/matvec/matvec.h"
#include "models/ministral3/ministral3.h"

namespace tona::gpu::ministral3 {

constexpr int kM3PrefillChunk = 512;

struct WeightView {
    const void* ptr = nullptr;
    uint32_t type = 0;
    int64_t in = 0, out = 0, row_bytes = 0;
};

struct LayerWeights {
    const float* attn_norm = nullptr;
    WeightView q, k, v, o;
    WeightView qkv{};  // non-null when q, k, v share type and are uploaded contiguously
    WeightView qk{};   // non-null when q, k share type (and v differs) and are uploaded contiguously
    const float* ffn_norm = nullptr;
    WeightView gate, up, down;
    WeightView gate_up{};  // non-null when gate and up share type and are uploaded contiguously
};

class Forward {
public:
    Forward(const Mistral3Model& m, int64_t max_ctx);
    ~Forward();
    Forward(const Forward&) = delete;
    Forward& operator=(const Forward&) = delete;

    // Run n tokens starting at pos_, returning logits for the last n_logits tokens (0 <= n_logits <= n).
    void run(const int32_t* tokens, int n, int n_logits, float* logits_out);
    void reset() { pos_ = 0; }
    void set_pos(int64_t p) { pos_ = p; }
    int64_t pos() const { return pos_; }
    int64_t max_ctx() const { return max_ctx_; }

    void export_kv(uint8_t* dst, int64_t n_pos) const;
    void import_kv(const uint8_t* src, int64_t n_pos);
    size_t kv_row_bytes() const;
    size_t vram_bytes() const { return vram_bytes_; }

    static size_t weight_bytes(const Mistral3Model& m);
    static size_t kv_row_bytes(const Mistral3Hparams& h);

private:
    void upload_weights();
    void alloc_kv_and_scratch();
    void run_narrow(const int32_t* tokens, int n, int n_logits, float* logits_out);
    void upload_token_emb(int32_t tok, bool single);
    void launch_graph_step(int idx, int splits, int64_t cur_pos, bool single);
    void run_wide(const int32_t* tokens, int n, int n_logits, float* logits_out);
    void emit_decode_step(int splits, bool with_head, const int64_t* pos_dev, int64_t cur_pos) const;
    void emit_decode_attn(const LayerWeights& L, size_t l, bool fused_prev_add, int splits, const int64_t* pos_dev,
                          int64_t cur_pos) const;
    void emit_decode_ffn(const LayerWeights& L) const;
    void ensure_graph(int idx, int splits);
    void mv(const WeightView& w, const float* x, float* y, bool use_xq) const;
    void proj_wide(const WeightView& w, const _Float16* x16, float* y, int nt) const;

    const Mistral3Model& m_;
    const Mistral3Hparams& h_;
    int64_t max_ctx_ = 0;
    int64_t pos_ = 0;
    size_t vram_bytes_ = 0;
    hipStream_t st_ = nullptr;
    bool use_graph_ = true;
    bool tables_warm_ = false;
    hipGraphExec_t graph_exec_[2] = {nullptr, nullptr};  // [0]: splits=1, [1]: splits=kM3AttnSplits

    uint8_t* w_arena_ = nullptr;
    const float* out_norm_ = nullptr;
    WeightView lm_head_{};
    std::vector<LayerWeights> layers_;
    double* inv_freq_dev_ = nullptr;
    int64_t* pos_dev_ = nullptr;

    // FP16 KV caches: [n_layer][max_ctx * n_kv * hd] each for K and V
    _Float16* kv_buf_ = nullptr;
    std::vector<_Float16*> kc_, vc_;

    // Scratch buffers (sized for kM3PrefillChunk)
    float *x_ = nullptr, *xn_ = nullptr, *qkv_ = nullptr, *q_ = nullptr, *k_ = nullptr, *v_ = nullptr;
    float *attn_o_ = nullptr, *gu_ = nullptr, *g_ = nullptr, *u_ = nullptr, *act_ = nullptr, *logits_ = nullptr;
    float *part_o_ = nullptr, *part_m_ = nullptr, *part_s_ = nullptr;
    _Float16* x16_ = nullptr;
    int8_t* xq_buf_ = nullptr;
    Q8Meta* xq_meta_ = nullptr;

    // Pinned host staging for single-token decode (embedding + position scalar)
    float* host_emb_pin_ = nullptr;
    int64_t* host_pos_pin_ = nullptr;
    std::vector<float> host_emb_;
};

}  // namespace tona::gpu::ministral3
