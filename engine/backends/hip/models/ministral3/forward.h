// HIP forward engine for mistral3 (Ministral 3 14B Instruct): resident weights in one VRAM arena, FP16 KV caches,
// int8-quantized matvec decode, and WMMA gemm_q wide prefill.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "backends/hip/kernels/matvec/matvec.h"
#include "models/ministral3/ministral3.h"

namespace tona::gpu::ministral3 {

constexpr int kM3PrefillChunk = 2048;

struct WeightView {
    const void* ptr = nullptr;
    uint32_t type = 0;
    int64_t in = 0, out = 0, row_bytes = 0;
};

struct LayerWeights {
    const float* attn_norm = nullptr;
    WeightView q, k, v, o;
    const float* ffn_norm = nullptr;
    WeightView gate, up, down;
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
    void run_narrow_legacy(int64_t cur_pos, bool want_logits);
    void record_decode_step(int64_t cur_pos, const int64_t* pos_dev, bool with_logits);
    void ensure_decode_graph();
    void stage_decode_input(int32_t token, bool with_pos);
    void fetch_logits_pinned(float* dst) const;
    void run_decode_one(int32_t token, float* logits_out);
    void run_wide_layer(uint32_t l, int n);
    void run_wide(const int32_t* tokens, int n, int n_logits, float* logits_out);
    void mv(const WeightView& w, const float* x, float* y, bool use_xq) const;
    void proj_wide(const WeightView& w, const _Float16* x16, float* y, int nt) const;
    void proj_fp8_prequant(const WeightView& w, float* y, int nt) const;
    void proj_fp8_qkv(const LayerWeights& L, int nt) const;
    void proj_prefill(const WeightView& w, float* y, int nt, bool allow_fp8) const;

    const Mistral3Model& m_;
    const Mistral3Hparams& h_;
    int64_t max_ctx_ = 0;
    int64_t pos_ = 0;
    size_t vram_bytes_ = 0;
    hipStream_t st_ = nullptr;
    int prefill_chunk_ = kM3PrefillChunk;
    bool fp8_on_ = false;
    bool fp8_out_ = false;
    bool graph_on_ = false;
    bool decode_warm_ = false;
    size_t w8_bytes_ = 0;

    uint8_t* w_arena_ = nullptr;
    const float* out_norm_ = nullptr;
    WeightView lm_head_{};
    std::vector<LayerWeights> layers_;
    double* inv_freq_dev_ = nullptr;

    // FP16 KV caches: [n_layer][max_ctx * n_kv * hd] each for K and V
    _Float16* kv_buf_ = nullptr;
    std::vector<_Float16*> kc_, vc_;

    // Scratch buffers (sized for prefill_chunk_)
    float *x_ = nullptr, *xn_ = nullptr, *q_ = nullptr, *k_ = nullptr, *v_ = nullptr;
    float *attn_o_ = nullptr, *g_ = nullptr, *u_ = nullptr, *act_ = nullptr, *logits_ = nullptr;
    float *part_o_ = nullptr, *part_m_ = nullptr, *part_s_ = nullptr;
    _Float16* x16_ = nullptr;
    uint8_t *x8_ = nullptr, *w8_ = nullptr;
    float *sx_ = nullptr, *sw_ = nullptr;
    int8_t* xq_buf_ = nullptr;
    Q8Meta* xq_meta_ = nullptr;
    int64_t* pos_dev_ = nullptr;
    float* host_emb_pin_ = nullptr;
    int64_t* host_pos_pin_ = nullptr;
    float* host_logits_pin_ = nullptr;
    hipGraphExec_t decode_graph_ = nullptr;
    std::vector<float> host_emb_;
};

}  // namespace tona::gpu::ministral3
