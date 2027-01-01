// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA forward pass for mistral3 (Ministral 3 14B Instruct): single-arena VRAM weights, per-layer FP16 KV cache,
// CUDA-Graph-captured single-token decode, width-invariant batched decode (nb = 1..8), and Tensor-Core FlashAttention-2
// + on-the-fly quantized Tensor-Core GEMM prefill.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/dequant_q8.h"
#include "backends/cuda/kv/kv_plane_widths.h"
#include "backends/cuda/models/ministral3/work_shapes.h"
#include "core/image_rows.h"
#include "core/memory/state_block.h"
#include "models/ministral3/ministral3.h"

namespace tona::cuda::ministral3 {

struct WeightView {
    const uint8_t* ptr = nullptr;
    uint32_t type = 0;
    int in = 0;
    int out = 0;
    int64_t row_bytes = 0;
};

struct LayerWeights {
    const float* attn_norm = nullptr;
    const float* ffn_norm = nullptr;
    WeightView q, k, v, o, gate, up, down;
};

class Forward {
public:
    Forward(const Mistral3Model& m, int64_t max_ctx, int prefill_chunk = kM3PrefillChunk, bool use_fp8 = false,
            int attn_splits = 16, int wddm_flush_stride = 0);
    ~Forward();
    Forward(const Forward&) = delete;
    Forward& operator=(const Forward&) = delete;

    void reset();
    void set_pos(int64_t p) { pos_ = p; }
    int64_t pos() const { return pos_; }
    int64_t max_ctx() const { return max_ctx_; }
    int prefill_chunk() const { return prefill_chunk_; }
    size_t vram_bytes() const { return vram_bytes_; }
    size_t kv_row_bytes() const { return kv_row_bytes(h_); }

    static size_t kv_row_bytes(const Mistral3Hparams& h);
    static size_t plan_row_bytes(const Mistral3Hparams& h);
    bool kv_int8() const { return kv8_ != nullptr; }  // the cache is quantized rows (8 or 4 bit)
    tona::kv8::StateFormat kv_state_format() const { return kv_fmt_; }
    tona::kv8::RowFormat kv_row_format() const { return tona::kv8::row_format_of(kv_fmt_); }
    static size_t weight_bytes(const Mistral3Model& m);

    void run(const int32_t* tokens, int n, int n_logits, float* logits_out);
    bool set_image_rows(const backend::ImageRows* rows) {
        if (rows && rows->width != static_cast<int>(h_.d)) return false;
        image_rows_ = rows;
        return true;
    }
    bool has_image_rows() const { return image_rows_ != nullptr; }
    // The cache as planes of the saved conversation (kv_pieces.h): K then V of every layer, or one int8 row per layer
    std::vector<KvPlane> kv_planes() const;
    // The rows of the one KV buffer this conversation owns: [row0, row0 + rows) of every layer
    // (core/memory/kv_regions.h). Position p lives in row row0 + p; a pass that would end beyond `rows` throws before
    // it writes anything, because the rows after the region belong to another conversation. The default is the whole
    // buffer.
    void set_region(int64_t row0, int64_t rows);
    int64_t region_row0() const { return row0_; }
    int64_t region_rows() const { return region_rows_; }
    // Copies `rows` rows of every layer from row `from` down to row `to` (to < from) inside the buffer
    void move_rows(int64_t from, int64_t to, int64_t rows);

    void export_kv(uint8_t* dst, int64_t n_pos) const;
    void import_kv(const uint8_t* src, int64_t n_pos, bool mapped = false);
    void export_kv_rows(size_t plane, size_t row0, size_t rows, uint8_t* dst) const;
    // The cache is the whole state of a chat, in one allocation: what the page reader may borrow between passes. The
    // rows of the live spans are live; the copy goes to host RAM and comes back to the same addresses.
    void* kv_block() const { return kv_arena_.raw(); }
    size_t kv_block_bytes() const { return kv_arena_.bytes(); }
    const tona::backend::StateBlock& kv_state_block() const { return kv_block_; }
    bool save_kv_block(const std::vector<tona::backend::RowSpan>& live, std::vector<uint8_t>& host) const;
    void restore_kv_block(const std::vector<tona::backend::RowSpan>& live, std::vector<uint8_t>& host);

private:
    void alloc_and_upload_weights();
    void alloc_buffers();
    void register_kv_block();
    void emit_norm_q8(const float* src, const float* w, int nb);
    void emit_add_norm_q8(float* res, const float* add, const float* w, int nb);
    void emit_decode_step(int nb, const int64_t* pos_dev, int64_t pos0, int n_logits);
    void ensure_decode_graph();
    void run_decode_one(int32_t tok, int n_logits, float* logits_out);
    void run_narrow_batch(const int32_t* tokens, int n, int n_logits, float* logits_out);
    void run_wide(const int32_t* tokens, int n, int n_logits, float* logits_out);
    void mv(const WeightView& w, const float* xf, float* y, int nb);
    void rope_and_store(uint32_t l, int n, int64_t pos, const int64_t* pos_dev);
    void prefill_kv(uint32_t l, int64_t n_cells, const __half*& k, const __half*& v);
    uint8_t* kv8_layer(uint32_t l) const { return kv8_ + static_cast<size_t>(l) * kv8_layer_bytes_; }
    void gemm_wide(const WeightView& w, const __half* x16, float* y, int nt);
    void gemm_wide_fp8(const WeightView& w, const uint8_t* x8, const float* sx, float* y, int nt);

    const Mistral3Model& m_;
    const Mistral3Hparams& h_;
    int64_t max_ctx_ = 0;
    int prefill_chunk_ = kM3PrefillChunk;
    bool use_fp8_ = false;
    int attn_splits_ = 16;
    int wddm_flush_stride_ = 0;
    int64_t pos_ = 0;
    size_t vram_bytes_ = 0;
    bool wide_types_ok_ = false;
    cudaStream_t st_ = nullptr;
    std::map<int64_t, cudaGraphExec_t> dec_graphs_;  // by region start: the graph holds the cache pointers
    int64_t row0_ = 0, region_rows_ = 0;
    size_t kv8_row_bytes_ = 0;
    // The cache pointers of the current region
    __half* kc(uint32_t l) const { return kc_[l] + static_cast<size_t>(row0_) * h_.n_head_kv * h_.head_dim; }
    __half* vc(uint32_t l) const { return vc_[l] + static_cast<size_t>(row0_) * h_.n_head_kv * h_.head_dim; }
    uint8_t* kv8_at(uint32_t l) const {
        return kv8_ ? kv8_layer(l) + static_cast<size_t>(row0_) * kv8_row_bytes_ : nullptr;
    }

    DevBuf weight_arena_;
    DevBuf kv_arena_;
    tona::backend::StateBlock kv_block_{0};  // what kv_arena_ holds and how each part is saved
    DevBuf kv_scratch_;                      // int8 cache only: F16 K and V of one layer for the prefill attention
    uint8_t* kv8_ = nullptr;  // int8 rows of every layer, [layer][max_ctx][row_bytes]; null: F16 in kc_ and vc_
    size_t kv8_layer_bytes_ = 0;
    tona::kv8::StateFormat kv_fmt_ = tona::kv8::StateFormat::F16;
    DevBuf inv_freq_dev_;
    DevBuf pos_dev_;
    DevBuf x_, xn_, q_, k_, v_, attn_o_, g_, u_, act_, logits_;
    DevBuf x16_, xq_, xq_meta_;
    DevBuf w_scratch_, w_scale_, x8_, x_scale_;
    DevBuf part_o_, part_m_, part_s_;
    PinnedBuf host_emb_, host_pos_, host_logits_;

    std::vector<LayerWeights> layers_;
    std::vector<__half*> kc_, vc_;
    const float* out_norm_ = nullptr;
    WeightView lm_head_;
    const backend::ImageRows* image_rows_ = nullptr;
};

}  // namespace tona::cuda::ministral3
