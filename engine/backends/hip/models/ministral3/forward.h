// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// HIP forward engine for mistral3 (Ministral 3 14B Instruct): resident weights in one VRAM arena, FP16 KV caches,
// int8-quantized matvec decode, and WMMA gemm_q wide prefill.
#pragma once

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

#include "backends/hip/kernels/matvec/matvec.h"
#include "backends/hip/platform/guarded_copy.h"
#include "core/image_rows.h"
#include "core/memory/state_block.h"
#include "models/ministral3/kv_format.h"
#include "models/ministral3/ministral3.h"
#include "models/ministral3/vram_geometry.h"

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
    bool set_image_rows(const backend::ImageRows* rows) {
        if (rows && rows->width != static_cast<int>(h_.d)) return false;
        image_rows_ = rows;
        return true;
    }
    bool has_image_rows() const { return image_rows_ != nullptr; }
    void reset() { pos_ = 0; }
    // Test only: the residual after every layer of each width-1 pass is appended to `rows` (d floats per layer); the
    // decode graph is off, since a copy cannot be captured
    void set_residual_tap(std::vector<std::vector<float>>* rows) { tap_ = rows, graph_on_ = graph_on_ && !rows; }
    // Test only: in the wide pass of layer `layer`, the FP8 input row `row` of the attention projections gets its scale
    // multiplied by `scale`, or is zeroed (`skip`: a row that was not converted)
    struct Fp8Fault {
        int layer = -1, row = 0;
        float scale = 1.0f;
        bool skip = false;
    };
    void set_fp8_fault(const Fp8Fault& f) { fp8_fault_ = f; }
    bool fp8_active() const { return fp8_on_; }
    // After a tapped pass: the residual after the attention of each layer
    std::vector<std::vector<float>> take_mid() { return std::exchange(tap_mid_, {}); }
    struct FfnTaps {
        std::vector<std::vector<float>> gate, up, down;
    };
    FfnTaps take_ffn() {
        return {std::exchange(tap_gate_, {}), std::exchange(tap_up_, {}), std::exchange(tap_down_, {})};
    }
    void set_pos(int64_t p) { pos_ = p; }
    int64_t pos() const { return pos_; }
    int64_t max_ctx() const { return max_ctx_; }
    // The rows of the one KV buffer this conversation owns: [row0, row0 + rows) of every layer
    // (core/memory/kv_regions.h). Position p lives in row row0 + p; a pass that would end beyond `rows` throws before
    // it writes anything, because the rows after the region belong to another conversation. The default is the whole
    // buffer.
    void set_region(int64_t row0, int64_t rows);
    // The cache of all layers is one allocation, never freed (kv_buf_ or kv8_): the page reader borrows it between
    // passes (Backend::lend_scratch) while the used rows wait in host memory
    // The live rows of the conversations (spans of rows) of the block, to host memory and back; the block is one piece
    // of sections (the layers' planes), so there are no bytes without an owner
    size_t kv_saved_bytes(const std::vector<backend::RowSpan>& live) const;
    void kv_block_save(uint8_t* host, const std::vector<backend::RowSpan>& live) const;
    void kv_block_load(const uint8_t* host, const std::vector<backend::RowSpan>& live);
    void* kv_block() const { return kv8_ ? static_cast<void*>(kv8_) : static_cast<void*>(kv_buf_); }
    size_t kv_block_bytes() const {
        return kv8_ ? (size_t)h_.n_layer * (size_t)kv8_layer_bytes_
                    : (size_t)h_.n_layer * 2 * (size_t)max_ctx_ * h_.n_head_kv * h_.head_dim * sizeof(_Float16);
    }
    int64_t region_row0() const { return row0_; }
    int64_t region_rows() const { return region_rows_; }
    // Copies `rows` rows of every layer from row `from` down to row `to` (to < from) inside the buffer
    void move_rows(int64_t from, int64_t to, int64_t rows);

    // Through the bounce ring of GuardedCopy; `relief` gives the host memory back when a copy stalls (then CopyStalled)
    void export_kv(uint8_t* dst, int64_t n_pos, const GuardedCopy::Relief& relief) const;
    std::vector<GuardedCopy::Region> kv_regions(uint8_t* host, int64_t n_pos) const;
    void import_kv(const uint8_t* src, int64_t n_pos);
    // Planes as export_kv lays them out (int8: one per layer, K, V and scales of a position; else K and V per layer):
    // bytes of one position, and rows [row0, row0 + rows) of one plane to dst
    std::vector<size_t> kv_plane_bytes() const;
    void export_kv_rows(size_t plane, size_t row0, size_t rows, uint8_t* dst) const;
    size_t kv_row_bytes() const { return kv_row_bytes(h_); }
    size_t vram_bytes() const { return vram_bytes_; }
    int prefill_chunk() const { return prefill_chunk_; }

    static size_t weight_bytes(const Mistral3Model& m);
    static size_t kv_row_bytes(const Mistral3Hparams& h) { return (size_t)tona::ministral3::kv_bytes_per_position(h); }
    bool kv_int8() const { return kv8_ != nullptr; }  // the cache is quantized rows (8 or 4 bit)
    tona::kv8::StateFormat kv_state_format() const { return kv_fmt_; }
    tona::kv8::RowFormat kv_row_format() const { return tona::kv8::row_format_of(kv_fmt_); }
    void rope_and_store(uint32_t l, int n, int64_t pos, const int64_t* pos_dev);
    static tona::ministral3::BufferShape shape_of(const Mistral3Hparams& h) {
        return {h.d, h.n_head, h.n_head_kv, h.head_dim, h.d_ff, h.n_rot, h.n_layer, h.vocab};
    }
    static size_t fp8_weight_scratch_bytes(const Mistral3Hparams& h) {
        return (size_t)tona::ministral3::hip_fp8_weight_scratch_bytes(shape_of(h));
    }
    static size_t scratch_per_token_bytes(const Mistral3Hparams& h, bool fp8) {
        return (size_t)tona::ministral3::hip_scratch_per_token_bytes(shape_of(h), fp8);
    }
    static size_t scratch_bytes(const Mistral3Hparams& h, int chunk, bool fp8) {
        return (size_t)tona::ministral3::hip_scratch_bytes(shape_of(h), chunk, fp8);
    }

private:
    void release() noexcept;
    void upload_weights();
    void alloc_kv_and_scratch();
    void run_narrow(const int32_t* tokens, int n, int n_logits, float* logits_out);
    void run_narrow_legacy(int64_t cur_pos, bool want_logits);
    void record_decode_step(int64_t cur_pos, const int64_t* pos_dev, bool with_logits);
    void ensure_decode_graph();
    void stage_decode_input(int32_t token, bool with_pos);
    void fill_token_emb(int32_t token, float* dst) const;
    void fetch_logits_pinned(float* dst) const;
    void run_decode_one(int32_t token, float* logits_out);
    void run_wide_attn(uint32_t l, int n);
    void run_wide_ffn(uint32_t l, int n);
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
    int attn_splits_ = 32;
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
    uint8_t* kv8_ = nullptr;  // int8 cache of every layer, [layer][max_ctx][row_bytes]; null: F16 in kc_ and vc_
    int64_t kv8_layer_bytes_ = 0;
    tona::kv8::StateFormat kv_fmt_ = tona::kv8::StateFormat::F16;
    uint8_t* kv8_layer(uint32_t l) const { return kv8_ ? kv8_ + (int64_t)l * kv8_layer_bytes_ : nullptr; }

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
    std::map<int64_t, hipGraphExec_t> decode_graphs_;  // by region start: the graph holds the cache pointers
    int64_t row0_ = 0, region_rows_ = 0;
    int64_t kv8_row_bytes_ = 0;
    // The cache pointers of the current region
    _Float16* kc(uint32_t l) const { return kc_[l] + (size_t)row0_ * h_.n_head_kv * h_.head_dim; }
    _Float16* vc(uint32_t l) const { return vc_[l] + (size_t)row0_ * h_.n_head_kv * h_.head_dim; }
    uint8_t* kv8_at(uint32_t l) const { return kv8_ ? kv8_layer(l) + row0_ * kv8_row_bytes_ : nullptr; }
    std::vector<std::vector<float>>* tap_ = nullptr;
    std::vector<std::vector<float>> tap_mid_;  // the residual after the attention of each layer, same order
    std::vector<std::vector<float>> tap_gate_, tap_up_, tap_down_;  // gate, up and down output of each layer
    void tap_vec(const float* p, int n, std::vector<std::vector<float>>& dst) const;
    Fp8Fault fp8_fault_;
    enum class TapStage { Mid, GateUp, Down };
    void tap_at(TapStage stage, int n);  // no-op unless set_residual_tap is on
    void tap_wide(bool layer_end, int n);
    void fault_fp8_row(uint32_t l, int n, int row_len);  // test hook, see set_fp8_fault  // wide pass: [n x d] after
                                                         // the attention (false) or after the layer (true)
    void tap_residual();
    std::vector<float> copy_x() const;
    std::vector<float> host_emb_;
    const backend::ImageRows* image_rows_ = nullptr;
};

}  // namespace tona::gpu::ministral3
