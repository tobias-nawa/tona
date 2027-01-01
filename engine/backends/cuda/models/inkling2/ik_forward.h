// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Forward pass of Inkling-2-Mini on the CUDA backend: one token at a time through the visit list of the model module
// (Inkling2Hparams::schedule), every block a kernel of kernels/ik_*.h. Built for correctness first: all launches on the
// default stream, no CUDA graphs, the weights uploaded on first use, F16 KV cache. Returns the logits like the CPU
// oracle (ref::Inkling2Oracle) and fills the same trace.
#pragma once
#include <cstdint>
#include <memory>
#include <vector>

#include "backends/cuda/kv/kv_plane_widths.h"
#include "core/image_rows.h"
#include "core/memory/state_block.h"
#include "models/inkling/inkling2_loop.h"
#include "models/inkling/vram_constants.h"
#include "models/ref/ref.h"

namespace tona::cuda {

constexpr int kIkDefaultPass = tona::inkling::kCudaFullCardPass;  // the pass of a card that keeps every expert
constexpr int kIkMaxPass = tona::inkling::kCudaDefaultPass;  // tokens of one forward pass (the prefill chunk), default
constexpr int kIkWidestPass = 4096;                          // upper bound of the widest pass (TONA_IK_MAX_PASS)

struct IkForwardFlags {
    int wddm_flush_stride = 0;  // >0 under a display watchdog: flush the stream every N visits of a wide pass
    bool defer_kv = false;      // the global caches start small; IkForward::resize_kv gives them their size
    bool dense_fp8 = true;      // may make the FP8 attention copies (when every expert is resident and the card can)
    int ring_parts = 1;         // parts per layer of the host-expert ring the plan reserved bytes for (a lower limit)
};

class IkForward {
public:
    // max_ctx: positions of the global layers' KV cache; vram_experts < 0 keeps all experts in VRAM
    IkForward(const Inkling2LoopModel& m, int64_t max_ctx, int max_pass = kIkMaxPass, int vram_experts = -1,
              std::vector<int> vram_experts_by_layer = {}, IkForwardFlags flags = {});
    ~IkForward();
    IkForward(const IkForward&) = delete;
    IkForward& operator=(const IkForward&) = delete;

    // The logits [vocab] (rows beyond the tokenizer's vocabulary are -inf); the trace as ref::Inkling2Oracle::step
    std::vector<float> step(int32_t token, ref::Trace* trace = nullptr);
    // A pass of n tokens from pos(); force_wide keeps small prefill cuts on the same Tensor-Core path as full chunks.
    void forward(const int32_t* tokens, int n, int n_log, float* out, bool force_wide = false);
    void set_image_rows(const backend::ImageRows* rows);
    const backend::ImageRows* image_rows() const;
    int64_t pos() const;
    int64_t max_ctx() const;
    int max_pass() const;  // the widest pass: the prefill chunk
    void reset();
    void recover();
    void prof_clear();        // forgets the timings so far (TONA_IK_PROF): a profile of the steps that follow
    void set_pos(int64_t p);  // back to an earlier position (the caches of later positions are stale)
    // The rows [row0, row0 + rows) of the global caches that the conversation that runs owns
    // (core/memory/kv_regions.h): position p lives in row row0 + p, and a pass that would end beyond `rows` throws
    // before it writes. The graphs are kept per first row. move_rows: rows [from, from + rows) down to `to`.
    void set_region(int64_t row0, int64_t rows);
    int64_t region_rows() const;
    void move_rows(int64_t from, int64_t to, int64_t rows);
    // The live state to and from host memory (state_bytes()), when another conversation takes the device buffers
    void export_live(uint8_t* host) const;
    void import_live(const uint8_t* host);
    // Uploads every weight and runs one token (then reset), so a lack of memory shows at the start
    void warm();
    // defer_kv: the global caches start with the rows the warm-up passes need; resize_kv gives them their size once
    // everything else is allocated and the free memory is measured (the graphs are dropped: capture them again)
    void warm_graphs();        // captures the graphs of decode, verify and prefill chunks (after resize_kv again)
    void prepare_snapshots();  // allocates the save and history-mark buffers now
    void seal();               // from here no request allocates: a shape without a graph runs eagerly
    uint64_t allocs_since_seal() const;
    int64_t kv_rows() const;          // positions the global caches hold now
    std::string work_report() const;  // every work buffer of 1 MiB or more by name, for the plan formula
    size_t work_bytes() const;        // the scratch vectors, quantized inputs, work lists and FP8 copies held now
    size_t kv_bytes_held() const;
    void resize_kv(int64_t rows);
    // The global caches of all visits lie in one block (what the page reader may borrow between passes); its rows
    // below `rows` go to host RAM and come back to the same addresses. False: no room in host RAM, nothing was taken.
    void* kv_block() const;
    size_t kv_block_bytes() const;
    bool save_kv_block(const std::vector<tona::backend::RowSpan>& live, std::vector<uint8_t>& host) const;
    void restore_kv_block(const std::vector<tona::backend::RowSpan>& live, std::vector<uint8_t>& host);

    // The state of a sequence besides the global KV caches (convolution histories, rings of the local layers) and the
    // global caches by position. A save point lives on the device; export and import move it through the host.
    size_t state_bytes() const;
    size_t kv_row_bytes() const;  // per position, all global visits, K and V
    void save();
    void restore();
    void export_saved(uint8_t* host) const;
    void import_saved(const uint8_t* host);
    // The global caches as planes of the saved conversation (kv_pieces.h): K then V of every global visit, or one int8
    // row each
    std::vector<KvPlane> kv_planes() const;
    // The convolution histories only, to roll a pass back: mark before it, rewind after it, or commit_hist(m) to
    // restore the exact histories after m accepted tokens of the last narrow pass without re-running the forward pass.
    void mark_hist();
    void rewind_hist();
    void commit_hist(int m);

    // Target feature taps for DSpark drafting: call before warm() with the visit indices (0..n_visits, where n_visits
    // is the post-output_norm hidden state). After forward(), feat_dev() holds [n][n_taps][d] floats on device.
    void set_feat_taps(std::vector<int64_t> taps);
    const float* feat_dev() const;
    // The features of the last narrow pass (decode or verify rows) are what the next draft() injects: they belong to
    // the conversation that ran the pass, so a turn change in front of the draft() carries them along. Wide passes
    // (prefill chunks) inject at once and leave nothing. [int rows][rows][taps][d] floats.
    size_t feat_bytes() const;
    void export_feat(uint8_t* host) const;
    void import_feat(const uint8_t* host);
    const void* lm_head_buf() const;  // opaque pointer to DevBuf of output.weight in VRAM
    uint32_t lm_head_type() const;
    void* stream_raw() const;  // cudaStream_t
    size_t host_bytes() const;
    int vram_experts() const;

    struct Impl;

private:
    std::unique_ptr<Impl> p_;
};

}  // namespace tona::cuda
