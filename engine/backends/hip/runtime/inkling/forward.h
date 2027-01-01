// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Forward pass of Inkling-2-Mini (model/inkling2_loop.h) on the GPU, version 1: one kernel per step, activations in
// F32 (F16 inputs of the GEMMs in a chunk), KV caches in F32, all weights resident in VRAM (the embedding stays on the
// host). Decode runs one token per call, the prompt a chunk of tokens per call, layer by layer: a visit's operations
// take all tokens of the chunk, the per-token state (block states, messages) lives in arrays indexed by token. Visit
// list, state per visit, block states, loop messages and controllers follow the CPU oracle (cpu/ref_inkling2_loop.cpp),
// the arithmetic is the same; the experts the router picked are read back to the host (one synchronization per visit).
// Written for correctness against the oracle first; the program for speed (graph or megakernel) replaces the host loop
// later.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <vector>

#include "backends/hip/platform/guarded_copy.h"
#include "backends/hip/runtime/inkling/pick_counts.h"
#include "backends/hip/runtime/inkling/read_counts.h"
#include "backends/hip/runtime/inkling/weights.h"
#include "base/env.h"
#include "core/backend_types.h"
#include "core/image_rows.h"
#include "core/memory/state_block.h"
#include "models/inkling/inkling2_loop.h"
#include "models/inkling/vram_constants.h"
#include "models/kv_int8.h"

// The HIP types by name only: the test and the server include this header in plain C++ units
struct ihipStream_t;
struct ihipEvent_t;
struct hipGraphExec;
namespace tona::gpu {
struct Q8Meta;
}

namespace tona::gpu::inkling {

class DSpark;
class Prof;
struct ExpertGroup;

class Forward {
public:
    // The context a Forward may take: `planned` positions at most. With reserve_bytes > 0 the caches are sized from the
    // memory the card still has once the weights and buffers are loaded (free - reserve_bytes), so a wrong estimate in
    // the plan cannot fill the card; max_ctx() then reports what was given.
    struct CtxLimit {
        explicit CtxLimit(int64_t planned_positions, int64_t reserve = 0)
            : planned(planned_positions), reserve_bytes(reserve) {}
        int64_t planned;
        int64_t reserve_bytes;
    };

    // Tokens of one prompt chunk; also the cells a local layer's ring holds beyond its window
    static constexpr int kChunk = tona::inkling::kHipPromptChunk;

    // Called with a named intermediate (the oracle's trace names: Qcur, Kcur, Vcur, Rcur, attn_out, ffn_inp, ffn_out,
    // l_out, result_norm) and the visit slot, for the last token of a call; only when set
    using Tap = std::function<void(const char* name, uint32_t slot, const std::vector<float>& values)>;

    // ctx: positions of the global layers' caches; drafter: optional DSpark GGUF; vram_experts: per-layer count of
    // experts kept in VRAM (empty: all experts in VRAM, fast path); chunk: prompt chunk width (1024 or 2048);
    // fp8_core: cache looped core dense weights in FP8 for prefill
    Forward(const Inkling2LoopModel& m, CtxLimit ctx, const Gguf* drafter = nullptr, std::vector<int> vram_experts = {},
            int chunk = kChunk, bool fp8_core = false);
    ~Forward();
    Forward(const Forward&) = delete;
    Forward& operator=(const Forward&) = delete;
    int chunk() const { return chunk_; }
    int64_t max_ctx() const { return max_ctx_; }

    // One token at the next position; returns the logits [vocab] (-inf beyond the tokenizer's vocabulary)
    const std::vector<float>& step(int32_t token);
    // n tokens from the next position in chunks, without logits; nll (n entries): -log p of tokens[i + 1] after token i
    // (the last entry stays 0), which runs the output head on every row: for quality checks, not for serving
    void prefill(const int32_t* tokens, int n, std::vector<float>* nll = nullptr);
    // Backend::prefill_abort(): asked before each chunk (each token of prefill_by_steps); pos() is then the consumed
    // part
    void set_stop(const std::function<bool()>* stop) { stop_ = stop; }
    void set_image_rows(const backend::ImageRows* rows) { image_rows_ = rows; }
    // n <= kVerify tokens in one pass with the logits of every token [n][vocab]; save() before and restore() after take
    // the state back to the save point (the caches' extra positions are overwritten by the next pass)
    static constexpr int kVerify = 8;
    const std::vector<float>& verify(const int32_t* tokens, int n);
    void save();
    void restore();
    void rollback(int m);
    void reset();
    void set_pos(int64_t pos) { pos_ = pos; }
    // The rows [row0, row0 + rows) of the global caches (the main layers' and the drafter's) that the conversation that
    // runs owns (core/memory/kv_regions.h): position p lives in row row0 + p, and a pass that would end beyond `rows`
    // throws before it writes, because the rows after the region belong to another conversation. The default is the
    // whole cache. The decode and verify graphs hold the cache pointers: each first row has its own set.
    void set_region(int64_t row0, int64_t rows);
    int64_t region_rows() const { return region_rows_; }
    // Rows [from, from + rows) of every global cache down to `to` (to < from), for a lone owner that moves down
    void move_rows(int64_t from, int64_t to, int64_t rows);
    // Prompt-end state (conv histories + local window rings + optional DSpark state) and global KV export/import
    size_t state_bytes() const;
    size_t kv_row_bytes() const;
    // Through the bounce ring of GuardedCopy; `relief` gives the host memory back when a copy stalls (then CopyStalled)
    void export_state(uint8_t* host, const GuardedCopy::Relief& relief) const;
    void import_state(const uint8_t* host);
    // The target features of the last pass, which the next draft() injects into the drafter: they belong to the
    // conversation that ran the pass, so a turn change in between carries them along (not part of a saved state)
    size_t feat_bytes() const;
    void export_feat(uint8_t* host) const;
    void import_feat(const uint8_t* host);
    void export_kv(uint8_t* host, int64_t n_pos, const GuardedCopy::Relief& relief) const;
    // Device buffer and bytes of one position of every plane export_kv writes (a global layer's K and V, or its int8
    // cache, then the drafter's), in its order; rows [row0, row0 + rows) of one plane to `host`
    std::vector<std::pair<const uint8_t*, size_t>> kv_planes() const;
    void export_kv_rows(size_t plane, size_t row0, size_t rows, uint8_t* host) const;
    void import_kv(const uint8_t* host, int64_t n_pos);
    // The pieces of state and of the first n_pos rows of the global caches (host side in export order) for one pipeline
    std::vector<GuardedCopy::Region> state_regions(uint8_t* host) const;
    std::vector<GuardedCopy::Region> kv_regions(uint8_t* host, int64_t n_pos) const;
    bool has_dspark() const { return dspark_ != nullptr; }
    void draft(int m, int32_t last_tok, const float* anchor_emb, int nb, std::vector<int32_t>& tokens,
               std::vector<float>& probs);
    int64_t pos() const { return pos_; }
    size_t vram_bytes() const;
    // The global layers' K and V (or int8) planes of the main model are slices of this one block, never freed: the
    // page reader borrows it between passes (Backend::lend_scratch) while the used rows wait in host memory
    void* kv_block() const { return kv_block_; }
    size_t kv_block_bytes() const { return kv_block_floats_ * sizeof(float); }
    void kv_block_clear();
    // The live rows of the conversations (spans of rows) in the block, in host memory and back; the pieces and their
    // rules are listed at the start (kv_state_), so a plane that is not listed stops the start
    size_t kv_saved_bytes(const std::vector<backend::RowSpan>& live) const;
    void kv_block_save(uint8_t* host, const std::vector<backend::RowSpan>& live);
    void kv_block_load(const uint8_t* host, const std::vector<backend::RowSpan>& live);
    // what the driver holds for the weights, the buffers and caches, and the drafter, each hipMalloc rounded up to its
    // granule (device_arena.h), and the allocations behind them
    struct ArenaTotals {
        size_t weights = 0, main = 0, drafter = 0, allocations = 0;
        size_t tails = 0;  // the unused rest of each arena's last block, in the card figure above but in no buffer
    };
    ArenaTotals arena_totals() const;
    size_t host_bytes() const { return w_.host_bytes; }
    int vram_experts() const { return w_.vram_experts; }
    // Expert reads so far, by where the expert lives (read_counts.h); reads the device table, so call it between passes
    ReadTotals read_totals() { return reads_.totals(); }
    void set_tap(Tap t) { tap_ = std::move(t); }
    // Test only: called with the experts the router chose for the last token of every visit, on the fast path too (the
    // graph is off while it is set, since the indices are read back after each router)
    using ExpertTap = std::function<void(const int32_t* experts, int n)>;
    void set_expert_tap(ExpertTap t) {
        expert_tap_ = std::move(t);
        graph_on_ = graph_on_ && !expert_tap_;
    }

    // VRAM the caches and the weights take, for the choice of the context before the weights go up: the weights (all
    // tensors but the embedding), split into routed experts and non-expert weights, the buffers independent of the
    // context (window rings, states, chunk buffers), and the bytes per position of the global layers' caches
    static size_t weight_bytes(const Inkling2LoopModel& m);
    static size_t expert_weight_bytes(const Inkling2LoopModel& m);
    static std::vector<int64_t> layer_expert_weight_bytes(const Inkling2LoopModel& m);
    static int64_t fixed_bytes(const Inkling2LoopModel& m, int chunk = kChunk);
    static int64_t fp8_core_bytes(const Inkling2LoopModel& m);
    static int64_t bytes_per_position(const Inkling2LoopModel& m);

private:
    using Ptr = const float*;
    struct Slot {
        float *hist_k, *hist_v, *hist_o, *hist_f;  // [taps-1][channels]
        _Float16 *K, *V;                           // [ring or max_ctx][n_head_kv x head_dim]; null for an int8 global
        uint8_t* K8 = nullptr;                     // int8 cache of a global visit [max_ctx][kv8::row_bytes] (kv8_)
    };

    // The cache of a global visit from the first row of the region; the ring of a local visit is state, not shifted
    _Float16* kptr(const Slot& s, bool local) const { return local || !s.K ? s.K : s.K + (size_t)row0_ * kv_cells(); }
    _Float16* vptr(const Slot& s, bool local) const { return local || !s.V ? s.V : s.V + (size_t)row0_ * kv_cells(); }
    uint8_t* k8ptr(const Slot& s, bool local) const {
        const size_t row = tona::kv8::row_bytes((int)h_.n_head_kv, (int)h_.head_dim, kv_row_format());
        return local || !s.K8 ? s.K8 : s.K8 + (size_t)row0_ * row;
    }
    size_t kv_cells() const { return (size_t)h_.n_head_kv * h_.head_dim; }
    struct GraphSet {
        hipGraphExec* exec = nullptr;
        hipGraphExec* verify[kVerify + 1] = {};
    };
    static void destroy_set(GraphSet& gs) noexcept;
    std::map<int64_t, GraphSet> graph_sets_;  // the sets of the other first rows
    int64_t row0_ = 0, region_rows_ = 0;
    float* alloc(size_t floats);
    uint8_t* alloc_kv8(size_t cells);  // the int8 cache of one global visit
    size_t kv8_row() const {
        return (size_t)tona::kv8::row_bytes((int)h_.n_head_kv, (int)h_.head_dim, kv_row_format());
    }
    void carve_kv(int64_t max_ctx);  // one allocation for the planes of all global visits (see kv_block())
    float* kv_carve(size_t floats);  // the next slice of it, aligned like an arena slice
    size_t kv_carved_floats_ = 0;
    int kv_planes_ = 0;
    void release() noexcept;
    void alloc_buffers();
    void alloc_slots(int64_t max_ctx);
    int64_t fit_context(const CtxLimit& lim, const Gguf* drafter) const;
    void log_vram_reading(const char* when) const;
    void mv(const DevMat& m, const float* x, float* y);
    void mm(const DevMat& m, const float* x, float* y);
    void note(const char* name, uint32_t slot, const float* p, size_t n);
    void control(const Ctrl& c, float* cur, const float* msg);
    void copy_rows(float* dst, int64_t dst_pitch, const float* src, int64_t src_pitch, int64_t width, int rows);

    struct ChunkDiag;
    enum class Logits { None, Last, All };
    void run(const int32_t* tokens, int n, Logits logits, bool keep_out = true);
    void embed_upload(const int32_t* tokens, int n);
    void embed_image_rows(const int32_t* tokens, int n);
    void embed(const int32_t* tokens, int n);
    // Decode of one token without a host synchronization inside the pass: the experts are chosen on the device and the
    // positions come from a device value, so the pass is one stream of launches that a graph replays
    // (TONA_INKLING_FAST=0 and TONA_INKLING_GRAPH=0 switch the two off)
    const std::vector<float>& decode(int32_t token);
    void decode_body();
    void capture_decode();
    // TONA_DETERMINISTIC=1: a pass of several tokens and a prefill without NLL run the tokens one by one through the
    // decode pass, so every token is computed with the arithmetic of the width-1 pass whatever the width or the cut.
    // TONA_INKLING_DET_STEPS=0 keeps the wide kernels in that mode (to test them). Read once at construction.
    const bool det_steps_ = backend::deterministic() && env::integer("TONA_INKLING_DET_STEPS", 1) != 0;
    std::vector<float> det_rows_;
    float* feat_stage_ = nullptr;
    const std::vector<float>& verify_by_steps(const int32_t* tokens, int n);
    void prefill_by_steps(const int32_t* tokens, int n);
    const std::vector<float>& verify_graph(const int32_t* tokens, int n);
    void verify_dispatch(int n);
    void verify_body();
    void capture_verify(int n);
    void moe_fast(const DevLayer& L);
    void copy_d2d(float* dst, const float* src, size_t n);
    void norm_mixed(const DevLayer& L, uint32_t ip);
    void norm_inputs(const DevLayer& L, bool messages);
    // TONA_INKLING_FUSE: bit mask of the fusions of the decode pass (each one measured on its own)
    static constexpr unsigned kFuseCopies = 1, kFuseCtrl = 2, kFuseCtl2 = 8, kFuseRows = 16, kFuseMix = 32,
                              kFuseTurbo = 128;
    bool messages_ = false, qa_done_ = false, ffn_q8_done_ = false, skip_last_moe_ = false, recording_steps_ = false;
    const int64_t* posp() const { return (decoding_ || verifying_) ? pos_dev_ : nullptr; }
    float* hist_step_ptr(const float* h) const { return recording_steps_ ? hist_steps_ + (h - hist_) : nullptr; }
    void capture_feat(int visit, const float* src);
    uint32_t begin_pass(uint32_t prelude_nb, int64_t bs);
    void loop_passes();
    void layer(uint32_t slot, uint32_t ip, bool messages);
    void layer_ffn_tail(uint32_t slot, const DevLayer& L);
    void layer_ffn_prep(const DevLayer& L, bool messages, bool turbo);
    void attention_inputs(uint32_t ip, bool messages);
    void attention_inputs_msg_fast(const DevLayer& L);
    void attention_inputs_slow(const DevLayer& L, int nq, bool messages);
    bool try_small_mv_batch(const DevLayer& L);
    void attention(uint32_t slot, uint32_t ip);
    void attention_qkvr_fused(const DevLayer& L, Slot& S);
    void attention_qkvr(const DevLayer& L, Slot& S, uint32_t slot);
    void moe(const DevLayer& L, uint32_t slot);
    void moe_decode(const DevLayer& L);
    void moe_batch(const DevLayer& L);
    void mixed_inputs(const DevLayer& L);
    void qkv_matvecs(const DevLayer& L);
    void head(Logits which);
    void head_mix_norm(int first, int n, bool fused);
    void head_rows(int first, int n);
    void head_nll(const int32_t* tokens, int total, int base, int count, float* out);

    const Inkling2LoopModel& m_;
    const Inkling2Hparams& h_;
    Weights w_;
    const std::function<bool()>* stop_ = nullptr;
    const backend::ImageRows* image_rows_ = nullptr;
    int64_t pos_ = 0, max_ctx_;
    int chunk_ = kChunk;
    Tap tap_;
    ExpertTap expert_tap_;
    PickCounts picks_;  // router picks per layer and expert, when TONA_EXPERT_PROFILE_OUT is set
    ReadCounts reads_;  // router picks per weight layer and expert, always: the reads of host RAM (stats)
    std::unique_ptr<Prof> prof_;
    std::unique_ptr<DSpark> dspark_;
    std::vector<Slot> slots_;
    DeviceArena arena_;  // the buffers of alloc(), from large blocks (device_arena.h)
    size_t vram_ = 0;
    std::unique_ptr<backend::StateBlock> kv_state_;
    float* kv_block_ = nullptr;
    size_t kv_block_floats_ = 0;
    float *hist_, *hist_snap_, *hist_steps_ = nullptr;  // conv states, save point, and per-step verify snapshots
    float *feat_buf_ = nullptr, *anchor_emb_dev_ = nullptr;
    size_t hist_floats_ = 0;
    int64_t saved_pos_ = 0;
    int visit_idx_ = 0, last_feat_stride_ = 1;

    // Work buffers (device), [kChunk][...] per token
    float *cur_, *prelude_, *bank_out_, *blocks_, *bank_, *msgs_, *mixed_, *in_[3], *y_, *tmp_;
    float *q_, *r_, *sink_, *k_, *v_, *kd_, *vd_, *kc_, *vc_, *o_, *g_, *oproj_, *attn_, *ffn_inp_, *f_, *acc_;
    float *ctl_in_, *ctl_gate_, *ctl_gain_, *ctl_forget_, *ctl_out_, *router_, *gu_, *act_, *eout_, *logits_w_;
    float *w_dev_, *wt_dev_;
    int32_t *idx_dev_, *tok_dev_, *pair_dev_, *moe_off_dev_ = nullptr, *moe_fill_dev_ = nullptr;
    _Float16 *xh_, *xg_;
    uint8_t* x8_ = nullptr;
    float* sx8_ = nullptr;
    const float* in_ptr_[3] = {};
    ihipStream_t* st_ = nullptr;  // the stream of every launch: the default one, the capture stream during a capture
    unsigned fuse_ = 0;
    bool fast_, graph_on_, decoding_ = false, verifying_ = false, warm_ = false;

public:
    bool kv_int8() const { return kv8_; }  // the caches of the global visits are quantized rows (8 or 4 bit)
    tona::kv8::StateFormat kv_state_format() const { return kv_fmt_; }
    tona::kv8::RowFormat kv_row_format() const { return tona::kv8::row_format_of(kv_fmt_); }

private:
    bool kv8_ = false;  // the caches of the global visits are quantized rows (models/inkling/kv_format.h)
    tona::kv8::StateFormat kv_fmt_ = tona::kv8::StateFormat::F16;
    bool share_x_ = false;
    const float* xh_src_ = nullptr;
    int xh_n_ = 0;
    const float* x8_src_ = nullptr;
    int x8_n_ = 0;
    void share_x(bool on) { share_x_ = on, xh_src_ = nullptr, x8_src_ = nullptr; }
    void ensure_xh(const float* x, int n_elems);
    void ensure_x8(const float* x, int rows, int in);
    int64_t* pos_dev_ = nullptr;
    int8_t *xq_ = nullptr, *xq2_ = nullptr;
    // int8 inputs of the attention matvecs (TONA_INKLING_QA): Q, K, V, gate and the output projection take x rounded to
    // int8 like the experts do; slot 0..2 the three inputs of a visit, slot 3 the attention output
    float* gemm_scratch_ = nullptr;  // partial sums of the split small GEMM
    float* attn_scratch_ = nullptr;  // split-K partials of decode GQA attention
    int attn_splits_ = 16;
    bool qa_ = false;
    int8_t* qa_q_[4] = {};
    tona::gpu::Q8Meta* qa_m_[4] = {};
    // Dedicated scratch Q8 input for Forward::mm so ad-hoc matmuls never clobber pre-quantized qa_q_[0..3]
    int8_t* mm_q_ = nullptr;
    tona::gpu::Q8Meta* mm_m_ = nullptr;
    void qa_quantize(const float* x, int n, int slot);
    void mmq(const DevMat& m, const float* x, float* y, int slot);
    tona::gpu::Q8Meta *xm_ = nullptr, *xm2_ = nullptr;
    int32_t* ident_dev_ = nullptr;
    ExpertGroup* exp_grp_ = nullptr;
    float *logits_pin_ = nullptr, *embed_pin_ = nullptr;
    int32_t* moe_off_pin_ = nullptr;
    ihipEvent_t* moe_ev_ = nullptr;
    ihipStream_t* cap_ = nullptr;
    hipGraphExec* exec_ = nullptr;
    hipGraphExec* verify_exec_[kVerify + 1] = {};
    bool verify_warm_[kVerify + 1] = {};
    int T_ = 1;        // tokens of the current call
    uint32_t nb_ = 0;  // block states per token in blocks_
    std::vector<float> logits_, embed_;
};

}  // namespace tona::gpu::inkling
