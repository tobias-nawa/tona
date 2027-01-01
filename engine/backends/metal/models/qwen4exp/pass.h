// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// One forward pass of nb consecutive tokens (1 <= nb <= BMAX) of one sequence, encoded into a command buffer: layer by
// layer, mat-vecs over all nb tokens at once, the recurrent parts token by token inside their kernels. Every token is
// computed with the same arithmetic whatever nb is, so all pass widths give bit-identical logits. The order of
// operations follows engine/models/qwen4exp/ref/ref_qwen4exp.cpp Qwen4ExpOracle::step.
#pragma once
#include <algorithm>
#include <functional>
#include <memory>
#include <vector>

#include "backends/metal/attn_slice.h"
#include "backends/metal/device.h"
#include "backends/metal/matmul.h"
#include "backends/metal/models/qwen4exp/ple_ahead.h"
#include "backends/metal/models/qwen4exp/seq.h"
#include "backends/metal/switches.h"
#include "backends/metal/weights.h"
#include "base/env.h"
#include "core/image_rows.h"
#include "models/qwen4exp/ple_stats.h"
#include "models/qwen4exp/qwen4exp.h"

namespace tona::metal {

// Buffers of a pass, [nb][...] for every per-token quantity
struct Scratch {
    Buf R, xn, lo, gate, mixed, inject, y;             // residual streams and gated residual
    Buf qkv, z, beta, alpha, conv, o;                  // DeltaNet (o also QSA output)
    Buf qfull, qi, score, cells;                       // QSA; cells [nb][cell_cap]
    Buf rlogits, ids, ew, g, u, eout, sg, su, so, gd;  // MoE
    Buf e, key, val;                                   // PLE
    Buf cs_pos, cs_blk, tok, ple_rows, nan;            // host inputs of the pass; NaN counter of the router
    Buf goff, perm;                                    // prefill: slots grouped by expert (moe_group)
    Buf tscore, bits;                                  // prefill: indexer scores and block bitmaps per token
    Buf ple_stage;                                     // the n-gram rows of the pass, copied from the mapping
    Buf glist;                                         // the experts the pass uses (moe_group), for mvg
    Buf k_tmp, v_tmp;  // K and V in f32 before they go to the cache: batched decode, or every pass with a half cache
    Buf idx_k_tmp;     // [nb][idx dim] raw indexer keys of the pass (the pool reads them, then the ring keeps the last)
};

// Inputs of the DeltaNet recurrence of nb tokens: qkv [nb][ch], alpha and beta [nb][v heads]
struct DnIn {
    Buf qkv, alpha, beta;
    int nb = 0;
};

struct BatchSlot {
    SeqState* st = nullptr;
    int64_t pos = 0;
    int row0 = 0, nb = 0;
    const std::vector<int32_t>* history = nullptr;
    int64_t rope_delta = 0;
};

struct PassIn {
    const int32_t* tokens = nullptr;
    int nb = 1;
    int64_t pos = 0;                                // position of tokens[0]
    const std::vector<int32_t>* history = nullptr;  // all tokens of the sequence, ending with these nb
    Buf logits;                                     // [nb][vocab]; no buffer: the LM head is skipped
    bool prefill = false;                           // GEMMs instead of mat-vecs; nb up to the chunk
    bool mix_head = false;                          // gated read of the head without logits (for head())
    const BatchSlot* batch = nullptr;
    int n_batch = 0;  // > 0: batched multi-sequence decode over batch[0..n_batch), sum(nb) == in.nb
    const int32_t* next =
        nullptr;  // prefill: the next chunk's tokens, whose n-gram rows are copied ahead (ple_ahead.h)
    int next_nb = 0;
    int64_t rope_delta = 0;  // M-RoPE: RoPE position minus cache index after an image
    const backend::ImageRows* image_rows = nullptr;
};

// One MTP pass: entries [pos, pos + nb) of the MTP head (engine/backends/hip/runtime/mega_build_mtp.cpp). The caller
// writes the inputs first: e [nb][hc][d] the token's embedding once per stream, hin [nb][hc][d] the h of each entry (0:
// unknown). kv_only: only the KV and indexer keys of the entries; otherwise R after the block is the h of the next step
// and logits [rows] holds the truncated LM head of the last entry.
struct MtpPassIn {
    int nb = 1;
    int64_t pos = 0;
    bool kv_only = false;
    bool prefill = false;  // GEMMs, KV only, nb up to mtp_part()
    int64_t rope_delta = 0;
    const backend::ImageRows* image_rows = nullptr;
};

// MTP entries of a prompt per GEMM part (the reference's C/2, prefill_mtp.cpp): 4 buffers of 16 MB on the Coder
constexpr int MTP_PART = 512;

struct MtpBufs {
    Buf e, hin, x, R;  // inputs, [enorm(e) | hnorm(h)] per (entry, stream), the head's own residual streams
    Buf logits;        // [rows] of the truncated head
    Mat head;          // rows of the target's LM head (MtpVocab)
    Buf rows;          // token of each head row on the device (-1: free); with pick_out: the pick runs on the GPU
    Buf pick_part, pick_out;  // TONA_METAL_GPU_PICK: per threadgroup and merged {row, max, sum, NaN count}
    Buf pick_done;            // finished threadgroups of the pick (uint32, 0 between passes)
    int slot = 0;             // index of the head's QSA buffers in a SeqState
};

class Pass {
public:
    // cap: most tokens of one pass (BMAX for decode, the prefill chunk); mtp: the MTP head or nullptr
    Pass(Device& dev, Weights& w, const Qwen4ExpModel& m, const MtpHead* mtp, int64_t max_ctx, int cap);
    // A whole pass into one encoder
    void encode(id<MTLComputeCommandEncoder> enc, SeqState& st, const PassIn& in);
    // The same in parts, so that a long pass can spread over several command buffers: begin (host inputs, embedding),
    // one call per layer, finish (PLE ring, gated read of the head, LM head if in.logits)
    void begin(id<MTLComputeCommandEncoder> enc, const PassIn& in);
    void layer(id<MTLComputeCommandEncoder> enc, SeqState& st, const PassIn& in, uint32_t l);
    void finish(id<MTLComputeCommandEncoder> enc, SeqState& st, const PassIn& in);
    // LM head of tokens [t0, t0 + n) of the last pass after finish, into logits [n][vocab]
    void head(id<MTLComputeCommandEncoder> enc, int t0, int n, const Buf& logits);
    uint32_t router_nans() const { return (uint32_t)s_.nan.i32()[0]; }
    // At the part "cold" (split): the arena layer whose router just ran; its routing is route_ids() of the pass
    uint32_t cold_layer() const { return cold_layer_; }
    // TONA_METAL_ARENA_AHEAD: the next layer's router applied to this layer's input, [nb][used] ids, written before
    // the part "ahead"; false when this stop predicts nothing (last layer, prefill)
    bool ahead() const { return ahead_now_; }
    const int32_t* ahead_ids() const { return ahead_ids_.i32(); }
    uint32_t ahead_k() const { return ahead_k_; }
    int cap() const { return cap_; }
    // Profiling (profile.h): called at every part boundary, returns the encoder of the next part
    std::function<id<MTLComputeCommandEncoder>(const char*)> split;
    // Prefill slices in encoding order, one per command buffer of the attention or of the indexer's score and select:
    // the sizers learn from each buffer's GPU time with its own position and size
    struct SliceRec {
        uint64_t pos;
        uint32_t tok;
    };
    std::vector<SliceRec> attend_slices, select_slices;
    AttnSliceSizer& attn_sizer() { return attn_sizer_; }
    AttnSliceSizer& select_sizer() { return select_sizer_; }
    uint32_t layers() const { return h_.n_layer; }
    // MTP (pass_mtp.mm): its buffers, written by the caller before mtp()
    MtpBufs& mtp_bufs() { return mb_; }
    const float* mtp_logits() const { return mb_.logits.f32(); }
    const float* mtp_pick_out() const { return mb_.pick_out.f32(); }
    // TONA_GPU_GAPS: seconds of the last write_inputs in the n-gram rows and in the positions
    double rows_s() const { return rows_s_; }
    double positions_s() const { return positions_s_; }
    // Routing of the last pass: [nb][used] expert ids and weights
    const int32_t* route_ids() const { return s_.ids.i32(); }
    const float* route_weights() const { return s_.ew.f32(); }
    Buf residual() const { return s_.R; }  // [nb][hc][d] of the last pass of the target: its h
    // Ends a copy of the next chunk's rows (an abort, the end of a prefill)
    void stop_ple_ahead() {
        if (ple_ahead_) ple_ahead_->stop();
    }
    // Read-ahead of the n-gram rows of seq[from, to) (seq from its start or with the n-gram's predecessors) for the
    // next target pass, while the MTP head drafts it (backend/ple_prefetch.h)
    void prefetch_rows(const int32_t* seq, int64_t from, int64_t to);
    void mtp(id<MTLComputeCommandEncoder> enc, SeqState& st, const MtpPassIn& in);
    // After commit(m < nb) restored the DeltaNet state (restore_after): the recurrence of the first m tokens again
    void replay_dn(id<MTLComputeCommandEncoder> enc, SeqState& st, int m);
    int mtp_part() const { return std::min(MTP_PART, cap_); }
    bool kv_fp16() const { return kv_fp16_; }

private:
    void mv(Dispatch& d, const Mat& w, const Buf& x, const Buf& y, int nb);
    void mv_experts(Dispatch& d, const Mat& w, const Buf& x, const Buf& y, const Slots& sl);
    MvConfig mv_config() const;
    void norm_rows(Dispatch& d, const Buf& w, uint32_t rows, uint32_t w_rows, const Buf& xn);
    void hc_mix(Dispatch& d, const GatedResidual& gr, bool inject, int nb);
    struct HcOut {
        Buf xn, lo, gate, mixed;
    };
    void hc_mix_to(Dispatch& d, const GatedResidual& gr, int nb, const HcOut& o);
    void hc_mix_tail(Dispatch& d, const GatedResidual& gr, bool inject, int nb, const HcOut& o);
    void hc_combine_mix(Dispatch& d, const GatedResidual& gr, bool inject, int nb);
    void hc_combine(Dispatch& d, int nb);
    void swiglu(Dispatch& d, const Buf& g, const Buf& u, uint32_t n);
    void copy_f32(Dispatch& d, const Buf& src, const Buf& dst, uint32_t n);
    void ple(Dispatch& d, const Layer& L, SeqState& st, const PassIn& in);
    // i: index of the layer's buffers in the SeqState (DeltaNet or QSA)
    void deltanet(Dispatch& d, const Layer& L, int i, SeqState& st, const PassIn& in);
    void dn_recur(Dispatch& d, const Layer& L, int i, Recurrent& r, const DnIn& in, const Buf& out);
    void qsa_kv(Dispatch& d, const Layer& L, int i, SeqState& st, const PassIn& in);
    void raw_keys(Dispatch& d, const Layer& L, int i, SeqState& st, const PassIn& in);
    void kv_store(Dispatch& d, int i, SeqState& st, int64_t pos, int row0, int nb);
    void qsa(Dispatch& d, const Layer& L, int i, SeqState& st, const PassIn& in);
    void qsa_attend(Dispatch& d, const Layer& L, int i, SeqState& st, const PassIn& in);
    void qsa_select(Dispatch& d, int i, SeqState& st, const PassIn& in);
    void attend_tiles(Dispatch& d, int i, SeqState& st, const PassIn& in);
    void moe(Dispatch& d, const Layer& L, int nb);
    void group(Dispatch& d, uint32_t n_expert, uint32_t slots);
    void shared_expert(Dispatch& d, const Layer& L, int nb);
    std::vector<int32_t> next_rows(const PassIn& in) const;
    void stage_rows(const PassIn& in, const std::vector<int32_t>& rows, backend::PleStats::Copy& timed);
    struct PosSpec {
        int slot = 0;
        int64_t pos = 0;
        int nb = 0, row0 = 0;
        int64_t rope_delta = 0;
        const backend::ImageRows* image_rows = nullptr;
    };
    std::vector<float> rope_at(int64_t p, int64_t rope_delta, const backend::ImageRows* image_rows) const;
    void write_inputs(const PassIn& in, bool mixed);
    void fill_mixed_embeddings(const PassIn& in);
    void append_positions(const PosSpec& ps);
    void write_positions(const PosSpec& ps);  // RoPE tables, completed blocks, tails of the indexer cells
    void mtp_init(const MtpHead& mtp);
    void part(Dispatch& d, const char* name) const {
        if (split) d.enc = split(name);
    }

    Device& dev_;
    Weights& w_;
    const Qwen4ExpModel& m_;
    const Hparams& h_;
    const MtpHead* mtp_;
    MtpBufs mb_;
    int64_t max_ctx_;
    int cap_;
    bool gemm_ = false;  // the pass being encoded is a prefill
    uint32_t gemm_split_ = 0;
    bool pending_combine_ = false;
    bool mma_ = mma_from_env();
    bool kv_fp16_ = kv_fp16_from_env();          // TONA_METAL_KV_FP16: K and V caches in IEEE half
    bool qsa_gather_ = qsa_gather_from_env();    // TONA_METAL_QSA_GATHER: attend_g in prefill
    int mma_tokens_ = mma_tokens_from_env();     // most tokens of one MMA dispatch
    bool mv5_ = mv5_from_env();                  // TONA_METAL_MV5
    uint32_t mvg_split_ = mvg_split_from_env();  // TONA_METAL_MVG_SPLIT
    AttnSliceSizer attn_sizer_{attn_slice_from_env()};
    AttnSliceSizer select_sizer_;          // the indexer's cost grows with the position like the attention's
    uint32_t cell_cap_;                    // indexer cells one token can have
    Buf attn_part_;                        // decode attention: [head][part][hd | max | sum] (attend_part)
    uint32_t pool_cap_;                    // indexer blocks one token can have, rounded up to whole tiles of 32
    Mat ple_;                              // the n-gram table, read on the host
    backend::PleStats ple_stats_;          // TONA_PLE_STATS
    double rows_s_ = 0, positions_s_ = 0;  // TONA_GPU_GAPS
    Scratch s_;
    std::unique_ptr<PleAhead> ple_ahead_;  // after s_: its thread ends before the scratch goes
    struct BlockDone {
        int slot = 0;
        int64_t pos = 0;
    };
    std::vector<int> slot_of_layer_;  // index into the DeltaNet or the QSA buffers of a SeqState
    std::vector<BlockDone> blocks_;   // completed indexer blocks of this pass (slot index and start position)
    uint32_t cold_layer_ = 0;
    bool ahead_now_ = false;
    Buf ahead_logits_, ahead_ids_, ahead_ew_, ahead_nan_;  // TONA_METAL_ARENA_AHEAD, BMAX tokens
    uint32_t ahead_k_ = 0;  // experts predicted per token (TONA_METAL_ARENA_AHEAD_K, default the router's top-k)
    HcOut ahead_hc_;        // TONA_METAL_ARENA_AHEAD=2: the next layer's gated read of the residual, BMAX tokens
    void predict(Dispatch& d, uint32_t l, int nb);
};

}  // namespace tona::metal
