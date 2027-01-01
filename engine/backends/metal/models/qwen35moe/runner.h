// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Slots and passes of qwen35moe on Metal: pass width, commit with rollback (backup and DeltaNet replay, as the
// Coder's Runner), prefill in chunks with a command buffer per layer part, the save point and stashes in RAM.
#pragma once
#include <memory>
#include <vector>

#include "backends/metal/models/qwen35moe/pass.h"
#include "backends/metal/mtp_stash.h"
#include "backends/metal/mtp_vocab.h"
#include "core/backend.h"
#include "core/memory/slot_life.h"
#include "core/spec/mtp_track.h"

namespace tona::metal::q35 {

struct Slot {
    State st;
    std::vector<int32_t> tokens, pass, snap_tokens;  // accepted, of the pass awaiting commit, of the save point
    int64_t pos = 0, snap_pos = 0;
    int64_t rope_delta = 0, snap_rope_delta = 0;
    bool snap = false;
    // MTP layer (backend/mtp_track.h, as the Coder's Slot): its last h (hout), the target's h at mtp.hlast_pos, and
    // this slot's residual rows [hpass_pos, hpass_pos + hpass_n) kept across other slots' passes in forward_multi (#5)
    backend::MtpTrack mtp;
    std::vector<float> hout, hlast, hpass;
    int64_t hpass_pos = 0;
    int hpass_n = 0;
    MtpMark snap_mtp;  // the MTP layer at the save point, for the stash (mtp_stash.h)
};

// Bytes of one slot's layout, for stashes
struct Layout {
    uint64_t recurrent = 0;      // all buffers of one Recurrent
    uint64_t kv = 0;             // one position of K (or V) in one attention layer
    const char* kv_format = "";  // what the cache stores, set where the cache is sized (Info::kv_format)
    uint32_t n_attn = 0;
    uint64_t kv_row() const { return (uint64_t)n_attn * 2 * kv; }
};

class Runner : public backend::PrefillStop {
public:
    Runner(Device& dev, Weights& w, const Qwen35MoeModel& m, int64_t max_ctx, int seqs, int chunk);
    const float* forward(const int* slots, const int* n, int k, const int32_t* tok, bool backup);
    void commit(int m);
    void prefill(const int32_t* tok, int n, std::vector<float>* nll);
    void set_image_rows(const backend::ImageRows* rows) { image_rows_ = rows; }
    const backend::ImageRows* image_rows() const { return image_rows_; }
    int chunk() const { return chunk_; }
    void reset();
    void save_state();
    void load_state();
    void stash(backend::HostSnap& s) const;
    size_t stash_bytes() const;
    void stash_head(backend::HostSnap& out) const;
    const uint8_t* stash_kv_rows(size_t plane, size_t row0) const;
    void unstash(const backend::HostSnap& s);
    bool snap_fits(const backend::HostSnap& s) const;

    Slot& cur() { return *slots_[cur_]; }
    const Slot& cur() const { return *slots_[cur_]; }
    const Slot& at(int s) const { return *slots_[s]; }
    int seqs() const { return (int)slots_.size(); }
    int slot() const { return cur_; }
    void use(int s);
    // The planes grow in steps (slot_kv.h): slot 0 starts with the first step, the other slots hold nothing until their
    // first use; semantics of backend::Backend
    bool kv_reserve(int64_t positions);
    bool slot_fits(int slot, int64_t positions) const;  // Backend::kv_fits
    // Cells each further conversation starts with (second_chat.h; 0: the default first step), before its first use
    void set_seq_step(int64_t cells) { seq_step_ = cells; }
    int64_t first_cells(int s) const;
    uint64_t cold_bytes() const;
    int kv_blocker() const { return blocker_; }
    bool slot_active(int s) const { return life_.active(s); }
    bool deactivate_slot(int s);
    int64_t kv_cap(int s) const { return at(s).st.kv_cap; }
    size_t slot_held(int s) const { return life_.held_bytes(s); }
    void set_mapped(int64_t bytes) { mapped_ = bytes; }  // the weights file, counted as held by slot_kv_fits
    // What the plan holds (core/memory/seq_kv_terms.h): slot 0 at the full context, every further slot its first step
    uint64_t planned_bytes() const;
    const Layout& layout() const { return layout_; }
    uint64_t router_nans() const { return nans_; }

    // MTP layer (runner_mtp.mm), semantics of backend::Backend; TONA_NO_MTP=1 leaves it out as the reference does
    bool has_mtp() const { return mvocab_ != nullptr; }
    backend::MtpPick mtp_fill(int32_t next);
    backend::MtpPick mtp_step(int32_t tok);
    const float* mtp_logits() const { return pass_.mtp_bufs().logits.f32(); }
    const MtpVocab& mtp_vocab() const { return *mvocab_; }
    int64_t mtp_passes() const { return mtp_passes_; }
    int64_t mtp_stale() const { return mtp_stale_; }

    // The MTP part of a stash at one position: it grows with the position, so this names its layout (the prompt
    // cache's fingerprint, dring_bytes)
    size_t mtp_part_bytes() const { return has_mtp() ? mtp_stash_bytes(m_.hp().d, mtp_planes(*slots_[0], 1)) : 0; }

private:
    void run(Slot& s, const int32_t* tok, int nb, const Buf& logits, bool backup);
    void run_batch(const int* slots, const int* n, int k, const int32_t* tok, bool backup);
    void prefill_chunk(Slot& s, const int32_t* tok, int nb, std::vector<float>* nll, size_t at, int64_t total);
    void by_layer(State& st, const PassIn& in);
    void nll_of(const int32_t* next, int t0, int n, float* out);
    void copy(const Recurrent& from, Recurrent& to);
    void check_idle(const char* what) const;
    void stash_state(const Slot& s, backend::HostSnap& out) const;
    std::vector<MtpPlane> mtp_planes(const Slot& s, int64_t pos) const;
    void ensure_kv(Slot& s, int64_t need);  // before a pass writes rows up to need; throws when they do not fit
    bool kv_fits(const Slot& s, int64_t cap) const;
    bool grow_fits(int64_t have, int64_t cap, uint64_t extra) const;
    uint64_t cold_bytes_for(int64_t cells) const;
    int64_t admit_cold_step(int s) const;
    void activate_slot(int s);
    size_t alloc_slot(int s, int64_t cells);
    void free_slot(int s);
    void mtp_setup(const Qwen35MoeModel& m);
    // The target's h at position q, or nullptr (counted as stale with count)
    const float* trunk_h(const Slot& s, int64_t q, bool count = true);
    void mtp_pass(Slot& s, const int32_t* toks, const float* const* hs, const MtpIn& in);
    void mtp_catch_up(Slot& s, int64_t end_pos, int32_t next);
    void mtp_prefill(Slot& s, const int32_t* tok, int nb, const float* h0);
    backend::MtpPick mtp_pick() const;

    Device& dev_;
    Pass pass_;
    Layout layout_;
    int64_t max_ctx_;
    int64_t seq_step_ = 0;
    uint32_t vocab_;
    int chunk_;
    Buf logits_, head_;
    std::vector<std::unique_ptr<Slot>> slots_;
    int cur_ = 0;
    backend::SlotLife life_;
    int blocker_ = -1;
    int64_t mapped_ = 0;
    uint64_t nans_ = 0;
    const Qwen35MoeModel& m_;
    std::unique_ptr<MtpVocab> mvocab_;
    struct {
        const Slot* s = nullptr;
        int64_t pos = 0;
        int n = 0;
    } fw_;  // the rows of the target's residual after the last pass: its h at [pos, pos + n) of slot s
    // TONA_METAL_HPASS_PER_SLOT=0 restores the single shared fw_ (stale h on slots 0..k-2 in multi-slot decode) for A/B
    bool hpass_per_slot_ = env::integer("TONA_METAL_HPASS_PER_SLOT", 1) != 0;
    bool batch_multi_ = env::integer("TONA_METAL_BATCH_MULTI", 1) != 0;
    bool fast_rollback_ = env::integer("TONA_METAL_FAST_ROLLBACK", 1) != 0;
    int64_t mtp_passes_ = 0, mtp_stale_ = 0;
    const backend::ImageRows* image_rows_ = nullptr;
};

}  // namespace tona::metal::q35
