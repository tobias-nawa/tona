// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Slots and passes of nemotron_h_moe on Metal: pass width, commit with rollback (backup and Mamba-2 replay, as the
// Coder's Runner), prefill in chunks with a command buffer per layer part, the save point and stashes in RAM.
#pragma once
#include <memory>
#include <vector>

#include "backends/metal/models/nemotron_h/dflash.h"
#include "backends/metal/models/nemotron_h/lilicorr.h"
#include "backends/metal/models/nemotron_h/pass.h"
#include "core/backend.h"
#include "core/memory/slot_life.h"

namespace tona::metal::nh {

struct Slot {
    State st;
    DFlashSlot dflash;
    std::vector<int32_t> tokens, pass, snap_tokens;  // accepted, of the pass awaiting commit, of the save point
    int64_t pos = 0, snap_pos = 0;
    bool snap = false;
};

struct RunnerCfg {
    int64_t max_ctx = 0;
    int seqs = 1, chunk = 2048;
    const Gguf* drafter = nullptr;
    std::vector<int64_t> feat_layers;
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
    Runner(Device& dev, Weights& w, const NemotronHMoeModel& m, const RunnerCfg& cfg);
    const float* forward(const int* slots, const int* n, int k, const int32_t* tok, bool backup);
    void commit(int m);
    void prefill(const int32_t* tok, int n, std::vector<float>* nll);
    bool set_image_rows(const backend::ImageRows* rows);
    bool has_image_rows() const { return image_rows_ != nullptr; }
    void draft(int m, const float* emb, int nb);
    bool has_dflash() const { return dflash_ != nullptr; }
    int64_t dflash_swa() const { return dflash_ ? dflash_->swa() : 0; }
    const float* draft_logits() const { return dflash_ ? dflash_->logits() : nullptr; }
    const float* draft_gate() const { return dflash_ ? dflash_->gate() : nullptr; }
    const float* draft_hidden() const { return dflash_ ? dflash_->hidden() : nullptr; }
    const float* draft_anchor() const;
    const int32_t* draft_tokens() const { return lc_valid_ && lilicorr_ ? lilicorr_->tokens() : nullptr; }
    const float* draft_probs() const { return lc_valid_ && lilicorr_ ? lilicorr_->probs() : nullptr; }
    int draft_picks() const { return dflash_ ? dflash_->block_size() - 1 : 0; }
    size_t dring_bytes() const { return dflash_ ? dflash_->dring_bytes() : 0; }
    int chunk() const { return chunk_; }
    void reset();
    void save_state();
    void load_state();
    void stash(backend::HostSnap& s) const;
    size_t stash_bytes() const;
    void stash_head(backend::HostSnap& s) const;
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
    // first use; semantics of backend::Backend (runner_slots.mm)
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

private:
    struct PrefillChunk {
        const int32_t* tok = nullptr;
        int nb = 0;
        std::vector<float>* nll = nullptr;
        size_t at = 0;
        int64_t total = 0, win0 = 0;
    };
    void run(Slot& s, const int32_t* tok, int nb, const Buf& logits, bool backup);
    void run_batch(const int* slots, const int* n, int k, const int32_t* tok, bool backup);
    void prefill_chunk(Slot& s, const PrefillChunk& c);
    bool by_layer(State& st, const PassIn& in);
    void nll_of(const int32_t* next, int t0, int n, float* out);
    void check_idle(const char* what) const;
    void ensure_kv(Slot& s, int64_t need);  // before a pass writes rows up to need; throws when they do not fit
    bool kv_fits(const Slot& s, int64_t cap) const;
    bool grow_fits(int64_t have, int64_t cap, uint64_t extra) const;
    uint64_t cold_bytes_for(int64_t cells) const;
    int64_t admit_cold_step(int s) const;
    void activate_slot(int s);
    size_t alloc_slot(int s, int64_t cells);
    void free_slot(int s);

    Device& dev_;
    Pass pass_;
    Layout layout_;
    int64_t max_ctx_;
    int64_t seq_step_ = 0;
    uint32_t vocab_;
    uint32_t d_model_;
    const backend::ImageRows* image_rows_ = nullptr;
    int chunk_;
    Buf logits_, head_;
    std::unique_ptr<DFlashPass> dflash_;
    std::unique_ptr<LiLiCorrPass> lilicorr_;
    std::vector<std::unique_ptr<Slot>> slots_;
    int cur_ = 0;
    backend::SlotLife life_;
    int blocker_ = -1;
    int64_t mapped_ = 0;
    uint64_t nans_ = 0;
    bool batch_multi_ = true;    // TONA_METAL_BATCH_MULTI (backends/metal/switches.h)
    bool fast_rollback_ = true;  // TONA_METAL_FAST_ROLLBACK (zero-blit split-buffer recurrent pass + swap)
    bool lilicorr_cpu_ = false;  // TONA_LILICORR_CPU=1: fall back to CPU LiLiCorr scorer
    bool lc_valid_ = false;
};

}  // namespace tona::metal::nh
