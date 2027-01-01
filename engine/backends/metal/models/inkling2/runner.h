// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Drives Inkling-2-Mini (inkling2_loop) passes on Metal: multi-slot state, decode, prefill, rollback, snapshots, NLL.
#pragma once
#include <cstdint>
#include <memory>
#include <vector>

#include "backends/metal/models/inkling2/dspark.h"
#include "backends/metal/models/inkling2/pass.h"
#include "core/backend.h"
#include "core/memory/chunk_backup.h"
#include "core/memory/slot_life.h"

namespace tona::metal::ink {

struct Layout {
    uint64_t ring_bytes = 0;  // local_kv + hist_k + hist_v + hist_o + hist_f
    uint64_t kv_stride = 0;   // bytes per global token per global visit (models/inkling/kv_format.h)
    uint32_t n_global = 0;
    uint64_t kv_row() const { return kv_stride * n_global; }
};

// Every ring of a state (local_kv, then hist_k, hist_v, hist_o, hist_f), as blit_rings copies them
std::vector<Buf> ring_buffers(const RingState& r);

struct Slot {
    State st;
    int64_t pos = 0;
    int64_t snap_pos = 0;
    bool snap = false;
    std::vector<int32_t> tokens;
    std::vector<int32_t> snap_tokens;
    std::vector<int32_t> pass;
    std::vector<uint8_t> dspark_saved;
};

struct RunnerCfg {
    int64_t max_ctx = 8192;
    int seqs = 1;
    int chunk = 512;
    const Gguf* drafter = nullptr;
};

class Runner : public backend::PrefillStop {
public:
    Runner(Device& dev, Weights& w, const Inkling2LoopModel& m, const RunnerCfg& cfg);

    void use(int s);
    int slot() const { return cur_; }
    bool slot_active(int s) const { return life_.active(s); }
    bool deactivate_slot(int s);
    int seqs() const { return (int)slots_.size(); }
    int chunk() const { return chunk_; }
    const Layout& layout() const { return layout_; }
    const Slot& cur() const { return *slots_[cur_]; }
    const Slot& at(int s) const;
    uint64_t router_nans() const { return nans_; }
    bool has_dspark() const { return dspark_ != nullptr; }
    uint64_t dspark_bytes() const { return dspark_ ? dspark_->vram_bytes() : 0; }

    const float* forward(const int* slots, const int* n, int k, const int32_t* tok);
    void commit(int m);
    void prefill(const int32_t* tok, int n, std::vector<float>* nll);
    bool set_image_rows(const backend::ImageRows* rows);
    bool has_image_rows() const { return image_rows_ != nullptr; }
    void inject_dspark(int m);
    void draft(int m, int32_t anchor, const float* emb, int nb, std::vector<int32_t>& toks, std::vector<float>& probs);

    void reset();
    void save_state();
    void load_state();
    void stash(backend::HostSnap& s) const;
    size_t stash_bytes() const;
    bool stash_in_pieces() const { return true; }  // the DSpark caches are planes behind those of the global layers
    std::vector<size_t> stash_plane_bytes() const;
    void stash_head(backend::HostSnap& s) const;
    const uint8_t* stash_kv_rows(size_t plane, size_t row0) const;
    void unstash(const backend::HostSnap& s);
    bool snap_fits(const backend::HostSnap& s) const;
    size_t state_bytes() const;
    size_t kv_row_bytes() const;
    void set_batch_multi(bool on) { batch_multi_ = on; }
    // Between passes: rows for `positions` positions in the current slot (and the drafter), from the next step on; on
    // too little memory the largest smaller step that still holds them. False: they do not fit, nothing changed
    bool kv_reserve(int64_t positions);
    int64_t kv_cap(int s) const;     // rows the slot can hold now
    uint64_t kv_bytes(int s) const;  // the slot's allocated KV rows (the drafter's with slot 0)

private:
    Slot& cur_mut() { return *slots_[cur_]; }
    void check_idle(const char* what) const;
    void run(Slot& s, const int32_t* tok, int nb, const Buf& logits);
    void run_batch(const int* slots, const int* n, int k, const int32_t* tok);
    // One prompt chunk; with a backup plan it can stop between buffers and returns false then (runner_stop.mm)
    bool by_visit(State& st, const PassIn& in, const std::vector<backend::BackupPiece>& backup);
    std::vector<backend::BackupPiece> chunk_backup(const Slot& s, int nb) const;
    uint32_t visits_per_buffer(bool stoppable) const;
    // Before a pass from callers without kv_reserve (tona-check, tona-bench): grow to the step or throw
    void ensure_kv(int slot, int64_t need);
    void grow_kv(int slot, int64_t cap);
    bool kv_fits(int slot, int64_t cap) const;
    void shrink_kv(int slot);
    size_t alloc_slot(int s);
    void free_slot(int s);

    Device& dev_;
    Pass pass_;
    Layout layout_;
    int64_t max_ctx_ = 0;
    uint32_t vocab_ = 0;
    uint32_t d_model_ = 0;
    const backend::ImageRows* image_rows_ = nullptr;
    int chunk_ = 0;
    int cur_ = 0;
    bool batch_multi_ = true;
    uint64_t nans_ = 0;
    Buf logits_;
    std::vector<std::unique_ptr<Slot>> slots_;
    backend::SlotLife life_;
    std::unique_ptr<DSpark> dspark_;
    int last_feat_stride_ = 0;
    double visit_s_ = 0;  // GPU seconds of one visit in the last stoppable buffer
};

}  // namespace tona::metal::ink
