// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Driving the kolibri1 Pass across slots, decode passes with commit, chunked prefill, save points and stashes.
#pragma once
#include <cstdint>
#include <memory>
#include <vector>

#include "backends/metal/models/kolibri1/pass.h"
#include "backends/metal/profile.h"
#include "backends/metal/switches.h"
#include "core/backend.h"
#include "core/memory/slot_life.h"

namespace tona::metal::kol {

struct Layout {
    uint64_t ring_bytes = 0;     // total bytes of live sliding rings + raw_k0 rings per slot
    uint32_t n_sparse = 0;       // KV-owning sparse layers (4 on Kolibri 1.1)
    uint64_t kv_stride = 0;      // bytes per token per KV-owning sparse layer (2 * nkv * 72)
    const char* kv_format = "";  // what the cache stores, set where the cache is sized (Info::kv_format)
    uint32_t pool_block = 0;
    uint64_t kv_row() const { return (uint64_t)n_sparse * kv_stride; }
};

struct Slot {
    State st;
    int64_t pos = 0, snap_pos = 0;
    std::vector<int32_t> tokens, pass, snap_tokens;
    bool snap = false;
};

class Runner : public backend::PrefillStop {
public:
    Runner(Device& dev, Weights& w, const Kolibri1Model& m, int64_t max_ctx, int seqs, int chunk);

    const float* forward(const int* slots, const int* n, int k, const int32_t* tok);
    void commit(int m);
    void prefill(const int32_t* tok, int n, std::vector<float>* nll);
    void reset();
    void save_state();
    void load_state();
    void stash(backend::HostSnap& out) const;
    std::vector<size_t> stash_plane_bytes() const;
    void stash_head(backend::HostSnap& out) const;
    const uint8_t* stash_kv_rows(size_t plane, size_t row0) const;
    size_t stash_bytes() const;
    void unstash(const backend::HostSnap& in);
    bool snap_fits(const backend::HostSnap& in) const;

    int seqs() const { return (int)slots_.size(); }
    int slot() const { return cur_; }
    bool slot_active(int s) const { return life_.active(s); }
    bool deactivate_slot(int s);
    uint64_t kv_bytes(int s) const { return life_.active(s) ? (uint64_t)max_ctx_ * layout_.kv_row() : 0; }
    void use(int s);
    int chunk() const { return chunk_; }
    const Slot& cur() const { return *slots_[cur_]; }
    const Slot& at(int s) const { return *slots_[s]; }
    const Layout& layout() const { return layout_; }
    uint64_t router_nans() const { return nans_; }

private:
    Slot& cur() { return *slots_[cur_]; }
    void check_idle(const char* what) const;
    void run(Slot& s, const int32_t* tok, int nb, const Buf& logits);
    void run_batch(const int* slots, const int* n, int k, const int32_t* tok);
    void profiled(State& st, const PassIn& in);
    void by_layer(State& st, const PassIn& in);
    void prefill_chunk(Slot& s, const int32_t* tok, int nb, std::vector<float>* nll, size_t at, int64_t total);
    void nll_of(const int32_t* next, int t0, int n, float* out);
    void copy_rings(const RingState& from, RingState& to);
    size_t alloc_slot(int s);
    void free_slot(int s);

    Device& dev_;
    Pass pass_;
    Layout layout_;
    int64_t max_ctx_;
    uint32_t vocab_;
    int chunk_;
    bool batch_multi_ = batch_multi_from_env();
    Buf logits_, head_;
    std::unique_ptr<Profiler> prof_;
    std::vector<std::unique_ptr<Slot>> slots_;
    backend::SlotLife life_;
    int cur_ = 0;
    uint64_t nans_ = 0;
};

}  // namespace tona::metal::kol
