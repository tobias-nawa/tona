// Slots and passes of nemotron_h_moe on Metal: pass width, commit with rollback (backup and Mamba-2 replay, as the
// Coder's Runner), prefill in chunks with a command buffer per layer part, the save point and stashes in RAM.
#pragma once
#include <memory>
#include <vector>

#include "backends/metal/arch/nemotron_h/pass.h"
#include "core/backend.h"

namespace tona::metal::nh {

struct Slot {
    State st;
    std::vector<int32_t> tokens, pass, snap_tokens;  // accepted, of the pass awaiting commit, of the save point
    int64_t pos = 0, snap_pos = 0;
    bool snap = false;
};

// Bytes of one slot's layout, for stashes
struct Layout {
    uint64_t recurrent = 0;  // all buffers of one Recurrent
    uint64_t kv = 0;         // one position of K (or V) in one attention layer
    uint32_t n_attn = 0;
    uint64_t kv_row() const { return (uint64_t)n_attn * 2 * kv; }
};

class Runner {
public:
    Runner(Device& dev, Weights& w, const NemotronHMoeModel& m, int64_t max_ctx, int seqs, int chunk);
    const float* forward(const int* slots, const int* n, int k, const int32_t* tok, bool backup);
    void commit(int m);
    void prefill(const int32_t* tok, int n, std::vector<float>* nll);
    int chunk() const { return chunk_; }
    void reset();
    void save_state();
    void load_state();
    void stash(backend::HostSnap& s) const;
    size_t stash_bytes() const;
    void unstash(const backend::HostSnap& s);
    bool snap_fits(const backend::HostSnap& s) const;

    Slot& cur() { return *slots_[cur_]; }
    const Slot& cur() const { return *slots_[cur_]; }
    const Slot& at(int s) const { return *slots_[s]; }
    int seqs() const { return (int)slots_.size(); }
    int slot() const { return cur_; }
    void use(int s);
    const Layout& layout() const { return layout_; }
    uint64_t router_nans() const { return nans_; }

private:
    void run(Slot& s, const int32_t* tok, int nb, const Buf& logits, bool backup);
    void run_batch(const int* slots, const int* n, int k, const int32_t* tok, bool backup);
    void prefill_chunk(Slot& s, const int32_t* tok, int nb, std::vector<float>* nll, size_t at, int64_t total);
    void by_layer(State& st, const PassIn& in);
    void nll_of(const int32_t* next, int t0, int n, float* out);
    void copy(const Recurrent& from, Recurrent& to);
    void check_idle(const char* what) const;

    Device& dev_;
    Pass pass_;
    Layout layout_;
    int64_t max_ctx_;
    uint32_t vocab_;
    int chunk_;
    Buf logits_, head_;
    std::vector<std::unique_ptr<Slot>> slots_;
    int cur_ = 0;
    uint64_t nans_ = 0;
    bool batch_multi_ = true;  // TONA_METAL_BATCH_MULTI (backend/metal/pass.h)
};

}  // namespace tona::metal::nh
