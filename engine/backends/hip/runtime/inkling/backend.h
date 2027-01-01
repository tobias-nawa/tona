// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// backend::Backend for Inkling-2-Mini over gpu::inkling::Forward: what the generator and the server need to serve a
// chat. One sequence with optional DSpark drafter. A pass of several tokens saves the convolution states and rolls back
// on commit(m) < nb; save_state/load_state keep the prompt-end conv histories and local KV rings in host RAM (zero
// extra VRAM) so follow-up turns reuse the cached prefix cleanly, and stash/unstash also export the global KV rows.
#pragma once

#include <algorithm>
#include <array>
#include <memory>
#include <vector>

#include "backends/hip/platform/vram_tick.h"
#include "backends/hip/runtime/inkling/forward.h"
#include "core/backend.h"
#include "core/memory/kv_pool.h"
#include "core/memory/kv_rows.h"
#include "core/memory/resident_slots.h"
#include "core/scratch_loan.h"

namespace tona::gpu::inkling {

class Backend final : public backend::Backend {
public:
    // max_ctx: the context asked for; the backend keeps what the VRAM left after the weights allows (see max_ctx())
    Backend(const Inkling2LoopModel& m, int64_t max_ctx, const Gguf* drafter = nullptr);

    backend::Info info() const override;
    bool needs_warm_up() const override { return true; }
    // Two conversations share the global KV rows in two regions (core/memory/kv_regions.h); the recurrent state, the
    // window rings and the drafter's state are one set of device buffers that use_slot swaps through the host (about
    // 0.1 s) on the first pass of the other conversation. The engine runs as many slots as the table the installer
    // offers agents from says (kvrows::engine_slots), and one at a time in turns (slot_state_swap).
    static constexpr int kSlots = 2;
    int seqs() const override {
        return std::min(kSlots, kvrows::engine_slots("inkling-2-mini-iq3_s", kvrows::Backend::Hip));
    }
    int slot() const override { return rs_.cur(); }
    bool slot_active(int s) const override { return rs_.active(s); }
    void use_slot(int s) override;
    bool deactivate_slot(int s) override;
    bool slot_state_swap() const override { return true; }
    void load_slot() override { ensure_loaded(); }
    // Test only: the next import of a conversation's state into the device fails once
    void inject_swap_fault() override { rs_.inject_import_fault(); }
    bool kv_reserve(int64_t positions) override;
    bool kv_fits(int slot, int64_t positions) const override { return rs_.fits(slot, positions); }
    backend::KvPoolStats kv_pool_stats() const override { return kv_pool_.snapshot(); }
    bool vram_tick() override;
    bool take_park_request() override { return vram_tick_.take_park_request(); }
    // The cache block of the global layers (lend.hip): the used rows of every conversation go to host memory for the
    // time of the loan and back to the same addresses
    void* lend_scratch(size_t bytes) override;
    void return_scratch() override;
    size_t lend_capacity() const override;
    int kv_blocker() const override { return rs_.blocker(); }
    // expert_hits: picks of experts in VRAM; gpu_direct: picks of experts the card reads from host RAM; upload_bytes:
    // the bytes of those reads (read_counts.h). Reads the device counters, so call it between passes.
    const backend::Stats& stats() const override;
    const float* forward(const int32_t* tokens, int nb) override;
    const float* forward_multi(const int* slots, const int* n, int k, const int32_t* tok) override;
    void commit(int m) override;
    void prefill(const int32_t* tokens, int n, std::vector<float>* nll) override;
    bool set_image_rows(const backend::ImageRows* rows) override;
    int prefill_chunk() const override { return fwd_->chunk(); }
    void reset() override;
    int64_t pos() const override { return (int64_t)sl().tokens.size(); }
    int64_t max_ctx() const override { return max_ctx_; }
    const std::vector<int32_t>& tokens() const override { return sl().tokens; }

    void save_state() override;
    void load_state() override;
    bool has_state() const override { return sl().has_saved; }
    const std::vector<int32_t>& snap_tokens() const override { return sl().snap_tokens; }
    const std::vector<int32_t>& snap_tokens_of(int s) const override { return slots_[(size_t)s].snap_tokens; }
    void stash(backend::HostSnap& s) const override;
    size_t stash_bytes() const override;
    bool stash_in_pieces() const override { return true; }
    std::vector<size_t> stash_plane_bytes() const override;
    void stash_head(backend::HostSnap& s) const override;
    const uint8_t* stash_kv_rows(size_t plane, size_t row0, size_t rows, uint8_t* scratch) const override;
    void unstash(const backend::HostSnap& s) override;
    bool snap_fits(const backend::HostSnap& s) const override;
    size_t state_bytes() const override;
    size_t dring_bytes() const override { return 0; }
    size_t kv_row_bytes() const override { return kv_row_; }

    void set_draft_anchor(int32_t tok) override { sl().draft_anchor = tok; }
    const backend::PassCosts* pass_costs() const override;
    void draft(int m, const float* emb, int nb) override;
    bool draft_lilicorr_result(std::vector<int32_t>& tokens, std::vector<float>& probs) const override;

private:
    [[noreturn]] static void unsupported(const char* what);

    const Inkling2LoopModel& m_;
    int64_t max_ctx_;
    std::unique_ptr<Forward> fwd_;
    mutable backend::Stats stats_;
    // What one conversation holds besides its rows
    struct Slot {
        std::vector<int32_t> tokens, snap_tokens, last_tokens;
        backend::Bytes saved_state;  // the state at the save point (save_state), also what a stash carries
        backend::Bytes live_state;   // the state of the device buffers while another conversation has them
        backend::Bytes live_feat;    // the target features of its last pass (drafter input), same time
        std::vector<int32_t> draft_toks;
        std::vector<float> draft_probs;
        int32_t draft_anchor = 0;
        int pending = 0;  // tokens run by forward() and not yet committed
        bool has_saved = false, live_valid = false;
    };
    Slot& sl() { return slots_[(size_t)rs_.cur()]; }
    const Slot& sl() const { return slots_[(size_t)rs_.cur()]; }
    // The device buffers hold the state of the current conversation: the other's goes to host memory, this one's comes
    // back (or starts empty); `import` false: the caller overwrites the state at once
    void ensure_loaded(bool import = true);
    void sync_kv_pool();

    std::array<Slot, kSlots> slots_;
    // What ResidentSlots asks of this backend (core/memory/resident_slots.h): the copies of the state and the rows
    struct SwapOps {
        Backend& b;
        void bind(int64_t row0, int64_t rows) { b.fwd_->set_region(row0, rows); }
        void move_rows(int64_t from, int64_t to, int64_t n) { b.fwd_->move_rows(from, to, n); }
        void export_live(int slot);
        void import_live(int slot) {
            b.fwd_->import_state(b.slots_[(size_t)slot].live_state.data());
            b.fwd_->import_feat(b.slots_[(size_t)slot].live_feat.data());
        }
        void blank() { (*b.fwd_).reset(); }
        void drop(int slot) { b.slots_[(size_t)slot] = Slot{}; }
        void drop_copy(int slot) {
            b.slots_[(size_t)slot].live_state.clear(), b.slots_[(size_t)slot].live_feat.clear();
            b.slots_[(size_t)slot].live_valid = false;
        }
        bool has_copy(int slot) const { return b.slots_[(size_t)slot].live_valid; }
    };
    SwapOps ops_{*this};
    backend::ResidentSlots<SwapOps, kSlots> rs_{ops_};
    backend::ScratchLoan loan_;
    HipVramTicker vram_tick_;
    backend::KvPool kv_pool_;
    std::vector<uint8_t> parked_;  // the live rows of both conversations while the block is lent
    std::vector<backend::RowSpan> live_rows() const;
    std::vector<float> logits_;  // [BMAX][vocab_real]
    size_t kv_row_ = 0;
};

}  // namespace tona::gpu::inkling
