// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Interface of a backend: everything the generator and the server need from a forward pass. One call computes a
// whole pass (no single ops), so every backend can exploit its platform (megakernel on gfx1200, Metal, CUDA, ...).
// No backend gets an abstraction in its hot path: BackendBase is the primary base, so forward(), forward_multi(), and
// commit() stay in the primary vtable with one indirect call per pass (checked on gpu::Mega with bench-set before and
// after). Optional state stashing and speculative decoding live on StashableBackend and SpeculativeBackend facets
// (core/backend_facets.h), queryable via non-throwing as_stashable() / as_speculative().
//
// Sequence of a pass: forward(tokens, nb) or forward_multi over several slots, then exactly one commit(m) per
// participating slot. Slots: sequences with their own state; use_slot selects the active one and all other calls
// apply to it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "core/backend_facets.h"
#include "core/backend_stats.h"
#include "core/backend_types.h"
#include "core/image_rows.h"
#include "core/memory/kv_pool.h"

namespace tona::backend {

class Backend : public BackendBase, public StashableBackend, public SpeculativeBackend {
public:
    ~Backend() override = default;
    Modality modality() const override { return Modality::Text; }
    virtual const Stats& stats() const = 0;

    // Pass: nb tokens from pos(); logits [nb][vocab] until the next call. forward_multi: k slots, n[i] tokens per
    // slot back to back in tok, logits in the same order. Then commit(m) per slot, 1 <= m <= n
    virtual const float* forward(const int32_t* tokens, int nb) = 0;
    virtual const float* forward_multi(const int* slots, const int* n, int k, const int32_t* tok) = 0;
    virtual void commit(int m) = 0;
    // Prompt: n tokens from pos() in chunks (prefill_chunk() > 0: own path; 0: forward only); nll: -log p per token
    virtual void prefill(const int32_t* tokens, int n, std::vector<float>* nll = nullptr) = 0;
    virtual int prefill_chunk() const { return 0; }
    // True when the backend honors set_prefill_yield() inside prefill() at layer or group boundaries.
    virtual bool supports_prefill_layer_yield() const { return false; }
    // Longest stall of the other conversations this backend promises while it yields inside a prefill (ms, 0: it
    // yields by the slice budget alone). The hook of set_prefill_yield() then shortens the slice to it
    virtual double prefill_pause_ms() const { return 0; }
    virtual void set_prefill_yield(const PrefillYield&) {}
    // Stop predicate for the next prefill() calls (empty: none). Called on the prefill thread only, up to once per
    // layer, so it must be cheap and must not block; when it returns true the backend stops at its next safe boundary,
    // leaves the slot as at a chunk boundary or as reset, and throws PrefillAborted. The base keeps the predicate;
    // every chunk loop of a prefill() calls throw_if_prefill_aborted() at its chunk boundary
    // (tools/tests/test_prefill_abort.py).
    virtual void set_prefill_abort(std::function<bool()> stop) { prefill_abort_ = std::move(stop); }
    const std::function<bool()>& prefill_abort() const { return prefill_abort_; }
    bool prefill_abort_requested() const { return prefill_abort_ && prefill_abort_(); }
    void throw_if_prefill_aborted() const {
        if (prefill_abort_requested()) throw PrefillAborted();
    }
    // Rows of the images in the next prefill (for the virtual ids in its tokens, core/image_rows.h); nullptr clears.
    // A backend that cannot take images returns false and the server refuses image requests for it
    virtual bool set_image_rows(const ImageRows* rows) {
        (void)rows;
        return false;
    }
    // Device memory for the image encoder for the time of one encode, `bytes` long, from an arena the backend owns
    // anyway (the borrowed expert slots of the prefill); the slots in it are dropped and refill by misses. Null: none
    // (the default), and the encoder allocates for itself. Only on the engine thread, when no pass runs and no prefill
    // is in progress, a yielded one included (it still holds the arena as its pool): a backend throws std::logic_error
    // when called otherwise or while an earlier loan is open. Every loan ends with return_scratch().
    virtual void* lend_scratch(size_t bytes) {
        (void)bytes;
        return nullptr;
    }
    virtual void return_scratch() {}
    // The most lend_scratch can hand out now (0: nothing, or not known); for the log line of a caller that asked for
    // more than that
    virtual size_t lend_capacity() const { return 0; }
    // Between passes, from the engine thread: housekeeping of the backend (the VRAM governor). True: call again every
    // 250 ms while idle; false: nothing to do ever (the default)
    virtual bool vram_tick() { return false; }
    // True once after the backend asked to park an idle conversation (KvPool request_park under Work priority); the
    // caller parks one and the request is cleared
    virtual bool take_park_request() { return false; }
    // Between passes, from the engine thread: room in the current slot's KV for `positions` positions. A backend whose
    // KV grows in steps allocates the step that holds them, on a failed allocation the largest smaller one that still
    // does; positions past max_ctx() count as max_ctx(). False: they do not fit and the conversation is unchanged.
    // Default: the whole context is held from the load, nothing to allocate.
    virtual bool kv_reserve(int64_t positions) { return (void)positions, true; }
    // Read-only: would the conversation on `slot` (active or cold, not necessarily the current one) get the rows for
    // `positions` positions, as kv_reserve would, with nothing changed? A parked conversation is resumed only when
    // this holds, so it does not come back to fail again. Default: true, the whole context is held from the load.
    virtual bool kv_fits(int slot, int64_t positions) const { return (void)slot, (void)positions, true; }
    // After a kv_reserve that failed: the slot whose rows are in the way (it holds the memory the current slot needs),
    // else -1. The caller may park that slot if no stream runs on it and ask again (server/generator.cpp)
    virtual int kv_blocker() const { return -1; }
    // The slots share one set of device state that use_slot swaps through the host on the first pass of another slot
    // (the recurrent state of Inkling: about 0.1 s). The server then runs one slot at a time in turns instead of one
    // pass per slot, and does not interleave a prefill with the decode of another conversation.
    virtual bool slot_state_swap() const { return false; }
    // Makes the state of the current slot resident now instead of at its next pass, so a swap can be timed
    virtual void load_slot() {}
    // Test only: the next swap of a conversation's state into the device fails once (backends with slot_state_swap)
    virtual void inject_swap_fault() {}
    virtual void reset() = 0;            // back to position 0
    virtual void recover() { reset(); }  // after an error in a pass: make the state usable again
    virtual int64_t pos() const = 0;
    virtual int64_t max_ctx() const = 0;
    virtual const std::vector<int32_t>& tokens() const = 0;  // accepted tokens up to pos()

    // Non-throwing capability queries for optional facets (returns nullptr when unsupported).
    virtual StashableBackend* as_stashable() {
        return stash_capable() ? static_cast<StashableBackend*>(this) : nullptr;
    }
    virtual const StashableBackend* as_stashable() const {
        return stash_capable() ? static_cast<const StashableBackend*>(this) : nullptr;
    }
    virtual SpeculativeBackend* as_speculative() {
        return speculative_capable() ? static_cast<SpeculativeBackend*>(this) : nullptr;
    }
    virtual const SpeculativeBackend* as_speculative() const {
        return speculative_capable() ? static_cast<const SpeculativeBackend*>(this) : nullptr;
    }

    // Slots (defaults represent a single-sequence backend)
    virtual int seqs() const { return 1; }
    virtual int slot() const { return 0; }
    virtual bool slot_active(int) const { return true; }
    virtual void use_slot(int s) {
        if (s != 0) throw std::logic_error("backend: one sequence only");
    }
    virtual bool deactivate_slot(int) { return false; }
    // Unified dynamic KV memory pool telemetry (VRAM VMM, stepped GTT, slot counts, priority mode)
    virtual KvPoolStats kv_pool_stats() const {
        KvPoolStats st;
        st.slots_total = seqs();
        for (int i = 0; i < seqs(); i++) (slot_active(i) ? st.slots_active : st.slots_cold)++;
        st.priority = priority();
        st.headroom_bytes = static_cast<size_t>(effective_vram_reserve_mb(st.priority)) << 20;
        st.vram_reserve_floor_bytes = st.headroom_bytes;
        st.vram_effective_reserve_bytes = st.headroom_bytes;
        return st;
    }

    // The server is idle and expects a request soon (on), or a request is coming (off; returns when the hold has
    // stopped). A backend whose GPU needs no help to keep its clock ignores it (server/hold_controller.h)
    virtual void clock_hold(bool on) { (void)on; }

    // True when the backend benefits from a short warm-up pass after load before serving traffic (e.g. HIP kernel/clock
    // cold start; overridden by TONA_WARMUP=0/1 in server/warm_up_text.cpp).
    virtual bool needs_warm_up() const { return false; }

private:
    std::function<bool()> prefill_abort_;
    bool stash_capable() const {
        return has_state() || snap_layout().splittable() || state_bytes() > 0 || kv_row_bytes() > 0 ||
               stash_bytes() > 0;
    }
    bool speculative_capable() const {
        return has_mtp() || draft_logits() != nullptr || draft_gate() != nullptr || draft_hidden() != nullptr ||
               pass_costs() != nullptr;
    }
};

// Sets a backend's prefill abort for a scope and clears it on every exit, exceptions included. An empty predicate
// changes nothing, so a nested scope without one keeps the outer predicate.
class ScopedPrefillAbort {
public:
    ScopedPrefillAbort(Backend& b, std::function<bool()> stop) : b_(b), set_((bool)stop) {
        if (set_) b_.set_prefill_abort(std::move(stop));
    }
    ~ScopedPrefillAbort() {
        if (set_) b_.set_prefill_abort({});
    }
    ScopedPrefillAbort(const ScopedPrefillAbort&) = delete;
    ScopedPrefillAbort& operator=(const ScopedPrefillAbort&) = delete;

private:
    Backend& b_;
    bool set_;
};

using TextBackend = Backend;

}  // namespace tona::backend
