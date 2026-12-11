// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Interface of a backend: everything the generator and the server need from a forward pass. One call computes a
// whole pass (no single ops), so every backend can exploit its platform (megakernel on gfx1200, Metal, CUDA, ...).
// No backend gets an abstraction in its hot path: one indirect call per pass (checked on gpu::Mega with bench-set
// before and after). A backend that cannot do something (e.g. no DFlash drafter) throws when called;
// the generator asks has_mtp() first and uses DFlash only if it is loaded.
//
// Sequence of a pass: forward(tokens, nb) or forward_multi over several slots, then exactly one commit(m) per
// participating slot. Slots: sequences with their own state; use_slot selects the active one and all other calls
// apply to it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "base/env.h"
#include "core/image_rows.h"
#include "core/memory/kv_pool.h"

namespace tona::backend {

constexpr int BMAX = 8;  // tokens per pass
constexpr int SMAX = 4;  // sequences with their own state (slots)

// TONA_DETERMINISTIC: every width computes bit-identically (passes up to 4 tokens in the server, no k_wide); otherwise
// passes up to 8 with k_wide from 6, where the dense part rounds differently (f16 instead of int8)
inline bool deterministic() {
    static const bool on = env::flag("TONA_DETERMINISTIC");
    return on;
}

// Counters; every backend fills what it has (the rest stay 0)
struct Stats {
    int64_t expert_hits = 0, expert_misses = 0;
    int64_t early_hits = 0, early_misses = 0;  // of those, in the first 10 passes after a prefill (extra slots refill)
    double upload_bytes = 0;
    int64_t launches = 0;
    int64_t yields = 0;  // kernel pauses because the CPU took too long (then restart from that step)
    double read_s = 0, wait_s = 0, select_s = 0;  // CPU: read misses; wait for the router message; selection
    int64_t cpu_experts = 0, fills = 0, gpu_direct = 0,
            dropped =
                0;  // experts computed by the CPU (counted per pass and layer); refilled; dropped (TONA_MISS_DROP)
    double cpu_s = 0, fill_s = 0;                                     // CPU: compute experts; read for refilling
    int64_t prefetched = 0, prefetch_used = 0, prefetch_checked = 0;  // prefetched; of those used; checked
    double prefetch_wait_s = 0;                                       // CPU: wait for prefetching
    int64_t mtp_passes = 0, mtp_stale = 0;  // MTP passes; entries without a known h (computed with 0)
    int64_t mtp_dyn = 0;                    // rows loaded into the truncated head on demand
    double mtp_pf_s = 0;                    // prefill: MTP entries of the prompt
    int64_t multi_passes = 0;               // passes over several sequences
    int64_t mtp_multi = 0,
            mtp_multi_diff = 0;  // MTP steps of several sequences; of those different from running alone (check mode)
    // Union of the experts per layer in passes with several tokens (sum, count), split by sequences
    double uni_single = 0, uni_multi = 0;
    int64_t uni_single_n = 0, uni_multi_n = 0;
    int64_t oea_swapped = 0, oea_short = 0;  // OEA: experts beyond the own top-k taken; slots left empty
    // TONA_TOKHIST: union experts of single-sequence passes by pass width and by number of tokens using them
    int64_t tokhist[9][9] = {};
    int64_t nan_rows = 0;       // tokens whose router logits held a NaN or inf (decode selection)
    bool nan_reported = false;  // the warning of this request has been printed
};

// Proposal of the MTP head: token and its probability
struct MtpPick {
    int32_t token = -1;
    double q = 0;
};

// A vector whose resize leaves new bytes uninitialized. Writing zeros first costs a second pass over up to 16 GB
// (measured at 30K tokens: 80 ms of the 140 ms of a stash, research/measurements/2026-11-01-stash-hang.md).
// Safety: a HostSnap is complete or empty. Its bytes are written in full by exactly two places: Mega::stash (all of
// state, KV and pool in one copy; on a stall, an exception or any other way out it resets the snapshot to empty) and
// read_checkpoint (all bytes read from the file, else it resets the snapshot). The checkpoint writer and unstash see
// only snapshots those two returned successfully; stash_current drops the entry if stash throws.
template <class T>
struct DefaultInitAllocator : std::allocator<T> {
    template <class U>
    struct rebind {
        using other = DefaultInitAllocator<U>;
    };
    using std::allocator<T>::allocator;
    template <class U>
    void construct(U* p) noexcept(std::is_nothrow_default_constructible_v<U>) {
        ::new (static_cast<void*>(p)) U;
    }
    template <class U, class... A>
    void construct(U* p, A&&... a) {
        // A byte copy for trivial types: the placement new made g++-14 -O3 report a 32-byte write into the
        // 1..15-byte buffer of a vector::resize (-Wstringop-overflow, false positive in the dead move loop).
        if constexpr (std::is_trivially_copyable_v<U> && sizeof...(A) == 1 &&
                      (std::is_same_v<std::remove_cvref_t<A>, U> && ...)) {
            // g++ 14 reports this store as 1 byte into a region of size 0 (dead path of vector::resize, GCC bug 114945,
            // fixed in later releases); the location is this line, so the pragma silences only this one store there
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ == 14
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wstringop-overflow"
#endif
            (std::memcpy(static_cast<void*>(p), std::addressof(a), sizeof(U)), ...);
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ == 14
#pragma GCC diagnostic pop
#endif
        } else {
            ::new (static_cast<void*>(p)) U(std::forward<A>(a)...);
        }
    }
};
using Bytes = std::vector<uint8_t, DefaultInitAllocator<uint8_t>>;

// State of a sequence in RAM (stash/unstash); the content belongs to the backend
struct HostSnap {
    std::vector<int32_t> tokens;
    int64_t pos = 0;
    int commit = 0, parity = 0;
    int64_t rope_delta = 0;  // M-RoPE: RoPE position minus cache index after the last image (0: text only)
    Bytes state, kv, pool, dring;
    size_t bytes() const { return state.size() + kv.size() + pool.size() + dring.size(); }
};

// Plane layout of HostSnap::kv and HostSnap::pool for prefix sharing across checkpoints.
// HostSnap::kv holds kv_plane_bytes.size() contiguous planes; plane i holds pos * kv_plane_bytes[i] bytes.
// HostSnap::pool (when pool_planes > 0) holds pool_planes contiguous planes of pool_row_bytes per row, where the
// first (prefix_tokens / pool_block) rows depend only on tokens [0 .. prefix_tokens).
// Empty kv_plane_bytes means the backend keeps an opaque layout (stash stores whole buffers).
struct SnapLayout {
    std::vector<size_t> kv_plane_bytes;
    size_t pool_planes = 0;
    size_t pool_row_bytes = 0;
    uint32_t pool_block = 0;

    bool splittable() const { return !kv_plane_bytes.empty(); }
    size_t kv_bytes_per_token() const {
        size_t s = 0;
        for (size_t b : kv_plane_bytes) s += b;
        return s;
    }
    bool operator==(const SnapLayout&) const = default;
};

// Memory and layout for /status and the log
struct Info {
    std::string name;  // e.g. "hip-gfx1200"
    size_t vram_bytes = 0, pinned_bytes = 0, kv_bytes = 0;
    bool kv_host = false;  // KV in RAM instead of VRAM
    int expert_slots = 0;  // experts per layer in fast memory
};

// Costs (ms) the server's width choice of speculative decoding weighs against the expected tokens: a pass of width 1 to
// BMAX of one conversation with the MTP head, a pass of N tokens across conversations, a chained head step and the
// head's fill. Fixed per backend, so the width depends on the request alone. A backend without its own numbers returns
// nullptr from pass_costs() and the server keeps its start values, measured on gpu::Mega (engine/server/generator.h).
struct PassCosts {
    double pass[BMAX + 1] = {}, multi[BMAX + 1] = {};
    double step = 0, fill = 0;
    double dflash_pass[BMAX + 1] = {};
    double dflash_drf = 0;
    // True when forward_multi runs each slot in its own pass (up to BMAX tokens per slot) instead of one shared pass
    // capped at BMAX tokens across all slots; the generator then plans each slot's draft width independently.
    bool serial_multi = false;
    // Default of the cycle gate (spec/cycle_gate.h); TONA_DRAFT_GATE overrides it. Off here: on hip-gfx1200 the gate
    // costs 7 % decode at 2K and gains 2 % at 16K (research/measurements/2026-11-30-cuda-effect-on-hip-gfx1200.md);
    // a plan turns it on where it was measured to pay
    bool dflash_gate = false;
};

// Optional mid-prefill yield hook for backends that run long layer-major prefill groups (e.g. HIP layered prefill).
// When fn is set and budget_ms > 0, the backend may pause at safe layer boundaries once elapsed time reaches
// budget_ms, invoke fn(elapsed_ms) (or 0 when fixed_window is true) with loans returned, and resume on the same slot
// without shrinking the chunk size.
struct PrefillYield {
    std::function<void(double)> fn;
    double budget_ms = 0;
    bool fixed_window = false;
    std::function<double()> clock_ms;  // optional clock in ms (tests); empty uses steady_clock
};

// Extensible base for all model backends (text, embedding, vision, audio).
enum class Modality { Text, Embed, Vision, Audio };

class BackendBase {
public:
    virtual ~BackendBase() = default;
    virtual Info info() const = 0;
    virtual Modality modality() const = 0;
};

class Backend : public BackendBase {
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
    virtual void set_prefill_yield(const PrefillYield&) {}
    // Rows of the images in the next prefill (for the virtual ids in its tokens, backend/image_rows.h); nullptr clears.
    // A backend that cannot take images returns false and the server refuses image requests for it
    virtual bool set_image_rows(const ImageRows* rows) {
        (void)rows;
        return false;
    }
    // Between passes, from the engine thread: housekeeping of the backend (the VRAM governor). True: call again every
    // 250 ms while idle; false: nothing to do ever (the default)
    virtual bool vram_tick() { return false; }
    // True once after the backend asked to park an idle conversation (KvPool request_park under Work priority); the
    // caller parks one and the request is cleared
    virtual bool take_park_request() { return false; }
    virtual void reset() = 0;            // back to position 0
    virtual void recover() { reset(); }  // after an error in a pass: make the state usable again
    virtual int64_t pos() const = 0;
    virtual int64_t max_ctx() const = 0;
    virtual const std::vector<int32_t>& tokens() const = 0;  // accepted tokens up to pos()

    // Save point in the backend and stashed sequences in RAM (optional: defaults report no state/stash support)
    virtual void save_state() {}
    virtual void load_state() { throw std::runtime_error("backend: load_state is not supported"); }
    virtual bool has_state() const { return false; }
    virtual const std::vector<int32_t>& snap_tokens() const {
        static const std::vector<int32_t> empty;
        return empty;
    }
    virtual const std::vector<int32_t>& snap_tokens_of(int) const { return snap_tokens(); }
    virtual void stash(HostSnap&) const { throw std::runtime_error("backend: stash is not supported"); }
    // Bytes stash() will allocate for the current restore point (0 without one); lets the caller decide before the copy
    virtual size_t stash_bytes() const { return 0; }
    virtual void unstash(const HostSnap&) { throw std::runtime_error("backend: unstash is not supported"); }
    virtual bool snap_fits(const HostSnap&) const { return false; }
    virtual SnapLayout snap_layout() const { return {}; }
    virtual size_t state_bytes() const { return 0; }
    virtual size_t dring_bytes() const { return 0; }
    virtual size_t kv_row_bytes() const { return 0; }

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

    // DFlash drafter: catch up m committed features, draft a block of nb with emb
    virtual void set_draft_anchor(int32_t) {}
    virtual void draft(int, const float*, int) { throw std::runtime_error("backend: DFlash draft is not supported"); }
    virtual const float* draft_logits() const { return nullptr; }
    virtual const float* draft_gate() const { return nullptr; }
    // LiLiCorr drafter outputs (null when unused): post-output_norm hidden states [nb - 1][d] and anchor context
    // g_{pos-1} [d]
    virtual const float* draft_hidden() const { return nullptr; }
    virtual const float* draft_anchor() const { return nullptr; }
    // Optional GPU-evaluated LiLiCorr result: returns true and fills tokens/probs when the backend already scored
    // the lattice on device (avoiding the logits D2H copy). False falls back to CPU ref::DFlash::select_lilicorr.
    virtual bool draft_lilicorr_result(std::vector<int32_t>& tokens, std::vector<float>& probs) const {
        (void)tokens;
        (void)probs;
        return false;
    }

    // MTP head: fill catches up the entries to pos() - 1, with next >= 0 also next (proposal behind it);
    // step: tok behind the last entry; step_multi: one per slot, in one pass
    virtual bool has_mtp() const { return false; }
    virtual const PassCosts* pass_costs() const { return nullptr; }
    virtual MtpPick mtp_fill(int32_t) { throw std::runtime_error("backend: MTP is not supported"); }
    virtual MtpPick mtp_step(int32_t) { throw std::runtime_error("backend: MTP is not supported"); }
    virtual void mtp_step_multi(const int*, const int32_t*, int, MtpPick*) {
        throw std::runtime_error("backend: MTP is not supported");
    }
    virtual void mtp_keep_logits(bool) {}  // proposal logits to the host (sampling)
    virtual const float* mtp_logits() const { return nullptr; }
    virtual size_t mtp_rows() const { return 0; }
    virtual int32_t mtp_token(size_t) const { return -1; }  // token of row r of mtp_logits (< 0: free)

    // The server is idle and expects a request soon (on), or a request is coming (off; returns when the hold has
    // stopped). A backend whose GPU needs no help to keep its clock ignores it (server/hold_controller.h)
    virtual void clock_hold(bool on) { (void)on; }

    // True when the backend benefits from a short warm-up pass after load before serving traffic (e.g. HIP kernel/clock
    // cold start; overridden by TONA_WARMUP=0/1 in server/warm_up_text.cpp).
    virtual bool needs_warm_up() const { return false; }
};

using TextBackend = Backend;

}  // namespace tona::backend
