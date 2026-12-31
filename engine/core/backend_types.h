// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Lightweight value types, constants, and base interface shared across backends, core planners, and the server.
// Separated from core/backend.h so headers that only need HostSnap, SnapLayout, PassCosts, Info, or BMAX/SMAX do not
// pull in the full Backend vtable, ImageRows, or KvPool headers.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "base/env.h"
#include "core/fresh_pages.h"

namespace tona::backend {

constexpr int BMAX = 8;  // tokens per pass
constexpr int SMAX = 4;  // sequences with their own state (slots)

// TONA_DETERMINISTIC: every width computes bit-identically (passes up to 4 tokens in the server, no k_wide); otherwise
// passes up to 8 with k_wide from 6, where the dense part rounds differently (f16 instead of int8)
inline bool deterministic() {
    static const bool on = env::flag("TONA_DETERMINISTIC");
    return on;
}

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
            // g++ 14+ reports this store on the dead move path of vector::resize (GCC bug 114945);
            // the location is this line, so the pragma silences only this one store there
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 14
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wstringop-overflow"
#endif
            (std::memcpy(static_cast<void*>(p), std::addressof(a), sizeof(U)), ...);
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 14
#pragma GCC diagnostic pop
#endif
        } else {
            ::new (static_cast<void*>(p)) U(std::forward<A>(a)...);
        }
    }
};
// Big blocks come straight from the system as fresh pages (core/fresh_pages.h)
using Bytes = std::vector<uint8_t, FreshPagesAllocator<uint8_t, DefaultInitAllocator<uint8_t>>>;

// One image inside cached tokens: where its rows start and the full identity (SHA-256 of the pixels, encoder grid).
// The 30-bit virtual row ids are a hash prefix and can be forced to collide, so a cached state may only serve a
// prompt whose images carry the same tags (server/image_tags.h).
struct ImageTag {
    uint64_t begin = 0;
    uint32_t rows = 0;
    int32_t px_w = 0, px_h = 0;
    std::array<uint8_t, 32> hash{};
    bool operator==(const ImageTag&) const = default;
};

// State of a sequence in RAM (stash/unstash); the content belongs to the backend
struct HostSnap {
    std::vector<int32_t> tokens;
    int64_t pos = 0;
    int commit = 0, parity = 0;
    int64_t rope_delta = 0;  // M-RoPE: RoPE position minus cache index after the last image (0: text only)
    Bytes state, kv, pool, dring;
    // The KV rows can be a read-only view into a mapped file instead of `kv` (server/checkpoint_file.h): `kv_owner`
    // keeps the mapping alive, kv_data()/kv_size() give the rows either way. Only a backend that overrides
    // stash_in_pieces() has to accept such a snapshot in unstash(); it copies, never keeps the pointer.
    std::shared_ptr<const void> kv_owner;
    const uint8_t* kv_view = nullptr;
    size_t kv_view_bytes = 0;
    const uint8_t* kv_data() const { return kv_view ? kv_view : kv.data(); }
    size_t kv_size() const { return kv_view ? kv_view_bytes : kv.size(); }
    std::vector<ImageTag> image_tags;  // images among `tokens` (empty for text); set by the server, not the backend
    size_t bytes() const { return state.size() + kv.size() + pool.size() + dring.size(); }  // owned bytes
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
    bool kv_host = false;        // KV in RAM instead of VRAM
    int expert_slots = 0;        // experts per layer in fast memory
    std::string kv_format = "";  // what the KV cache stores ("int8", "F16"); empty: the backend does not say
    // Why the backend runs without the drafter it was given (for /status and the log); empty: it runs the drafter, or
    // none was given. A backend that can drop a drafter by itself sets this, so that the status names what runs.
    std::string drafter_skipped = "";
    // Positions every attention layer reads from VRAM, so a client can use them at full speed; the rest of max_ctx is
    // in pinned RAM behind the PCIe link. -1: the whole context is fast.
    int64_t kv_fast_ctx = -1;
    // Unified memory: the part of vram_bytes that is heap in host RAM (buffers, KV, scratch). The mapped weights file
    // is not in it: its pages are clean page cache that the system drops by itself.
    size_t unified_heap_bytes = 0;
    // Host RAM that unloading the model gives back: the pinned buffers and the unified heap. The mapped weights file of
    // a card with its own memory is clean page cache that the kernel reclaims by itself, and the runtime's private
    // memory is small, so neither is counted.
    size_t host_bytes_freed_by_unload() const { return pinned_bytes + unified_heap_bytes; }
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
    // costs 7% decode at 2K and gains 2% at 16K (research/measurements/2026-11-30-cuda-effect-on-hip-gfx1200.md);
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
    double pause_ms = 0;               // longest stall of the others the backend promises; 0: the budget alone
};

// Thrown by Backend::prefill when the predicate of set_prefill_abort said stop: the client cancelled. Not an error: the
// engine closes the request as cancelled, never retries it and never reports a failed pass.
struct PrefillAborted : std::runtime_error {
    PrefillAborted() : std::runtime_error("cancelled") {}
};

// True when the stop predicate of a prefill (Backend::prefill_abort(), nullptr or empty: none) says stop. For prefill
// engines that hold no Backend: they drain what they queued, then throw PrefillAborted.
inline bool prefill_stop_requested(const std::function<bool()>* stop) { return stop && *stop && (*stop)(); }

// Mixin of a prefill engine that holds no Backend (a Metal runner): the predicate of Backend::prefill_abort(), set by
// the backend before each prefill(); aborted() is asked at every chunk boundary.
class PrefillStop {
public:
    void set_stop(const std::function<bool()>* stop) { stop_ = stop; }
    bool aborted() const { return prefill_stop_requested(stop_); }

private:
    const std::function<bool()>* stop_ = nullptr;
};

// Extensible base for all model backends (text, embedding, vision, audio).
enum class Modality { Text, Embed, Vision, Audio };

class BackendBase {
public:
    virtual ~BackendBase() = default;
    virtual Info info() const = 0;
    virtual Modality modality() const = 0;
};

}  // namespace tona::backend
