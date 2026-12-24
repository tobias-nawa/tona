// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The pinned expert tier of the CUDA backend under RAM pressure (docs/architecture/expert-tiers.md section 5): pinned
// memory cannot be swapped, so when other programs take the free RAM whole layers of pinned experts go back to the
// system, the least used first, and come back when the RAM has been free for a while. A layer that is not pinned is
// read from the model file through the page cache, with the same bytes. The planning is core/memory/pin_pieces.h; this
// class only paces it (at most every 250 ms, a layer back only when idle) and calls the model's hooks, which allocate
// and free.
#pragma once

#include <cstdint>
#include <functional>
#include <vector>

#include "core/memory/pin_pieces.h"

namespace tona::cuda {

// The pieces of a tier and which of them are pinned at the start
struct PinSet {
    std::vector<backend::PinPiece> pieces;
    std::vector<bool> held;
};

class HostExpsTier {
public:
    struct Hooks {
        std::function<void(uint32_t)> release;  // repoint the layer to the model file, then free its pinned memory
        std::function<bool(uint32_t)> reload;   // pin the layer again (false: could not, stays given back)
    };

    // `held`: the layers pinned at the start; `free_after_start`: the free RAM the start left (R of the governor is
    // that or the priority's reserve, whichever is less). TONA_RAM_GOVERNOR=0 and TONA_DETERMINISTIC leave it off.
    void start(std::vector<backend::PinPiece> pieces, std::vector<bool> held, bool have_profile, Hooks hooks,
               int64_t free_after_start);

    // Between passes and when idle. `copies_idle`: the compute and copy streams have finished, so nothing reads a
    // pinned layer. A layer comes back only when `idle` (no answer is running): the reload reads about 0.5 GB.
    void tick(bool idle, bool copies_idle);
    bool active() const { return on_; }

    // Test seam: the free RAM and the clock (seconds) the tier reads; the defaults are the machine's
    struct Sources {
        std::function<int64_t()> free_ram;
        std::function<double()> now_s;
    };
    void set_sources(Sources s) { src_ = std::move(s); }
    int64_t given_back_bytes() const { return gave_bytes_; }
    int64_t held_bytes() const { return pieces_.held_bytes(); }
    bool held(uint32_t l) const { return pieces_.held(l); }

private:
    static void log_pinned(const std::vector<backend::PinPiece>& pieces, const std::vector<bool>& held);
    double now() const;
    bool on_ = false;
    double last_s_ = -1, t0_ = 0;
    int64_t gave_bytes_ = 0;
    Hooks hooks_;
    Sources src_;
    backend::PinPieces pieces_;
};

}  // namespace tona::cuda
