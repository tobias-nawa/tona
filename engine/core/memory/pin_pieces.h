// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A pinned expert tier in pieces (one piece is the experts of one layer): which pieces to pin at the start when not all
// of them fit, and which piece goes back to the system or comes back when the RAM governor asks. Pure host code; the
// backend only allocates, frees, and reloads (docs/architecture/expert-tiers.md section 5). A piece that is not
// pinned is read from the model file through the page cache.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "core/memory/give_back_order.h"
#include "core/memory/ram_governor.h"

namespace tona::backend {

struct PinPiece {
    int64_t bytes = 0;
    int64_t use = 0;  // how often the routers pick the piece's experts (profile counts summed); 0 without a profile
};

// The pieces to pin at the start: the most used first while they fit `budget`; a piece that does not fit is skipped
// and smaller ones after it still go in. Without a profile (all use 0) the first layers go in, in index order.
inline std::vector<bool> pin_start_set(const std::vector<PinPiece>& pieces, int64_t budget) {
    std::vector<uint32_t> by_use(pieces.size());
    for (uint32_t i = 0; i < by_use.size(); i++) by_use[i] = i;
    std::stable_sort(by_use.begin(), by_use.end(),
                     [&](uint32_t a, uint32_t b) { return pieces[a].use > pieces[b].use; });
    std::vector<bool> held(pieces.size(), false);
    int64_t left = budget;
    for (uint32_t i : by_use) {
        if (pieces[i].bytes > left) continue;
        held[i] = true;
        left -= pieces[i].bytes;
    }
    return held;
}

class PinPieces {
public:
    struct Step {
        std::vector<uint32_t> give;  // pieces to free now, least used first
        int64_t take = -1;           // the piece to pin again (most used of the given-back ones); -1: none
    };

    PinPieces() = default;
    // `held`: which pieces are pinned now, and the bytes they hold are the budget the tier may grow back to, never
    // beyond (the user's RAM limit decided it at the start); `reserve`: R of the governor (pin_governor_reserve)
    PinPieces(std::vector<PinPiece> pieces, std::vector<bool> held, int64_t reserve, bool have_profile)
        : pieces_(std::move(pieces)),
          held_(std::move(held)),
          cfg_(RamGovernorConfig::from_reserve(reserve)),
          gov_(cfg_),
          have_profile_(have_profile),
          budget_(held_bytes()) {}

    // One sample of the free RAM. The piece list the caller applies; it confirms each with gave() or took().
    Step step(RamSample s) {
        s.held = held_bytes();
        s.budget = budget_;
        const int64_t delta = gov_.step(s);
        Step out;
        if (delta < 0) {
            std::vector<int64_t> use(pieces_.size());
            for (size_t i = 0; i < use.size(); i++) use[i] = pieces_[i].use;
            int64_t freed = 0;
            for (uint32_t l : give_back_order(use, have_profile_)) {
                if (freed >= -delta) break;
                if (!held_[l]) continue;
                out.give.push_back(l);
                freed += pieces_[l].bytes;
            }
        } else if (delta > 0) {
            // a piece may only come back when it leaves the growth floor free, as every growth step does
            int64_t best = -1;
            for (size_t l = 0; l < pieces_.size(); l++) {
                if (held_[l] || s.free - pieces_[l].bytes < cfg_.grow_floor) continue;
                if (held_bytes() + pieces_[l].bytes > budget_) continue;
                if (best < 0 || pieces_[l].use > pieces_[static_cast<size_t>(best)].use) best = static_cast<int64_t>(l);
            }
            out.take = best;
        }
        return out;
    }

    void gave(uint32_t l) { held_[l] = false; }
    void took(uint32_t l) { held_[l] = true; }
    bool held(uint32_t l) const { return held_[l]; }
    size_t size() const { return pieces_.size(); }
    int64_t bytes(uint32_t l) const { return pieces_[l].bytes; }

    int64_t held_bytes() const {
        int64_t sum = 0;
        for (size_t i = 0; i < pieces_.size(); i++) sum += held_[i] ? pieces_[i].bytes : 0;
        return sum;
    }
    int64_t total_bytes() const {
        int64_t sum = 0;
        for (const PinPiece& p : pieces_) sum += p.bytes;
        return sum;
    }
    const RamGovernor& governor() const { return gov_; }

private:
    std::vector<PinPiece> pieces_;
    std::vector<bool> held_;
    RamGovernorConfig cfg_;
    RamGovernor gov_;
    bool have_profile_ = false;
    int64_t budget_ = 0;
};

}  // namespace tona::backend
