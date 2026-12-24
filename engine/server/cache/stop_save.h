// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Which conversations go to the SSD when the server stops, and in what time. Pure arithmetic (tested without a GPU):
// a conversation is worth a file when writing it takes less time than computing it again, and the files together must
// fit into the time that the service manager gives the stop.
#pragma once

#include <algorithm>
#include <cstddef>
#include <functional>
#include <vector>

namespace tona::server {

// First guess of the write rate of the SSD before a file was written: the floor rate of a copy (base/stall.h), which a
// running SSD or USB stick passes by far
inline constexpr double kFloorWriteBytesPerS = 250e6;

// A file written in pieces is cut into this many pieces by time, so that the time limit and a second stop signal are
// seen after a 32nd of the budget at most
inline constexpr double kStopPiecesPerBudget = 32;

struct StopSaveLimits {
    double budget_s = 0;          // time for all files together
    std::function<bool()> abort;  // a second stop signal: end at once
    bool state_valid = true;      // false: a request was running when the engine stopped, its state is not a chat end
};

struct StopSaved {
    int files = 0, skipped = 0;
    double bytes = 0, seconds = 0;
};

struct StopCandidate {
    size_t tokens = 0;   // the conversation computed again takes tokens / prefill rate
    double bytes = 0;    // size of the file
    double stash_s = 0;  // time to get the state out of VRAM (0 for an entry that is in RAM already)
    int source = -1;     // -1: the state in VRAM, else the index of the stash entry
};

struct StopRates {
    double write_bytes_s = 0;  // measured; 0: not yet, the floor stands in
    double prefill_tok_s = 0;
    double rate() const { return write_bytes_s > 0 ? write_bytes_s : kFloorWriteBytesPerS; }
};

inline double stop_write_s(const StopCandidate& c, const StopRates& r) { return c.stash_s + c.bytes / r.rate(); }

// The candidates (newest first) to write, in that order: each one only if its file is cheaper than computing it again,
// and only if it ends within what is left of `budget_s` (a file that would not be finished is not begun, a smaller
// one behind it may still fit). Returns indices into `newest_first`.
inline std::vector<size_t> choose_stop_saves(const std::vector<StopCandidate>& newest_first, const StopRates& r,
                                             double budget_s) {
    std::vector<size_t> out;
    double spent = 0;
    for (size_t i = 0; i < newest_first.size(); i++) {
        const StopCandidate& c = newest_first[i];
        if (r.prefill_tok_s <= 0 || c.bytes <= 0) continue;
        const double write_s = stop_write_s(c, r);
        if (write_s >= static_cast<double>(c.tokens) / r.prefill_tok_s) continue;  // reading the chat again is cheaper
        if (spent + write_s > budget_s) continue;
        spent += write_s;
        out.push_back(i);
    }
    return out;
}

}  // namespace tona::server
