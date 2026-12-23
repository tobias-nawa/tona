// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The text a backend gives when the model does not fit the card at start: what the model needs, what is free, what
// other programs hold, and what helps. One function for every backend so the sentence, the units (decimal GB, as in
// `tona setup`) and the advice are the same everywhere.
#pragma once

#include <cstdint>
#include <format>
#include <string>

namespace tona::backend {

struct MemoryRefusal {
    std::string model;                          // name shown to the user, for example "Ministral 3"
    int64_t needed_bytes = 0;                   // weights, buffers and the smallest context
    int64_t reserve_bytes = 0;                  // headroom kept free for other programs
    int64_t free_bytes = 0;                     // free right now
    int64_t total_bytes = 0;                    // the whole card (or the pool on unified memory)
    int64_t held_by_others = -1;                // bytes other programs hold; -1 when unknown
    const char* what = "graphics card memory";  // "memory" on a Mac
};

// The wording starts with "Not enough": the client recognizes a failed start for lack of memory by such words
// (client/server_log.cpp is_memory_error) and then points the user to the next step.
inline std::string memory_refusal_text(const MemoryRefusal& r) {
    const auto gb = [](int64_t b) { return static_cast<double>(b) / 1e9; };
    std::string t = std::format("Not enough {} for {}: it needs {:.1f} GB plus {:.1f} GB kept free for other programs",
                                r.what, r.model, gb(r.needed_bytes), gb(r.reserve_bytes));
    if (r.total_bytes > 0 && r.total_bytes < r.needed_bytes + r.reserve_bytes)
        return t + std::format(", and this device has {:.1f} GB in total. Choose a smaller model.", gb(r.total_bytes));
    t += std::format(", but only {:.1f} GB are free", gb(r.free_bytes));
    if (r.held_by_others > 0) t += std::format(" ({:.1f} GB are used by other programs)", gb(r.held_by_others));
    if (r.held_by_others == 0) return t + ". Choose a smaller model.";
    return t + ". Close programs that use the graphics card, or choose a smaller model.";
}

}  // namespace tona::backend
