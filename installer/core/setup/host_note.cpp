// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/setup/host_note.h"

#include <cmath>
#include <format>

#include "core/setup/kv_plan.h"

namespace tona::install {

std::optional<Note> host_ram_note(const std::string& backend, const Settings& s) {
    int64_t missing = 0;
    kv_engine_ctx(backend, s, s.ctx, 0, 0, &missing);
    if (missing <= 0) return std::nullopt;
    return Note{true, std::format("This model needs about {:.0f} GB more free RAM on this machine: the part that does "
                                  "not fit on the card is read from RAM, and the rest must stay free for other "
                                  "programs. Choose a smaller model or free some RAM.",
                                  std::ceil(static_cast<double>(missing) / 1e9))};
}

}  // namespace tona::install
