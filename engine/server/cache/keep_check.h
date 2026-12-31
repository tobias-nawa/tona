// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Which slot a request may take without costing a conversation its state (cache/keep_check.cpp).
#pragma once

#include <string>
#include <vector>

#include "server/generator.h"

namespace tona::server {

struct KeepRule {
    // The conversation in the current slot is not worth a stash, or a copy of it exists already
    static bool spare(Generator& g);
    // The conversation in `slot` survives `prompt` taking the slot; false: `held_tokens` and `why` describe what is
    // missing. Leaves the slot it found current.
    static bool keeps(Generator& g, int slot, const std::vector<int32_t>& prompt, size_t& held_tokens,
                      std::string& why);
    // True when disk_only_write() can fit a whole copy or a pieces head+row within RAM and writer limits.
    static bool disk_ram_fits(const Generator& g, double bytes);

private:
    static bool kept_elsewhere(Generator& g);
    static void explain(Generator& g, int slot, std::string& why);
};

}  // namespace tona::server
