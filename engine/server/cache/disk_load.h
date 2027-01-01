// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Whether and how a checkpoint file on the SSD is loaded into the running server (issue #1644). A whole load needs the
// file's bytes in free RAM next to the floor; a backend that takes a snapshot whose KV rows are a view into the mapped
// file needs only the parts that are copied. A load pays only if reading is quicker than computing the tokens it saves.
// A refused load is not an error: the prompt is computed. One log line per reason.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <filesystem>
#include <string>
#include <system_error>

#include "core/memory/budget.h"
#include "core/memory/priority.h"
#include "server/cache/checkpoint_policy.h"
#include "server/cache/disk_writer.h"

namespace tona::server {

enum class LoadMode { Refuse, Whole, Mapped };

inline uint64_t disk_file_bytes(const std::string& path) {
    std::error_code ec;
    const auto n = std::filesystem::file_size(path, ec);
    return ec ? 0 : static_cast<uint64_t>(n);
}

inline LoadMode load_mode(const CheckpointPolicy& policy, const OnDisk& od, size_t have, bool can_map) {
    static std::atomic_flag logged_ram, logged_rate;
    const double bytes = static_cast<double>(disk_file_bytes(od.path)), free = backend::free_ram_bytes();
    const bool whole = backend::transient_fits(bytes, free);
    // The copied parts are checked when the file is mapped (read_checkpoint_mapped, max_owned_bytes)
    if (!whole && !can_map) {
        if (!logged_ram.test_and_set())
            fprintf(stderr, "Checkpoint of %zu tokens on the SSD not loaded: %.1f GB do not fit into free RAM\n",
                    od.tokens.size(), bytes / 1e9);
        return LoadMode::Refuse;
    }
    if (!policy.load_pays(bytes, od.tokens.size() - std::min(have, od.tokens.size()))) {
        if (!logged_rate.test_and_set())
            fprintf(stderr, "Checkpoint of %zu tokens on the SSD not loaded: computing the tokens is quicker\n",
                    od.tokens.size());
        return LoadMode::Refuse;
    }
    return whole ? LoadMode::Whole : LoadMode::Mapped;
}

// Room for the parts of a mapped load that are copied (tokens, logits, recurrent state: 0 to 0.5 GB of the 7 files
// measured). The KV rows stay in the page cache, which the system can drop at any time, and the copy ends with the
// restore, so the room is the available RAM (MemAvailable, the cgroup headroom, the available bytes of macOS or
// Windows, free_ram_bytes) and not the RAM above the transient floor, which protects the system from a stash that
// stays. Half of it: the copy stays until the restore ends, and as much again must stay free for a program that
// allocates meanwhile.
inline uint64_t mapped_owned_budget_for(double free_bytes) {
    return free_bytes > 0 ? static_cast<uint64_t>(free_bytes / 2) : 0;
}
inline uint64_t mapped_owned_budget() { return mapped_owned_budget_for(backend::free_ram_bytes()); }

}  // namespace tona::server
