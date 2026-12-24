// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The contract between a backend's announced sizes and the snapshot its stash() makes (checkpoint_file.cpp compares a
// file with state_bytes(); the planes and the sums feed the layout of a file and the RAM budget): a function, not an
// EXPECT, so that a test can also show that a broken backend fails it.
#pragma once
#include <format>
#include <string>

#include "core/backend.h"

namespace tona::server::synth {

// The problem of the first size that disagrees, or an empty string. The backend holds a saved state.
inline std::string stash_contract_problem(const tona::backend::Backend& be) {
    tona::backend::HostSnap s;
    be.stash(s);
    size_t row = 0;
    for (const size_t w : be.snap_layout().kv_plane_bytes) row += w;
    const auto pos = static_cast<size_t>(s.pos);
    if (s.state.size() != be.state_bytes())
        return std::format("state is {} bytes, state_bytes() says {}", s.state.size(), be.state_bytes());
    if (s.dring.size() != be.dring_bytes())
        return std::format("dring is {} bytes, dring_bytes() says {}", s.dring.size(), be.dring_bytes());
    if (s.kv.size() != pos * row)
        return std::format("kv is {} bytes, {} positions of the planes ({} bytes) make {}", s.kv.size(), pos, row,
                           pos * row);
    if (be.kv_row_bytes() != row)
        return std::format("kv_row_bytes() says {}, the planes add up to {}", be.kv_row_bytes(), row);
    if (be.stash_bytes() != s.bytes())
        return std::format("stash_bytes() says {}, the snapshot has {}", be.stash_bytes(), s.bytes());
    return {};
}

}  // namespace tona::server::synth
