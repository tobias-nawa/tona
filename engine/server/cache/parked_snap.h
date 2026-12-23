// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The stashed state of a parked mid-generation conversation
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "core/backend_types.h"

namespace tona::server {

// Stashed state of a parked mid-generation conversation (in RAM or spilled to a temporary .park SSD file).
struct ParkedSnap {
    backend::HostSnap snap;
    std::string disk_path;
    std::vector<int32_t> tokens;
    std::vector<backend::ImageTag> image_tags;  // images among `tokens`, also when the snapshot is on the SSD
    int64_t pos = 0;

    ParkedSnap() = default;
    ~ParkedSnap() { release(); }
    ParkedSnap(const ParkedSnap&) = delete;
    ParkedSnap& operator=(const ParkedSnap&) = delete;
    ParkedSnap(ParkedSnap&& o) noexcept { *this = std::move(o); }
    ParkedSnap& operator=(ParkedSnap&& o) noexcept {
        if (this == &o) return *this;
        release();
        snap = std::move(o.snap), disk_path = std::move(o.disk_path), tokens = std::move(o.tokens);
        image_tags = std::move(o.image_tags), pos = std::exchange(o.pos, 0);
        o.disk_path.clear();
        return *this;
    }
    bool on_disk() const { return !disk_path.empty(); }
    bool empty() const { return snap.tokens.empty() && disk_path.empty(); }
    void release() noexcept;
};

}  // namespace tona::server
