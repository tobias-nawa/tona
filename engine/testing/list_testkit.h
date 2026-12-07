// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared by the tests of the model list (installer and client): n synthetic models over six purposes, in every state
// the list knows, and the purposes with coding and knowledge on.
#pragma once

#include <format>

#include "core/ui/model_list.h"

namespace tona::test {

namespace li = tona::install::list;

inline li::ListInput synthetic_models(int n) {
    li::ListInput in;
    const char* const ids[] = {"coding", "knowledge", "vision", "speech", "search", "images"};
    const char* const brief[] = {"code", "know", "see", "speech", "search", "img"};
    for (int i = 0; i < 6; i++) in.purposes.push_back({ids[i], std::string(ids[i]) + " label", brief[i], i < 2});
    in.machine = "16 GB VRAM, 64 GB RAM";
    for (int i = 0; i < n; i++) {
        li::Item m;
        m.id = std::format("model-{:03}", i), m.name = std::format("Model {:03}", i);
        m.purposes = {ids[i % 6]};
        if (i % 5 == 0) m.purposes.emplace_back(ids[(i + 1) % 6]);
        m.size_gb = 0.6 + i * 1.3;
        m.speed = i % 4 == 0 ? 0 : 20 + i;
        m.speed_text = m.speed > 0 ? std::format("{:.0f} tok/s", m.speed) : "";
        m.fit = static_cast<li::Fit>(i % 4);
        m.status = i % 9 == 5 ? li::Status::Coming : i % 9 == 6 ? li::Status::Candidate : li::Status::Offered;
        m.added = i, m.is_new = i >= n - 2, m.license = i % 2 ? "MIT" : "Apache-2.0";
        m.why = "strong in " + m.purposes.front();
        in.items.push_back(m);
    }
    if (n < 7) return in;
    in.items[0].recommended_for = {"coding"}, in.items[0].fit = li::Fit::Ram, in.items[0].status = li::Status::Offered;
    in.items[6].alternative_for = {"coding"}, in.items[6].fit = li::Fit::Ram, in.items[6].status = li::Status::Offered;
    in.items[1].recommended_for = {"knowledge"}, in.items[1].fit = li::Fit::Vram,
    in.items[1].status = li::Status::Offered;
    return in;
}

}  // namespace tona::test
