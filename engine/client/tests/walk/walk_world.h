// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The world of the screen walker of `tona`: the real offer data and the real model catalog (names, files, sizes), a
// UI state built on them, and the keys as the terminal sends them. Nothing is invented but what a running install adds:
// which models are on the disk, what the server reports.
#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "client/views/ui.h"
#include "third_party/nlohmann/json.hpp"

namespace tona::walk {

// Bytes of the keys, as parse_keys reads them from a terminal
inline constexpr const char* kUp = "\x1b[A";
inline constexpr const char* kDown = "\x1b[B";
inline constexpr const char* kRight = "\x1b[C";
inline constexpr const char* kLeft = "\x1b[D";
inline constexpr const char* kEnter = "\r";
inline constexpr const char* kEsc = "\x1b";
inline constexpr const char* kTab = "\t";
inline constexpr const char* kBackTab = "\x1b[Z";
inline constexpr const char* kEnd = "\x1b[F";

// Presses the keys in `bytes` one after the other; returns the last action that was not None
client::Action press(client::UiState& s, std::string_view bytes);

struct World {
    explicit World(const std::string& data_dir);

    nlohmann::json status(const std::string& file) const;  // a recorded /status document
    // A running install: the real offer and catalog, the first offered coding model loaded, two more on the disk
    client::UiState running(const std::string& status_file = "status-decode.json") const;
    // A fresh install: nothing on the disk
    client::UiState empty() const;
    // The same install with the server not answering
    client::UiState down(const std::string& why) const;

    // Real values the checks need
    std::string loaded_id, other_id, download_id, file_of_loaded;
    std::vector<std::string> internal_ids;  // catalog ids: they must never be on a screen

    std::string data_dir;
    client::UiState seed;  // offer, catalog and fixed machine facts
};

// Data of the update dialog and the policy dialog (a card that carries a use policy)
void give_policy(client::UiState& s, const std::string& model_id);

}  // namespace tona::walk
