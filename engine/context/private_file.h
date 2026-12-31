// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Private files of the data folder, shared by the session cache and project memory: a 0700 folder, 0600 files,
// written to a temporary file and replaced atomically. On Windows the folder inherits the rights of the user's profile.
#pragma once

#include <filesystem>
#include <string>

namespace tona::context {

// Creates `dir` (and its parents) with mode 0700 for the last level; false when it cannot be made or is no folder.
bool make_private_dir(const std::filesystem::path& dir);

// Writes `payload` to `target` through a 0600 temporary file and replaces `target` with it. False on any failure; the
// temporary file is removed then.
bool write_private_atomic(const std::filesystem::path& target, const std::string& payload);

}  // namespace tona::context
