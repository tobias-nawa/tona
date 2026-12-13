// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// `tona setup`: the guided setup and its commands without a screen (see setup.cpp). The program `tona` calls it.
#pragma once

#include <string>
#include <vector>

namespace tona::install {

// Finds a Tona checkout above `exe_path` (requiring justfile, engine/CMakeLists.txt, and toolchain/models.toml).
// Never searches current_path(). Returns empty for release builds or binaries inside `<install_root>/versions/`.
std::string find_setup_repo(const std::string& exe_path, const std::string& install_root, bool release_build);

// `args` are the words after `tona setup`. Returns an exit code (core/exit_codes.h).
int run_setup(const std::vector<std::string>& args);

}  // namespace tona::install
