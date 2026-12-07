// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// `tona app [args...]`: launch the local browser chat and notes app (`tona-app`), opening the browser by default.
#pragma once

#include <filesystem>
#include <iosfwd>
#include <optional>
#include <string>
#include <vector>

#include "client/env.h"

namespace tona::client {

// Locate the `tona-app` binary: sibling of `self_exe`, else `<root>/current/bin/tona-app` (release) or
// `<repo>/work/build/app/tona-app` (checkout). Returns nullopt when not found.
std::optional<std::filesystem::path> find_app_binary(const Env& env, const std::filesystem::path& self_exe);

// Prepare arguments for `tona-app`: prepends `--open` unless `--no-open` (stripped), `--open`/`-open`, `url`, or
// `--help`/`-h`/`-help` is present.
std::vector<std::string> build_app_args(const std::vector<std::string>& args);

// Find and run `tona-app` with `args` (everything after `app`). Returns `tona-app`'s exit code, or 1 on error.
int run_app_command(const Env& env, const std::vector<std::string>& args, std::ostream& err,
                    const std::filesystem::path& self_exe = {});

}  // namespace tona::client
