// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Non-blocking cached update notice for interactive CLI commands (reads state.json only; never touches the network).
#pragma once

#include <iosfwd>
#include <string>
#include <vector>

#include "client/env.h"

namespace tona::client {

// Returns "Update available: v<ver> - run 'tona update'\n" when `env` is a release installation, update checks are
// enabled in cached state.json, and state.available_version is newer than `running_version` (when empty, resolved
// from self_exe or <root>/current). Never makes network calls. Returns empty string otherwise.
std::string cached_update_notice(const Env& env, const std::string& running_version = {});

// True when this CLI invocation should suppress the interactive update notice (update, completions, help, --json,
// background flags, or non-TTY stderr).
bool should_suppress_update_notice(const std::vector<std::string>& args, bool err_tty);

// Emits the one-line update notice to `err` when `err_tty` is true and the invocation is eligible.
void maybe_emit_update_notice(const std::vector<std::string>& args, const Env& env, std::ostream& err, bool err_tty,
                              const std::string& running_version = {});

}  // namespace tona::client
