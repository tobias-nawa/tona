// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Commands without a screen (see main.cpp for which options lead here)
#pragma once

#include <string>

#include "core/cli_args.h"
#include "core/model_fetch.h"
#include "core/policy/use_policy.h"
#include "core/steps.h"

namespace tona::install {

// Ensures every selected model with a use policy has been accepted before downloads start. When `io.ask` is set
// (interactive terminal), shows the live policy text and records acceptance on yes. Without `io.ask`, refuses
// unaccepted policies without contacting the network. Returns empty string on success, else an error message.
std::string ensure_headless_policies(const Settings& s, const std::string& models_dir, const ModelSource& src,
                                     const AcceptIo& io);

// Prints the plan (text, or JSON with --json); with dry = false also runs it. Returns an exit code (core/exit_codes.h).
int run_headless(const Options& o, const Target& t, bool dry);

}  // namespace tona::install
