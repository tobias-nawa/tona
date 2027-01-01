// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Commands without a screen (see main.cpp for which options lead here)
#pragma once

#include <cstdio>
#include <string>

#include "core/cli_args.h"
#include "core/cli_plan.h"
#include "core/policy/use_policy.h"
#include "core/release/model_fetch.h"
#include "core/service/start.h"
#include "core/steps.h"

namespace tona::install {

// Ensures every selected model with a use policy has been accepted before downloads start. When `io.ask` is set
// (interactive terminal), shows the live policy text and records acceptance on yes. Without `io.ask`, refuses
// unaccepted policies without contacting the network. Returns empty string on success, else an error message.
std::string ensure_headless_policies(const Settings& s, const std::string& models_dir, const ModelSource& src,
                                     const AcceptIo& io);

// The line before step `index` (counted from 0) of `count`: "== 3/8 Title", plus " (already done)" for a step that is
// skipped, so the numbers of the steps that run have no gap
std::string step_header(size_t index, size_t count, const Step& st);

// Runs the steps in order and stops at the first failure; the failure line (to `err`) names the reason the step gave.
int run_steps(const std::vector<Step>& st, const std::string& repo, std::FILE* err = stderr);
// run_steps with Ctrl+C asking a running download to stop at its next chunk (the partial file stays); prints one line
// about it when that was the reason the steps ended
int run_steps_stoppable(const std::vector<Step>& st, const std::string& repo, std::FILE* err = stderr);

// Prints the plan (text, or JSON with --json); with dry = false also runs it. Returns an exit code (core/exit_codes.h).
int run_headless(const Options& o, const Target& t, bool dry);
// The part of it after the plan is made (the tests give a plan of their own): prints the plan, the reason and the
// abort line to `err`, and runs the steps. Returns the exit code.
int run_headless_plan(const Options& o, const Target& t, const Start& st, PlanDoc& plan, bool dry, std::FILE* err);

}  // namespace tona::install
