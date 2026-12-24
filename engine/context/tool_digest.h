// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Tool-type-aware Stage-1 observation compression for Lookback v2.5 (#74).
// Pure deterministic zero-latency digests for unified diffs, test/build failure logs, structured JSON, and generic
// large tool outputs.
#pragma once

#include <string>
#include <string_view>

namespace tona::context {

// Replaces a large historical tool output with a compact deterministic digest that preserves high-signal structure
// (changed files/hunks for diffs, failing lines for test/build logs, top-level schema for JSON, or line count + preview
// for generic multi-line text). Always starts with "[output omitted: <label>, <N> chars]".
std::string compress_tool_output(std::string_view label, std::string_view content);

// True when a tool output reports a failure: a non-zero exit code, an error line, a failing test, or a build error.
// Used to keep the error output of the current agent loop out of the masks.
bool looks_like_error(std::string_view content);

}  // namespace tona::context
