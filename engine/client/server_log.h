// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The log of the background server (Env::server_log()): its last lines for the log view and the error it ended with.
// Free functions without a terminal, so that tests can feed them files.
#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "client/env.h"

namespace tona::client {

// Where the log view reads from: the log file of the background server (macOS, Windows, Linux without a systemd unit,
// all `env.background()`), else the journal of the unit. One decision for the reader, the title and the doctor.
std::string log_source(const Env& env);

// How many lines the log view shows
inline constexpr size_t kLogViewLines = 60;

// The last `max_lines` non-empty lines of a text, each cleaned of terminal control codes
std::vector<std::string> log_lines(std::string_view text, size_t max_lines);

// The last `max_lines` lines of the log of the server, from log_source(): the file (at most its last 64 KiB), or the
// journal of the unit. Empty when there is none.
std::vector<std::string> read_server_log(const Env& env, size_t max_lines);

// The last `max_lines` lines of the file; only its tail is read, a long-running server's log can be large. Empty when
// the file is missing or empty.
std::vector<std::string> read_log_file(const std::string& path, size_t max_lines = kLogViewLines);

// The last line when it starts with "Error" (the server prints `Error: ...` when it gives up, the agent start
// `Error while loading: ...`), else empty: a log that goes on after an error is no failed start.
std::string last_error_line(const std::vector<std::string>& lines);

// last_error_line of the file's tail
std::string last_error_of_file(const std::string& path);

// The error line as one short row of the Start page: the leading "Error: " or "Error while loading: " is dropped, an
// absolute path (Unix or Windows with a drive letter, spaces allowed up to the next ": ") is replaced by "…/" and its
// file name, and what is longer than `max_width` columns ends in an ellipsis. The log view and
// `tona doctor` keep the whole line.
std::string shorten_error(std::string_view line, int max_width);

// The last error of the last start of the server: from the log file, or from the journal under a systemd unit
std::string last_start_error(const Env& env);

// True when the error text is about too little memory, the one failure where a smaller model helps
bool is_memory_error(std::string_view error);

}  // namespace tona::client
