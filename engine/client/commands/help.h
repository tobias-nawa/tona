// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The short usage of every subcommand of `tona`. `tona <command> --help` and `-h` print it and exit 0 without doing
// anything; an unknown option prints one error line and the same usage. The table is also what makes a word a command:
// apps/tona.cpp treats a word without a row as unknown, so a new subcommand cannot ship without its usage
// (tests/test_client_help.cpp walks the table).
#pragma once

#include <iosfwd>
#include <string>
#include <vector>

namespace tona::client {

// The usage of a subcommand ("usage: tona <word> ...", at most about 12 lines, with an example); empty for a word that
// is no subcommand. "license" gives the usage of "licence".
std::string command_usage(const std::string& word);

// Every subcommand name of the table, in the order of the global usage
const std::vector<std::string>& command_names();

// True for `--help` and `-h`
bool is_help_flag(const std::string& arg);

// `tona <word> ... --help|-h ...` of a subcommand that has a row: prints the usage on `out` and returns true. `setup`
// and the coding agents answer by themselves (their options go to the program behind them), so they are not answered
// here.
bool answer_help(const std::vector<std::string>& args, std::ostream& out);

// The error line of a command that does not take what it was given, then its usage, both on `err`; returns kExitUsage
int usage_error(std::ostream& err, const std::string& word, const std::string& message);

}  // namespace tona::client
