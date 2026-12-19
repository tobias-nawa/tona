// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The first argument of `tona <agent> [folder]`: a path that names no folder is an error before the server starts.
#pragma once

#include <iosfwd>
#include <string>

namespace tona::client {

// True for an argument that is meant as a path: not an option, no spaces, starts with `~`, `.`, a drive letter or `/`
// followed by another separator, or has a separator after its first character. "/init" is a slash command of the
// agent, a word with spaces is its prompt.
bool looks_like_path(const std::string& arg);

// -1: go on (not a path, or an existing folder). Else the error and the usage of `agent` are on `err` and the exit
// code (kExitUsage) is returned: no such folder, or a file where the folder belongs.
int folder_error(const std::string& arg, std::ostream& err, const std::string& agent);

// The first argument before anything starts: --help or -h prints the usage of `agent` on `out` and gives 0 (help must
// not load a model); a path that is no folder gives folder_error; else -1.
int first_argument(const std::string& agent, const std::string& arg, std::ostream& out, std::ostream& err);

}  // namespace tona::client
