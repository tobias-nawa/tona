// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Files that only the user's own account may read (the API key). POSIX has the file mode 0600; Windows has no such mode
// and a file in the profile folder inherits the rights of the folder, so the key file gets an explicit protected ACL
// with one entry: full access for the account that runs the program.
#pragma once

#include <string>

namespace tona::install {

// Windows: replaces the ACL of `path` by one protected entry for the current user (no inheritance, nobody else,
// administrators and SYSTEM included, as for ~/.ssh keys). Elsewhere: chmod 0600. Returns an error text, empty on
// success.
std::string make_owner_only(const std::string& path);

// True when `path` has exactly one access entry, for the current user, and does not inherit (Windows); the file mode is
// 0600 elsewhere. For tests and `tona doctor`.
bool is_owner_only(const std::string& path);

// What the plan says about the protection of the key file on this platform
std::string owner_only_text();

}  // namespace tona::install
