// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The key of a project for project memory (#1642): a hash of the root of its git repository, so that subfolders and
// worktrees of one repository are one project; without git, the folder itself. Found by reading `.git`, never by
// running git.
#pragma once

#include <filesystem>
#include <string>
#include <string_view>

namespace tona::base {

struct ProjectId {
    std::string key;   // 16 lowercase hex digits
    std::string name;  // folder name of the root
    std::string path;  // the root, as text (shown to the user only)
};

// The root of the project that contains `dir`: the main working tree of the repository (a linked worktree resolves to
// the checkout it was made from), else `dir` itself. `dir` is made absolute and resolved first.
std::filesystem::path project_root(const std::filesystem::path& dir);

// The key for a root folder: SHA-256 over a domain label and the path (lower case on Windows, where paths ignore it).
std::string project_key_for(const std::filesystem::path& root);

ProjectId project_identity(const std::filesystem::path& dir);

// True for exactly 16 lowercase hex digits (the only form that reaches a file name).
bool valid_project_key(std::string_view key);

}  // namespace tona::base
