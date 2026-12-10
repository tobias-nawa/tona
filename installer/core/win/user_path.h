// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The folder of the command tona on the user PATH of Windows (`%LOCALAPPDATA%\tona\current\bin`): setup adds it to the
// value Path of HKCU\Environment (type REG_EXPAND_SZ, written without expanding the %variables in it), `tona uninstall`
// removes it, and running programs are told through WM_SETTINGCHANGE. The string rules are plain C++ and tested on
// every platform; only the registry part is Windows.
#pragma once

#include <string>
#include <vector>

#include "core/steps.h"

namespace tona::install {

// `value` (entries separated by ';') with `dir` appended, unless an entry names it already. Entries compare without
// case and without a trailing '\' or '/'; empty entries and every other entry stay as they are.
std::string path_value_with(const std::string& value, const std::string& dir);

// `value` without every entry that names `dir` (same comparison); unchanged when there is none
std::string path_value_without(const std::string& value, const std::string& dir);

// Registry value type of HKCU\Environment\Path.
enum class PathRegType { None, Sz, ExpandSz, Other };

// Explicit outcome of reading HKCU\Environment\Path: only `ok && missing` represents an absent Path value.
struct PathReadStatus {
    bool ok = false;
    bool missing = false;
    PathRegType type = PathRegType::None;
    std::string value = {};
    std::string error = {};
};

// Pure decision for a user PATH update: never authorizes a write unless the read succeeded with a valid string type.
struct PathUpdatePlan {
    bool ok = false;
    bool changed = false;
    PathRegType write_type = PathRegType::Sz;
    std::string next = {};
    std::string error = {};
};

// Preserves REG_EXPAND_SZ when the existing value had that type or the new value references `%` variables; else REG_SZ.
PathRegType choose_path_reg_type(PathRegType existing, const std::string& next);

// Validates `current` and plans the updated PATH string and registry type without touching the registry.
PathUpdatePlan plan_user_path_update(const PathReadStatus& current, bool add, const std::string& dir);

// Adds or removes `dir` in the user PATH. With the environment variable TONA_USER_PATH_FILE set (tests only) the value
// lives in that file instead of the registry. Returns an error text, empty on success (also when nothing had to
// change); `changed` says whether the value was written. Off Windows: an error.
std::string update_user_path(bool add, const std::string& dir, bool& changed);

// The plan step "Command tona: add <dir> to your user PATH" (done when `path_env`, the PATH of this process, has it)
Step user_path_step(const std::string& dir, const std::string& path_env);

// `tona uninstall`: removes the folder of the command from the user PATH; says so on `out` when it did
void remove_from_user_path(const std::string& dir, const LineFn& out);

// The row of the Finish page and the lines of the last page on Windows (the shell profiles of the other platforms say
// "~/.zshrc"; here the folder and "your user PATH")
std::string user_path_label(const std::string& dir);
std::string user_path_note();
std::vector<std::string> user_path_advice(const std::string& dir, const std::string& path_env, bool modify_path);

}  // namespace tona::install
