// The folder of the command tona on the user PATH of Windows (`%LOCALAPPDATA%\tona\current\bin`): setup adds it to the
// value Path of HKCU\Environment (type REG_EXPAND_SZ, written without expanding the %variables in it), `tona uninstall`
// removes it, and running programs are told through WM_SETTINGCHANGE. The string rules are plain C++ and tested on
// every platform; only the registry part is Windows.
#pragma once

#include <string>

#include "core/steps.h"

namespace tona::install {

// `value` (entries separated by ';') with `dir` appended, unless an entry names it already. Entries compare without
// case and without a trailing '\' or '/'; empty entries and every other entry stay as they are.
std::string path_value_with(const std::string& value, const std::string& dir);

// `value` without every entry that names `dir` (same comparison); unchanged when there is none
std::string path_value_without(const std::string& value, const std::string& dir);

// Adds or removes `dir` in the user PATH. Returns an error text, empty on success (also when nothing had to change);
// `changed` says whether the value was written. Off Windows: an error.
std::string update_user_path(bool add, const std::string& dir, bool& changed);

// The plan step "Command tona: add <dir> to your user PATH" (done when `path_env`, the PATH of this process, has it)
Step user_path_step(const std::string& dir, const std::string& path_env);

// `tona uninstall`: removes the folder of the command from the user PATH; says so on `out` when it did
void remove_from_user_path(const std::string& dir, const LineFn& out);

}  // namespace tona::install
