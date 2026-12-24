// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Configuration of the installation: work/tona.conf in the repository, lines KEY=value. Read by just (dotenv),
// scripts/tona-service.sh and the client; the service gets it as EnvironmentFile. Environment variables win.
#pragma once

#include <map>
#include <string>
#include <vector>

#include "core/plan.h"

namespace tona::install {

std::string conf_path(const std::string& repo);
// file contents for the settings; paths to model, drafter and profile come from the catalog
std::string render(const Settings& s, const std::string& repo);
// "TONA_VRAM_GB=<n>\n" for a limit the user chose, empty otherwise: the engine decides then (the value is quoted by
// `render`; the release conf writes it plain)
std::string vram_limit_line(const Settings& s, bool quoted);
// lays an existing file over the defaults (unknown keys are ignored)
Settings load(const std::string& path, Settings defaults);
bool save(const Settings& s, const std::string& repo);
// The same, with the reason as text when the file cannot be written ("" when it was)
std::string save_checked(const Settings& s, const std::string& repo);
// Plain names of what a server started from `running` would do differently under `now` (model, context, port, ...):
// the keys the server reads, compared as the file writes them. Empty: a restart changes nothing.
std::vector<std::string> server_changes(const Settings& running, const Settings& now, const std::string& repo);

// KEY=value lines of a settings file as a map (quotes removed); empty if the file is missing
using Values = std::map<std::string, std::string>;
Values parse_values(const std::string& text);
Values read_values(const std::string& path);
// The numbers of a hand-edited file that `load` would not take: not a number, or outside what the key allows (a port
// above 65535, 9 agents, a negative limit). Each is "KEY=value: reason"; `load` keeps the default for these.
std::vector<std::string> invalid_values(const Values& v);
// Installer-owned optional keys that are omitted when empty in Settings and must be removed on re-save.
std::vector<std::string> cleared_optional_keys(const Settings& s);
// Sets single keys in an existing file (other lines stay as they are, new keys are appended), atomically. The client
// uses it for keys that are not part of Settings (Settings is what the installer decides). Keys in erase_keys (when
// not also in changes) are removed. Returns an error text.
std::string set_values(const std::string& path, const Values& changes, const std::vector<std::string>& erase_keys = {});

// A temporary name next to `path` that no other writer uses (process id, thread, counter): two writers of the same file
// never share one temporary inode
std::string unique_tmp_path(const std::string& path);

// Holds an exclusive lock on `path`.lock for its lifetime, so a read-modify-write of the file by two processes runs one
// after the other. Waits up to about 10 s, then goes on without the lock (a stuck holder must not block settings).
// The lock file is removed on release, so a save leaves nothing beside the settings.
class FileLock {
public:
    explicit FileLock(const std::string& path);
    ~FileLock();
    FileLock(const FileLock&) = delete;
    FileLock& operator=(const FileLock&) = delete;
    bool held() const { return handle_ != kNone; }

private:
    static constexpr long long kNone = -1;
    long long handle_ = kNone;
    std::string lock_path_;
};

// Empty when `models_dir` can hold models of an installation in `root`; else why not. The install root, a folder above
// it, and the app data folder (root/app) are refused: uninstall removes the root and must never take models with it.
std::string models_dir_conflict(const std::string& root, const std::string& models_dir);
// Empty when the downloads can go into `models_dir`: it conflicts with nothing (above), and it, or the nearest folder
// that exists above it, is a folder Tona may write to. Else the reason in one sentence.
std::string models_dir_problem(const std::string& root, const std::string& models_dir);

}  // namespace tona::install
