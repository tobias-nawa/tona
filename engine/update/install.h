// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Installing a verified release next to the running one. Any failure leaves the installed versions untouched: all
// work happens in a private staging directory, and the release becomes visible only through two atomic renames.
#pragma once

#include <atomic>
#include <filesystem>
#include <functional>
#include <string>

#include "update/release.h"
#include "update/state.h"

namespace tona::update {

struct InstallHooks {
    // Bytes downloaded so far and in total
    std::function<void(uint64_t done, uint64_t total)> progress;
    const std::atomic<bool>* cancel = nullptr;
};

struct InstallOutcome {
    bool ok = false;
    std::string error = {};
    bool already_installed = false;   // versions/<v> existed; only the links were switched
    bool activation_changed = false;  // true if `current` remains on the new version after a failed rollback
};

// Activates `version`, writes `next` state via `writer` (defaulting to save_state), and rolls back the activation if
// writing state fails. Exposed for unit tests covering post-activation state-write and rollback failures.
InstallOutcome commit_activation_and_state(const Layout& layout, const std::string& version, const State& next,
                                           const std::function<std::string(const Layout&, const State&)>& writer = {});

// Prunes leftover *.old files inside `dir` (best-effort; never follows symlinks or NTFS junctions).
void prune_old_files(const std::filesystem::path& dir);

// Replaces `dest` in place with the staged directory tree `src`, renaming existing files aside to `*.old` before
// moving new files into place and retiring stale entries. Used as the fallback when NTFS refuses to rename a version
// directory containing a running executable during a same-version backend switch.
void replace_dir_in_place(const std::filesystem::path& src, const std::filesystem::path& dest);

// Re-verifies the release, downloads and checks every file, installs it as versions/<v>, makes it `current` (the
// old current becomes `previous`), records its seq and prunes old versions. Never runs as root. Does not restart the
// server: see switch.h.
InstallOutcome install_release(const UpdateEnv& env, const Release& release, const InstallHooks& hooks);

}  // namespace tona::update
