// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Installation steps. In a checkout almost every step is a shell command in the repository, so --dry-run shows exactly
// what will happen and each step can be repeated by hand. The commands use the engine's scripts (scripts/, tools/,
// just); the installer reimplements none of them. It writes only its own files directly (work/tona.conf, the link for
// the command tona). A release installation has no checkout: its steps run inside the installer (release_steps.h).
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "core/hw.h"
#include "core/plan.h"

namespace tona::install {

using LineFn = std::function<void(const std::string&)>;

// Why a download step stopped, set by the step itself so that the screen never reads the wording of a message. The
// kind decides what the failed-download page offers first (tui.h, failed_plan).
enum class FailureKind {
    None,
    Gated,         // the hub answered 401 or 403: only the user's token or licence acceptance helps
    DiskFull,      // no space for the files, before or during the download
    NoPermission,  // the folder or file cannot be written
    Network,       // no connection, a cut connection, or a server that is busy: trying again can work
    HashMismatch,  // the file arrived but size or SHA-256 differ from the pinned revision
    Other,
};

// What a failed download step reports: the kind, and one plain sentence for the page. The raw text of the HTTP
// library or the system goes to the log only.
struct StepFailure {
    FailureKind kind = FailureKind::None;
    std::string plain;
};

struct Step {
    std::string title;                         // for humans
    std::string cmd;                           // shell command run in the repo (a description if action is set)
    bool done = false;                         // already done (skipped)
    std::function<int(const LineFn&)> action;  // runs inside the installer instead of cmd
    // Set by a download action when it fails; null for steps that do not report a kind
    std::shared_ptr<StepFailure> failure = nullptr;
};

// Where an installation goes. Checkout (developers): the engine repository, everything below work/. Release (users): an
// install root laid out as in docs/maintain/release.md, with the models, the expert profile and the prompt cache below
// it.
struct Target {
    bool release = false;
    bool macos = false;    // release on macOS: no systemd unit (docs/use/macos.md)
    bool windows = false;  // release on Windows: no systemd unit, the Run key starts it (docs/use/windows.md)
    std::string repo;      // checkout: the engine repository (steps run in it)
    std::string root;      // release: install root, default ~/.local/share/tona
    std::string models_dir, cache_dir;  // release: default <root>/models and <root>/prompt-cache
    std::string unit_dir, bin_dir;      // release: ~/.config/systemd/user and ~/.local/bin
    std::string conf_file;              // release: default ~/.config/tona/tona.conf (explicit in tests)
    // Base for hardware detection (free space, drive): the repository or the install root
    const std::string& dir() const { return release ? root : repo; }
};

// Release target with every default filled in; an empty `root` means the default install root
Target release_target(const std::string& root);

// Titles of the steps that write tona.conf (checkout and release)
inline constexpr const char* kDevConfTitle = "Write settings to work/tona.conf";
inline constexpr const char* kReleaseConfTitle = "Settings for the command tona";
// True when step `failed` stopped the run before the step that writes tona.conf: the settings file is as it was
bool settings_untouched(const std::vector<Step>& steps, size_t failed);

std::vector<Step> plan_steps(const Hardware& h, const Settings& s, const Target& t);
// Runs one step; on_line gets the output line by line. Returns the command's exit status.
int run_step(const Step& st, const std::string& repo, const LineFn& on_line);

}  // namespace tona::install
