// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Where releases come from and where they are installed. The repository is named in one place only.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace tona::update {

// The one place that names the repository. While it is private, downloads without a login answer 404.
inline constexpr std::string_view kReleaseRepo = "tobias-nawa/tona";

struct UpdateBase {
    std::string url;                   // "<base>/latest/download/manifest.json" and "<base>/download/v<ver>/<asset>"
    bool allow_http_loopback = false;  // test servers on 127.0.0.1 only
    // Set by `tona setup`: the manifest of this release ("<base>/download/v<ver>/manifest.json"). GitHub's "latest"
    // skips prereleases, so it cannot name a release candidate. Empty (the updater): the latest stable release.
    std::string pinned_version;

    std::string manifest_url() const {
        return pinned_version.empty() ? url + "/latest/download/manifest.json"
                                      : asset_url(pinned_version, "manifest.json");
    }
    std::string signature_url() const { return manifest_url() + ".minisig"; }
    std::string asset_url(const std::string& version, const std::string& asset) const {
        return url + "/download/v" + version + "/" + asset;
    }
};

// Accepts https://host[:port]/path, or http://127.0.0.1:port/path (tests). No user info, query, fragment or
// trailing slash; anything else is nullopt.
std::optional<UpdateBase> parse_base(std::string_view text);

// TONA_UPDATE_BASE if set (an invalid value is an error, never a silent fallback to something else), else GitHub.
// `error` receives the reason when the variable is set but unusable.
std::optional<UpdateBase> resolve_base(std::string& error);

// Path of the running executable with links resolved (through `current` into versions/<v>/bin). Empty on error.
std::string self_exe();

// Pure helper: extracts `<root>` when `exe_path` matches `<root>/versions/<v>/bin/<exe>` or
// `<root>/current/bin/<exe>` (ASCII case-insensitive on `versions`, `current`, `bin`). Returns nullopt otherwise.
std::optional<std::filesystem::path> install_root_from_exe(const std::filesystem::path& exe_path);

// Install root for `exe_path`: TONA_INSTALL_DIR (if set and non-empty), else install_root_from_exe(exe_path), else
// (Windows) %LOCALAPPDATA%/tona, else $XDG_DATA_HOME/tona, else ~/.local/share/tona. Empty if none can be determined.
std::string install_root_for(const std::filesystem::path& exe_path);

// Same as install_root_for(self_exe()). The one definition: tona uses it to locate its release installation.
std::string install_root();

// State directory of tona (server.pid, server.log): (Windows) %LOCALAPPDATA%/tona/state, else $XDG_STATE_HOME/tona,
// else ~/.local/state/tona
std::string state_dir();

}  // namespace tona::update
