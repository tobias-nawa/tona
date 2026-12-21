// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Where `tona setup` fetches the signed release from.
#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "core/steps.h"
#include "update/config.h"
#include "update/layout.h"

namespace tona::install {

// The release version compiled into this program (TONA_BUILD_VERSION), empty in a developer build
std::string_view own_version();

// The source of the signed release for a setup program built as `build_version`.
//  - A release build: the release of this very version, because "latest" skips prereleases and the installer must
//    install what it was built with. The server is GitHub, or TONA_UPDATE_BASE if set (tests, mirrors).
//  - A developer build with TONA_UPDATE_BASE: that server's latest release.
//  - A developer build without it: no source; `error` says what to do instead.
std::optional<update::UpdateBase> setup_release_base(std::string_view build_version, std::string& error);

// A developer build that `just install` put in place (scripts/install-local.sh): <root>/current points to versions/dev
// and this program has no release version. Its programs are unsigned on purpose; there is no release to fetch.
bool is_developer_install(std::string_view build_version, const update::Layout& layout);

// The plan line that stands for the program in a developer install: done, nothing to fetch
Step developer_install_step(const Target& t);

// Empty when the manifest at `base` is for the version that was asked for; else the reason to stop. A pinned URL must
// serve the pinned release: a signed manifest of another release put there is not what this setup was built to install.
std::string pinned_mismatch(const update::UpdateBase& base, const std::string& manifest_version);

// The error of a failed release check; a 404 gets what to do about it (the server holds no such release).
std::string hinted(const std::string& error);

}  // namespace tona::install
