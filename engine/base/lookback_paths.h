// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared user-data directory resolution for Lookback session cache (#74).
#pragma once

#include <filesystem>
#include <string>

#include "base/env.h"

namespace tona::base {

// Returns the directory where Lookback stores compact per-session summary/ledger cache files (never raw transcripts).
// Empty when no user data directory is available in the environment.
inline std::filesystem::path lookback_cache_dir() {
    if (const char* override_dir = tona::env::text("TONA_LOOKBACK_CACHE_DIR")) {
        return std::filesystem::path(override_dir);
    }
#if defined(_WIN32)
    if (const char* local = tona::env::text("LOCALAPPDATA")) {
        return std::filesystem::path(local) / "tona" / "lookback";
    }
    if (const char* profile = tona::env::text("USERPROFILE")) {
        return std::filesystem::path(profile) / "AppData" / "Local" / "tona" / "lookback";
    }
    return {};
#elif defined(__APPLE__)
    if (const char* home = tona::env::text("HOME")) {
        return std::filesystem::path(home) / "Library" / "Application Support" / "tona" / "lookback";
    }
    return {};
#else
    if (const char* xdg = tona::env::text("XDG_DATA_HOME")) {
        return std::filesystem::path(xdg) / "tona" / "lookback";
    }
    if (const char* home = tona::env::text("HOME")) {
        return std::filesystem::path(home) / ".local" / "share" / "tona" / "lookback";
    }
    return {};
#endif
}

}  // namespace tona::base
