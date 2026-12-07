// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Per-user desktop app launchers for `tona app` across Linux (.desktop), macOS (~/Applications/tona.app), and Windows
// (Start Menu tona.lnk), with icons derived from docs/brand/tona-mark.svg.
#pragma once

#include <filesystem>
#include <string>

#include "core/steps.h"

namespace tona::install {

struct LauncherPaths {
    std::string home;
    std::string xdg_data_home;
    std::string appdata;
    std::string root;
    std::string tona_bin;
    bool macos = false;
    bool windows = false;
};

// Build per-user launcher paths from the current environment and installation root.
LauncherPaths default_launcher_paths(const std::string& root, bool macos, bool windows);

// Pure file-content renderers (testable on every OS).
std::string render_desktop_entry(const std::string& tona_bin);
std::string render_macos_info_plist(bool has_assets_car = false);
std::string render_macos_launcher_script(const std::string& tona_bin);

// Per-OS target paths (pure helpers).
std::filesystem::path linux_desktop_file(const LauncherPaths& paths);
std::filesystem::path linux_svg_icon_file(const LauncherPaths& paths);
std::filesystem::path linux_png_icon_file(const LauncherPaths& paths);
std::filesystem::path macos_app_bundle(const LauncherPaths& paths);
std::filesystem::path windows_shortcut_file(const LauncherPaths& paths);
std::filesystem::path windows_icon_file(const LauncherPaths& paths);

// Install or remove per-user desktop launchers; returns empty string on success or a human-readable error.
std::string install_linux_launcher(const LauncherPaths& paths, const LineFn& out);
std::string install_macos_launcher(const LauncherPaths& paths, const LineFn& out);
std::string install_windows_launcher(const LauncherPaths& paths, const LineFn& out);
std::string install_desktop_launcher(const LauncherPaths& paths, const LineFn& out);

void remove_linux_launcher(const LauncherPaths& paths, const LineFn& out);
void remove_macos_launcher(const LauncherPaths& paths, const LineFn& out);
void remove_windows_launcher(const LauncherPaths& paths, const LineFn& out);
void remove_desktop_launcher(const LauncherPaths& paths, const LineFn& out);

}  // namespace tona::install
