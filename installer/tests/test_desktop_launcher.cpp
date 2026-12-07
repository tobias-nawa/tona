// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for per-user desktop app launchers across Linux, macOS, and Windows (pure temp-dir tests).
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "core/desktop/icons.h"
#include "core/desktop/launcher.h"
#include "core/release_steps.h"
#include "core/sys.h"
#include "testing/test_support.h"

namespace fs = std::filesystem;
namespace in = tona::install;
using namespace tona::test;

namespace {

void test_embedded_icons() {
    const auto svg = in::tona_icon_svg();
    const auto png = in::tona_icon_png();
    const auto icns = in::tona_icon_icns();
    const auto ico = in::tona_icon_ico();
    EXPECT(svg.size() > 100 && std::string(reinterpret_cast<const char*>(svg.data()), 4) == "<svg");
    EXPECT(png.size() > 100 && png[0] == 0x89 && png[1] == 'P' && png[2] == 'N' && png[3] == 'G');
    EXPECT(icns.size() > 100 && icns[0] == 'i' && icns[1] == 'c' && icns[2] == 'n' && icns[3] == 's');
    EXPECT(ico.size() > 100 && ico[0] == 0 && ico[1] == 0 && ico[2] == 1 && ico[3] == 0);
}

void test_renderers() {
    const std::string plain = in::render_desktop_entry("/home/user/.local/share/tona/current/bin/tona");
    EXPECT(plain.contains("Type=Application\n") && plain.contains("Name=tona\n"));
    EXPECT(plain.contains("Comment=Your local AI assistant\n"));
    EXPECT(plain.contains("Exec=/home/user/.local/share/tona/current/bin/tona app\n"));
    EXPECT(plain.contains("Icon=tona\n") && plain.contains("Terminal=false\n"));
    EXPECT(plain.contains("Categories=Utility;Development;\n") && plain.contains("StartupWMClass=tona\n"));

    const std::string spaced = in::render_desktop_entry("/home/my user/tona/bin/tona");
    EXPECT(spaced.contains("Exec=\"/home/my user/tona/bin/tona\" app\n"));

    const std::string plist = in::render_macos_info_plist();
    EXPECT(plist.contains("<key>CFBundleName</key>\n  <string>tona</string>"));
    EXPECT(plist.contains("<key>CFBundleDisplayName</key>\n  <string>tona</string>"));
    EXPECT(plist.contains("<key>CFBundleIdentifier</key>\n  <string>dev.tona.app</string>"));
    EXPECT(plist.contains("<key>CFBundleExecutable</key>\n  <string>tona-gui</string>"));
    EXPECT(plist.contains("<key>CFBundleIconFile</key>\n  <string>tona.icns</string>"));
    EXPECT(plist.contains("<key>LSMinimumSystemVersion</key>\n  <string>13.0</string>"));
    EXPECT(plist.contains("<key>NSHighResolutionCapable</key>\n  <true/>"));

    const std::string script = in::render_macos_launcher_script("/Users/my user/.local/share/tona/current/bin/tona");
    EXPECT(script.starts_with("#!/bin/sh\n"));
    EXPECT(script.contains("exec '/Users/my user/.local/share/tona/current/bin/tona' app\n"));
}

void test_linux_install_and_uninstall() {
    TempDir dir("launcher-linux");
    in::LauncherPaths p;
    p.home = (dir.path() / "home").string();
    p.root = (dir.path() / "tona").string();
    p.tona_bin = p.root + "/current/bin/tona";

    std::vector<std::string> log;
    const auto sink = [&](const std::string& l) { log.push_back(l); };
    EXPECT(in::install_desktop_launcher(p, sink).empty());

    const fs::path desktop = in::linux_desktop_file(p);
    const fs::path svg = in::linux_svg_icon_file(p);
    const fs::path png = in::linux_png_icon_file(p);
    EXPECT(fs::is_regular_file(desktop) && fs::is_regular_file(svg) && fs::is_regular_file(png));
    EXPECT(in::read_file(desktop.string()).contains("StartupWMClass=tona"));
    EXPECT(fs::file_size(svg) == in::tona_icon_svg().size());
    EXPECT(fs::file_size(png) == in::tona_icon_png().size());

    in::remove_desktop_launcher(p, sink);
    EXPECT(!fs::exists(desktop) && !fs::exists(svg) && !fs::exists(png));

    // Unrelated tona.desktop without Tona's WMClass marker is left untouched on uninstall
    fs::create_directories(desktop.parent_path());
    std::ofstream(desktop) << "[Desktop Entry]\nName=other\n";
    in::remove_desktop_launcher(p, sink);
    EXPECT(fs::exists(desktop));
}

void test_macos_install_and_uninstall() {
    TempDir dir("launcher-macos");
    in::LauncherPaths p;
    p.home = (dir.path() / "home").string();
    p.root = (dir.path() / "tona").string();
    p.tona_bin = p.root + "/current/bin/tona";
    p.macos = true;

    std::vector<std::string> log;
    const auto sink = [&](const std::string& l) { log.push_back(l); };
    EXPECT(in::install_desktop_launcher(p, sink).empty());

    const fs::path bundle = in::macos_app_bundle(p);
    const fs::path plist = bundle / "Contents/Info.plist";
    const fs::path icns = bundle / "Contents/Resources/tona.icns";
    const fs::path exec_file = bundle / "Contents/MacOS/tona-gui";
    EXPECT(fs::is_regular_file(plist) && fs::is_regular_file(icns) && fs::is_regular_file(exec_file));
    EXPECT(in::read_file(plist.string()).contains("dev.tona.app"));
    EXPECT(!in::read_file(plist.string()).contains("CFBundleIconName"));
    EXPECT(fs::file_size(icns) == in::tona_icon_icns().size());
    EXPECT(in::read_file(exec_file.string()).contains("exec "));
#ifndef _WIN32
    const auto perms = fs::status(exec_file).permissions();
    EXPECT((perms & fs::perms::owner_exec) != fs::perms::none);
#endif

    // Optional Assets.car next to tona enables macOS Light/Dark auto-switch (CFBundleIconName = AppIcon)
    const fs::path assets_src = fs::path(p.tona_bin).parent_path() / "Assets.car";
    fs::create_directories(assets_src.parent_path());
    std::ofstream(assets_src, std::ios::binary) << "CARDATA";
    EXPECT(in::install_desktop_launcher(p, sink).empty());
    EXPECT(fs::is_regular_file(bundle / "Contents/Resources/Assets.car"));
    EXPECT(in::read_file(plist.string()).contains("<key>CFBundleIconName</key>\n  <string>AppIcon</string>"));

    in::remove_desktop_launcher(p, sink);
    EXPECT(!fs::exists(bundle));

    // Unrelated bundle without dev.tona.app is left untouched on uninstall
    fs::create_directories(bundle / "Contents");
    std::ofstream(plist) << "<plist><string>com.other.app</string></plist>\n";
    in::remove_desktop_launcher(p, sink);
    EXPECT(fs::exists(bundle));
}

void test_windows_install_and_uninstall() {
    TempDir dir("launcher-windows");
    in::LauncherPaths p;
    p.home = (dir.path() / "home").string();
    p.appdata = (dir.path() / "appdata").string();
    p.root = (dir.path() / "tona").string();
    p.tona_bin = p.root + "/current/bin/tona.exe";
    p.windows = true;

    std::vector<std::string> log;
    const auto sink = [&](const std::string& l) { log.push_back(l); };
    EXPECT(in::install_desktop_launcher(p, sink).empty());

    const fs::path ico = in::windows_icon_file(p);
    const fs::path lnk = in::windows_shortcut_file(p);
    EXPECT(fs::is_regular_file(ico) && fs::file_size(ico) == in::tona_icon_ico().size());
#ifdef _WIN32
    EXPECT(fs::is_regular_file(lnk));
#else
    EXPECT(lnk.filename() == "tona.lnk");
#endif

    in::remove_desktop_launcher(p, sink);
    EXPECT(!fs::exists(ico) && !fs::exists(lnk));
}

void test_release_plan_includes_launcher_step() {
    TempDir dir("launcher-plan");
    for (const auto& [mac, win] : std::vector<std::pair<bool, bool>>{{false, false}, {true, false}, {false, true}}) {
        in::Target t = in::release_target((dir.path() / "root").string());
        t.macos = mac;
        t.windows = win;
        const std::vector<in::Step> steps = in::plan_release_steps({}, in::Settings{}, t, {});
        bool found = false;
        for (const in::Step& st : steps) {
            if (st.title == "Desktop app launcher (tona)") found = true;
        }
        EXPECT(found);
    }
}

}  // namespace

int main() {
    return run("desktop_launcher", [] {
        test_embedded_icons();
        test_renderers();
        test_linux_install_and_uninstall();
        test_macos_install_and_uninstall();
        test_windows_install_and_uninstall();
        test_release_plan_includes_launcher_step();
    });
}
