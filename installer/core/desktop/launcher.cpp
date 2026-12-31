// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/desktop/launcher.h"

#ifdef _WIN32
#include <windows.h>

// Keep <windows.h> above COM and Shell headers so clang-format does not reorder them
#include <objbase.h>
#include <propsys.h>
#include <shobjidl.h>
#endif

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <sstream>
#include <string>
#include <string_view>

#include "core/desktop/icons.h"
#include "core/release/release_steps.h"
#include "core/sys.h"

namespace fs = std::filesystem;

namespace tona::install {

namespace {

std::string env_or_empty(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr ? std::string(v) : std::string();
}

std::string escape_desktop_exec_arg(std::string_view arg) {
    // FreeDesktop Desktop Entry Specification: strip CR/LF, escape % field codes, and quote reserved characters.
    std::string clean;
    clean.reserve(arg.size());
    for (const char c : arg) {
        if (c == '\r' || c == '\n') continue;
        if (c == '%') clean.push_back('%');
        clean.push_back(c);
    }
    constexpr std::string_view kReserved = " \t\"'\\><~|&;$*?#()`";
    if (clean.find_first_of(kReserved) == std::string_view::npos && !clean.empty()) return clean;
    std::string out = "\"";
    for (const char c : clean) {
        if (c == '"' || c == '\\' || c == '$' || c == '`') out.push_back('\\');
        out.push_back(c);
    }
    out.push_back('"');
    return out;
}

fs::path linux_data_root(const LauncherPaths& paths) {
    if (!paths.xdg_data_home.empty()) return fs::path(paths.xdg_data_home);
    if (!paths.home.empty()) return fs::path(paths.home) / ".local" / "share";
    return {};
}

std::string write_bytes(const fs::path& path, std::span<const uint8_t> bytes, unsigned mode) {
    const std::string data(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    return write_atomic(path, data, mode);
}

std::string read_binary_file(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    std::ostringstream s;
    s << f.rdbuf();
    return s.str();
}

fs::path find_macos_assets_car(const LauncherPaths& paths) {
    std::error_code ec;
    fs::path sibling = fs::path(paths.tona_bin).parent_path() / "Assets.car";
    if (!paths.tona_bin.empty() && fs::is_regular_file(sibling, ec)) return sibling;
    if (!paths.root.empty()) {
        fs::path shared = fs::path(paths.root) / "current" / "share" / "tona" / "Assets.car";
        if (fs::is_regular_file(shared, ec)) return shared;
    }
    return {};
}

void remove_if_exists(const fs::path& path, const LineFn& out) {
    std::error_code ec;
    if (path.empty() || !fs::exists(path, ec)) return;
    fs::remove(path, ec);
    if (!ec && out) out("removed " + native_path(path.string()));
}

#ifdef _WIN32

std::wstring utf8_to_wide_local(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

std::string create_win_shortcut(const fs::path& lnk_path, const std::string& tona_bin, const fs::path& icon_path) {
    std::error_code ec;
    fs::create_directories(lnk_path.parent_path(), ec);
    if (ec) return lnk_path.parent_path().string() + ": " + ec.message();

    const HRESULT com_hr = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    IShellLinkW* link = nullptr;
    HRESULT hr = CoCreateInstance(CLSID_ShellLink, nullptr, CLSCTX_INPROC_SERVER, IID_IShellLinkW,
                                  reinterpret_cast<void**>(&link));
    if (FAILED(hr) || link == nullptr) {
        if (SUCCEEDED(com_hr)) CoUninitialize();
        return "cannot create ShellLink COM instance";
    }
    const std::wstring target = utf8_to_wide_local(native_path(tona_bin));
    const std::wstring icon = utf8_to_wide_local(native_path(icon_path.string()));
    link->SetPath(target.c_str());
    link->SetArguments(L"app");
    link->SetDescription(L"Your local AI assistant");
    link->SetIconLocation(icon.c_str(), 0);
    // Minimize the console host window so the native WebView2 window opens cleanly in front.
    link->SetShowCmd(SW_SHOWMINNOACTIVE);

    // Attach AppUserModelID ("Tona.App") so Windows Toast notifications (#288) resolve Tona's name and icon.
    IPropertyStore* store = nullptr;
    if (SUCCEEDED(link->QueryInterface(IID_IPropertyStore, reinterpret_cast<void**>(&store))) && store != nullptr) {
        constexpr PROPERTYKEY kAppUserModelID = {
            {0x9F4C2855, 0x9F79, 0x4B39, {0xA8, 0xD0, 0xE1, 0xD4, 0x2D, 0xE1, 0xD5, 0xF3}}, 5};
        constexpr wchar_t kAppID[] = L"Tona.App";
        PROPVARIANT pv;
        PropVariantInit(&pv);
        const size_t bytes = sizeof(kAppID);
        if (auto* buf = static_cast<wchar_t*>(CoTaskMemAlloc(bytes))) {
            std::memcpy(buf, kAppID, bytes);
            pv.vt = VT_LPWSTR;
            pv.pwszVal = buf;
            store->SetValue(kAppUserModelID, pv);
            store->Commit();
            PropVariantClear(&pv);
        }
        store->Release();
    }

    IPersistFile* pf = nullptr;
    hr = link->QueryInterface(IID_IPersistFile, reinterpret_cast<void**>(&pf));
    if (SUCCEEDED(hr) && pf != nullptr) {
        const std::wstring dest = utf8_to_wide_local(native_path(lnk_path.string()));
        hr = pf->Save(dest.c_str(), TRUE);
        pf->Release();
    }
    link->Release();
    if (SUCCEEDED(com_hr)) CoUninitialize();
    return SUCCEEDED(hr) ? "" : "failed to save Start Menu shortcut";
}

#endif

}  // namespace

LauncherPaths default_launcher_paths(const std::string& root, bool macos, bool windows) {
    LauncherPaths p;
    p.home = home();
    p.xdg_data_home = env_or_empty("XDG_DATA_HOME");
    p.appdata = env_or_empty("APPDATA");
    p.root = root;
    p.macos = macos;
    p.windows = windows;
    if (!root.empty()) p.tona_bin = root + "/current/bin/" + (windows ? "tona.exe" : "tona");
    return p;
}

std::string render_desktop_entry(const std::string& tona_bin) {
    return "[Desktop Entry]\n"
           "Type=Application\n"
           "Name=tona\n"
           "Comment=Your local AI assistant\n"
           "Exec=" +
           escape_desktop_exec_arg(tona_bin) +
           " app\n"
           "Icon=tona\n"
           "Terminal=false\n"
           "Categories=Utility;Development;\n"
           "StartupWMClass=tona\n";
}

std::string render_macos_info_plist(bool has_assets_car) {
    const std::string icon_name = has_assets_car ? "  <key>CFBundleIconName</key>\n  <string>AppIcon</string>\n" : "";
    return "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
           "<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" "
           "\"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n"
           "<plist version=\"1.0\">\n"
           "<dict>\n"
           "  <key>CFBundleDevelopmentRegion</key>\n"
           "  <string>en</string>\n"
           "  <key>CFBundleDisplayName</key>\n"
           "  <string>tona</string>\n"
           "  <key>CFBundleExecutable</key>\n"
           "  <string>tona-gui</string>\n"
           "  <key>CFBundleIconFile</key>\n"
           "  <string>tona.icns</string>\n" +
           icon_name +
           "  <key>CFBundleIdentifier</key>\n"
           "  <string>dev.tona.app</string>\n"
           "  <key>CFBundleInfoDictionaryVersion</key>\n"
           "  <string>6.0</string>\n"
           "  <key>CFBundleName</key>\n"
           "  <string>tona</string>\n"
           "  <key>CFBundlePackageType</key>\n"
           "  <string>APPL</string>\n"
           "  <key>CFBundleShortVersionString</key>\n"
           "  <string>1.0</string>\n"
           "  <key>CFBundleVersion</key>\n"
           "  <string>1</string>\n"
           "  <key>LSMinimumSystemVersion</key>\n"
           "  <string>13.0</string>\n"
           "  <key>NSHighResolutionCapable</key>\n"
           "  <true/>\n"
           "</dict>\n"
           "</plist>\n";
}

std::string render_macos_launcher_script(const std::string& tona_bin) {
    return "#!/bin/sh\nexec " + quote(tona_bin) + " app\n";
}

fs::path linux_desktop_file(const LauncherPaths& paths) {
    const fs::path base = linux_data_root(paths);
    return base.empty() ? fs::path() : base / "applications" / "tona.desktop";
}

fs::path linux_svg_icon_file(const LauncherPaths& paths) {
    const fs::path base = linux_data_root(paths);
    return base.empty() ? fs::path() : base / "icons" / "hicolor" / "scalable" / "apps" / "tona.svg";
}

fs::path linux_png_icon_file(const LauncherPaths& paths) {
    const fs::path base = linux_data_root(paths);
    return base.empty() ? fs::path() : base / "icons" / "hicolor" / "256x256" / "apps" / "tona.png";
}

fs::path macos_app_bundle(const LauncherPaths& paths) {
    return paths.home.empty() ? fs::path() : fs::path(paths.home) / "Applications" / "tona.app";
}

fs::path windows_shortcut_file(const LauncherPaths& paths) {
    if (paths.appdata.empty()) return {};
    return fs::path(paths.appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "tona.lnk";
}

fs::path windows_icon_file(const LauncherPaths& paths) {
    return paths.root.empty() ? fs::path() : fs::path(paths.root) / "tona.ico";
}

std::string install_linux_launcher(const LauncherPaths& paths, const LineFn& out) {
    const fs::path desktop = linux_desktop_file(paths);
    if (desktop.empty() || paths.tona_bin.empty()) return "missing home or tona binary path";
    if (const std::string err = write_bytes(linux_svg_icon_file(paths), tona_icon_svg(), 0644); !err.empty())
        return err;
    if (const std::string err = write_bytes(linux_png_icon_file(paths), tona_icon_png(), 0644); !err.empty())
        return err;
    if (const std::string err = write_atomic(desktop, render_desktop_entry(paths.tona_bin), 0644); !err.empty()) {
        return err;
    }
    if (out) out("written: " + desktop.string());
    return "";
}

std::string install_macos_launcher(const LauncherPaths& paths, const LineFn& out) {
    const fs::path bundle = macos_app_bundle(paths);
    if (bundle.empty() || paths.tona_bin.empty()) return "missing home or tona binary path";
    const fs::path contents = bundle / "Contents";
    const fs::path assets_src = find_macos_assets_car(paths);
    const fs::path assets_dst = contents / "Resources" / "Assets.car";
    bool has_assets_car = false;
    if (!assets_src.empty()) {
        const std::string data = read_binary_file(assets_src);
        if (!data.empty() && write_atomic(assets_dst, data, 0644).empty()) {
            has_assets_car = true;
        }
    }
    if (!has_assets_car) {
        std::error_code ec;
        fs::remove(assets_dst, ec);
    }
    if (const std::string err = write_atomic(contents / "Info.plist", render_macos_info_plist(has_assets_car), 0644);
        !err.empty()) {
        return err;
    }
    if (const std::string err = write_bytes(contents / "Resources" / "tona.icns", tona_icon_icns(), 0644);
        !err.empty()) {
        return err;
    }
    if (const std::string err =
            write_atomic(contents / "MacOS" / "tona-gui", render_macos_launcher_script(paths.tona_bin), 0755);
        !err.empty()) {
        return err;
    }
    if (out) out("written: " + bundle.string());
    return "";
}

std::string install_windows_launcher(const LauncherPaths& paths, const LineFn& out) {
    const fs::path ico = windows_icon_file(paths);
    const fs::path lnk = windows_shortcut_file(paths);
    if (ico.empty() || lnk.empty() || paths.tona_bin.empty()) return "missing AppData, root, or tona binary path";
    if (const std::string err = write_bytes(ico, tona_icon_ico(), 0644); !err.empty()) return err;
#ifdef _WIN32
    if (const std::string err = create_win_shortcut(lnk, paths.tona_bin, ico); !err.empty()) return err;
    if (out) out("written: " + native_path(lnk.string()));
#else
    if (out) out("written: " + ico.string());
#endif
    return "";
}

std::string install_desktop_launcher(const LauncherPaths& paths, const LineFn& out) {
    if (paths.windows) return install_windows_launcher(paths, out);
    if (paths.macos) return install_macos_launcher(paths, out);
    return install_linux_launcher(paths, out);
}

void remove_linux_launcher(const LauncherPaths& paths, const LineFn& out) {
    const fs::path desktop = linux_desktop_file(paths);
    std::error_code ec;
    if (!desktop.empty() && fs::exists(desktop, ec)) {
        const std::string text = read_file(desktop.string());
        if (text.contains("StartupWMClass=tona")) remove_if_exists(desktop, out);
    }
    remove_if_exists(linux_svg_icon_file(paths), out);
    remove_if_exists(linux_png_icon_file(paths), out);
}

void remove_macos_launcher(const LauncherPaths& paths, const LineFn& out) {
    const fs::path bundle = macos_app_bundle(paths);
    std::error_code ec;
    if (bundle.empty() || !fs::is_directory(bundle, ec)) return;
    const std::string plist = read_file((bundle / "Contents" / "Info.plist").string());
    if (!plist.contains("dev.tona.app")) return;
    fs::remove_all(bundle, ec);
    if (!ec && out) out("removed " + bundle.string());
}

void remove_windows_launcher(const LauncherPaths& paths, const LineFn& out) {
    remove_if_exists(windows_shortcut_file(paths), out);
    remove_if_exists(windows_icon_file(paths), out);
}

void remove_desktop_launcher(const LauncherPaths& paths, const LineFn& out) {
    if (paths.windows) {
        remove_windows_launcher(paths, out);
        return;
    }
    if (paths.macos) {
        remove_macos_launcher(paths, out);
        return;
    }
    remove_linux_launcher(paths, out);
}

}  // namespace tona::install
