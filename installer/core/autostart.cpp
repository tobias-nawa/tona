// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/autostart.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <chrono>
#include <thread>
#endif

#include <filesystem>

#include "core/release_steps.h"
#include "core/sys.h"
#include "core/unit.h"
#include "update/config.h"
#include "update/switch.h"

namespace fs = std::filesystem;

namespace tona::install {

namespace {

std::string xml(const std::string& s) {
    std::string o;
    for (const char c : s) {
        if (c == '&')
            o += "&amp;";
        else if (c == '<')
            o += "&lt;";
        else if (c == '>')
            o += "&gt;";
        else
            o += c;
    }
    return o;
}

#ifndef _WIN32
std::string launchd_domain() { return "gui/$(id -u)"; }

// bootout of a job that is not loaded fails; that is the state we want, so its status does not count
std::string unload_launch_job(const char* label, const LineFn& out) {
    run("launchctl bootout " + launchd_domain() + "/" + label + " 2>/dev/null", out);
    run("launchctl bootout user/$(id -u)/" + std::string(label) + " 2>/dev/null", out);
    return "";
}

std::string bootstrap_launch_job(const std::string& path, const LineFn& out) {
    RunResult r = run("launchctl bootstrap " + launchd_domain() + " " + quote(path), out);
    if (r.status == 0) return "";
    if (r.status == 5) {
        // launchctl bootout is asynchronous and returns EIO (5) briefly while tearing down, or when no Aqua GUI
        // session exists (headless SSH): retry gui/ briefly, then fall back to user/.
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        r = run("launchctl bootstrap " + launchd_domain() + " " + quote(path), out);
        if (r.status == 0) return "";
        const RunResult user_r = run("launchctl bootstrap user/$(id -u) " + quote(path), out);
        if (user_r.status == 0) return "";
        return "launchctl bootstrap failed (gui status " + std::to_string(r.status) + ", user status " +
               std::to_string(user_r.status) + ")";
    }
    return "launchctl bootstrap failed (status " + std::to_string(r.status) + ")";
}

std::string install_launch_plist(const std::string& path, const char* label, const std::string& content, bool on,
                                 bool now, const LineFn& out) {
    if (!on) {
        if (!fs::exists(path)) return "";
        if (now) unload_launch_job(label, out);
        std::error_code ec;
        fs::remove(path, ec);
        return ec ? path + ": " + ec.message() : "";
    }
    std::error_code mk;
    fs::create_directories(update::state_dir(), mk);
    if (std::string err = write_atomic(path, content, 0644); !err.empty()) return err;
    out("written: " + path);
    if (!now) return "";  // launchd loads every agent of ~/Library/LaunchAgents at the next login
    unload_launch_job(label, out);
    return bootstrap_launch_job(path, out);
}

std::string set_launch_agent(const std::string& root, bool on, bool now, const LineFn& out) {
    return install_launch_plist(launch_agent_path(), kLaunchAgentLabel, render_launch_agent(root), on, now, out);
}

std::string set_agent_launch_plist(const std::string& root, bool on, bool now, const LineFn& out) {
    return install_launch_plist(agent_launch_agent_path(), kAgentLaunchAgentLabel, render_agent_launch_agent(root), on,
                                now, out);
}

#endif

#ifdef _WIN32
// Windows: a value in the Run key of the user starts `tona start` at every login (no administrator, no service). The
// value names the program in `current`, so an update needs no new entry.
constexpr const wchar_t* kRunSubkey = L"Software\\Microsoft\\Windows\\CurrentVersion\\Run";
constexpr const wchar_t* kRunValue = L"Tona";
constexpr const wchar_t* kAgentRunValue = L"TonaAgent";

std::wstring wide_utf8(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

std::string set_run_entry(const wchar_t* value_name, const std::string& cmd_line, bool on) {
    HKEY key = nullptr;
    if (!on) {
        if (RegOpenKeyExW(HKEY_CURRENT_USER, kRunSubkey, 0, KEY_SET_VALUE, &key) != ERROR_SUCCESS) return "";
        const LSTATUS rc = RegDeleteValueW(key, value_name);
        RegCloseKey(key);
        if (rc != ERROR_SUCCESS && rc != ERROR_FILE_NOT_FOUND)
            return "cannot remove Run key value (error " + std::to_string(rc) + ")";
        return "";
    }
    const LSTATUS open_rc =
        RegCreateKeyExW(HKEY_CURRENT_USER, kRunSubkey, 0, nullptr, 0, KEY_SET_VALUE, nullptr, &key, nullptr);
    if (open_rc != ERROR_SUCCESS) return "cannot open Run key (error " + std::to_string(open_rc) + ")";
    const std::wstring val = wide_utf8(cmd_line);
    const LSTATUS set_rc = RegSetValueExW(key, value_name, 0, REG_SZ, reinterpret_cast<const BYTE*>(val.c_str()),
                                          static_cast<DWORD>((val.size() + 1) * sizeof(wchar_t)));
    RegCloseKey(key);
    return set_rc == ERROR_SUCCESS ? "" : "cannot write Run key value (error " + std::to_string(set_rc) + ")";
}

std::string set_run_key(const std::string& root, bool on, bool now, const LineFn& out) {
    const std::string launcher = native_path(exe_name(root + "/current/bin/tona"));
    if (std::string err = set_run_entry(kRunValue, "\"" + launcher + "\" start", on); !err.empty()) return err;
    if (on && now) return run_process({launcher, "start"}, out).status == 0 ? "" : "tona start failed";
    return "";
}

std::string set_agent_run_key(const std::string& root, bool on) {
    const std::string agent = native_path(exe_name(root + "/current/bin/tona-agent"));
    return set_run_entry(kAgentRunValue, "\"" + agent + "\"", on);
}

bool query_run_value(const wchar_t* value_name) {
    HKEY key = nullptr;
    if (RegOpenKeyExW(HKEY_CURRENT_USER, kRunSubkey, 0, KEY_QUERY_VALUE, &key) != ERROR_SUCCESS) return false;
    const bool present = RegQueryValueExW(key, value_name, nullptr, nullptr, nullptr, nullptr) == ERROR_SUCCESS;
    RegCloseKey(key);
    return present;
}
#endif

}  // namespace

std::string launch_agent_path() { return home() + "/Library/LaunchAgents/" + kLaunchAgentLabel + ".plist"; }

std::string agent_launch_agent_path() { return home() + "/Library/LaunchAgents/" + kAgentLaunchAgentLabel + ".plist"; }

std::string render_launch_agent(const std::string& root) {
    const std::string r = xml(root);
    const std::string log = xml(update::state_dir() + "/server.log");  // the file `tona start` writes too
    // `tona start --foreground` becomes the server (exec), so the job is the server and launchd needs no more
    return "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
           "<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" "
           "\"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n"
           "<plist version=\"1.0\">\n<dict>\n"
           "  <key>Label</key><string>" +
           std::string(kLaunchAgentLabel) +
           "</string>\n"
           "  <key>ProgramArguments</key><array><string>" +
           r +
           "/current/bin/tona</string><string>start</string><string>--foreground</string>"
           "</array>\n"
           "  <key>EnvironmentVariables</key><dict><key>TONA_INSTALL_DIR</key><string>" +
           r +
           "</string></dict>\n"
           "  <key>RunAtLoad</key><true/>\n"
           "  <key>ProcessType</key><string>Utility</string>\n"
           "  <key>StandardOutPath</key><string>" +
           log +
           "</string>\n"
           "  <key>StandardErrorPath</key><string>" +
           log +
           "</string>\n"
           "</dict>\n</plist>\n";
}

std::string render_agent_launch_agent(const std::string& root) {
    const std::string r = xml(root);
    const std::string log = xml(update::state_dir() + "/agent.log");
    return "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
           "<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" "
           "\"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n"
           "<plist version=\"1.0\">\n<dict>\n"
           "  <key>Label</key><string>" +
           std::string(kAgentLaunchAgentLabel) +
           "</string>\n"
           "  <key>ProgramArguments</key><array><string>" +
           r +
           "/current/bin/tona-agent</string></array>\n"
           "  <key>EnvironmentVariables</key><dict><key>TONA_INSTALL_DIR</key><string>" +
           r +
           "</string></dict>\n"
           "  <key>RunAtLoad</key><true/>\n"
           "  <key>KeepAlive</key><true/>\n"
           "  <key>ProcessType</key><string>Utility</string>\n"
           "  <key>StandardOutPath</key><string>" +
           log +
           "</string>\n"
           "  <key>StandardErrorPath</key><string>" +
           log +
           "</string>\n"
           "</dict>\n</plist>\n";
}

std::string set_autostart(bool macos, const std::string& root, bool on, bool now, const LineFn& out) {
#ifdef _WIN32
    (void)macos;
    return set_run_key(root, on, now, out);
#else
    if (macos) return set_launch_agent(root, on, now, out);
    const std::string verb = on ? (now ? "enable --now " : "enable ") : (now ? "disable --now " : "disable ");
    const RunResult r = run("systemctl --user " + verb + kUnitName, out);
    return r.status == 0 ? "" : "systemctl --user " + verb + kUnitName + " failed";
#endif
}

std::string set_agent_autostart(bool macos, const std::string& root, bool on, bool now, const LineFn& out) {
#ifdef _WIN32
    (void)macos;
    if (std::string err = set_agent_run_key(root, on); !err.empty()) return err;
    if (!on && now) run("taskkill /F /IM tona-agent.exe >NUL 2>&1", out);
    return "";
#else
    if (macos) return set_agent_launch_plist(root, on, now, out);
    const std::string verb = on ? (now ? "enable --now " : "enable ") : (now ? "disable --now " : "disable ");
    const RunResult r = run("systemctl --user " + verb + kAgentUnitName, out);
    return r.status == 0 ? "" : "systemctl --user " + verb + kAgentUnitName + " failed";
#endif
}

bool autostart_on(bool macos) {
#ifdef _WIN32
    (void)macos;
    return query_run_value(kRunValue);
#else
    if (macos) return fs::exists(launch_agent_path());
    return run(std::string("systemctl --user -q is-enabled ") + kUnitName + " 2>/dev/null").status == 0;
#endif
}

bool agent_autostart_on(bool macos) {
#ifdef _WIN32
    (void)macos;
    return query_run_value(kAgentRunValue);
#else
    if (macos) return fs::exists(agent_launch_agent_path());
    return run(std::string("systemctl --user -q is-enabled ") + kAgentUnitName + " 2>/dev/null").status == 0;
#endif
}

int install_systemd_unit(const std::string& root, const std::string& unit_dir, bool enable, const LineFn& out) {
    const std::string file = unit_dir + "/" + kUnitName + ".service";
    const std::string err = write_unit_file(root, unit_dir);
    if (!err.empty()) {
        if (out) out("Failed: " + err);
        return 1;
    }
    if (out) out("written: " + file);
    if (!update::systemd_user_available()) {
        if (!enable) {
            if (out)
                out("warning: systemd --user is not available (skipping systemctl --user daemon-reload; "
                    "start the server with tona start)");
            return 0;
        }
        if (out) out("Failed: systemd --user is not available; enable systemd or rerun without --autostart");
        return 1;
    }
    if (enable) {
        return run(std::string("systemctl --user daemon-reload && systemctl --user enable --now ") + kUnitName, out)
            .status;
    }
    const int rc = run("systemctl --user daemon-reload", out).status;
    if (rc != 0) return rc;
    if (autostart_on(false)) return run(std::string("systemctl --user disable ") + kUnitName, out).status;
    return 0;
}

}  // namespace tona::install
