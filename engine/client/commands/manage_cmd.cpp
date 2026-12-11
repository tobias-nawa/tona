// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/commands/manage_cmd.h"

#include <filesystem>
#include <fstream>
#include <ostream>
#include <vector>

#include "client/agents/agent_server.h"
#include "core/autostart.h"
#include "core/desktop/launcher.h"
#include "core/hw.h"
#include "core/module.h"
#include "core/shell_path.h"
#include "core/sys.h"
#include "core/unit.h"
#include "core/win/user_path.h"
#include "update/config.h"
#include "update/manifest.h"
#include "update/state.h"

namespace fs = std::filesystem;

namespace tona::client {

namespace {

// Never remove something that is not an installation of ours: a wrong TONA_INSTALL_DIR (the home folder, a project)
// must not turn `tona uninstall` into a delete of the user's files
bool looks_like_installation(const fs::path& root) {
    std::error_code ec;
    return !root.empty() && root.has_relative_path() && root != fs::path(install::home()) &&
           fs::is_directory(root / "versions", ec);
}

// The links of `tona` and `tona-app` that setup made, only if they point into this installation
void remove_command_link(const fs::path& root, std::ostream& out) {
    std::error_code ec;
    for (const char* name : {"tona", "tona-app"}) {
#ifdef _WIN32
        const fs::path shim = fs::path(install::home()) / ".local/bin" / (std::string(name) + ".cmd");
        if (!fs::exists(shim, ec)) continue;
        if (!install::read_file(shim.string()).contains(root.string())) continue;
        fs::remove(shim, ec);
        if (!ec) out << "removed " << shim.string() << "\n";
#else
        const fs::path link = fs::path(install::home()) / ".local/bin" / name;
        if (!fs::is_symlink(link, ec)) continue;
        const fs::path target = fs::read_symlink(link, ec);
        if (ec || !target.string().starts_with(root.string() + "/")) continue;
        fs::remove(link, ec);
        if (!ec) out << "removed " << link.string() << "\n";
#endif
    }
}

void remove_unit(const Env& env, std::ostream& out) {
    if (env.macos || env.windows) return;  // LaunchAgent (macOS) or Run key (Windows) went with set_autostart(off)
    const fs::path dir = fs::path(install::home()) / ".config/systemd/user";
    std::error_code ec;
    bool removed_any = false;
    for (const char* name : {install::kUnitName, install::kAgentUnitName}) {
        const fs::path unit = dir / (std::string(name) + ".service");
        if (!fs::exists(unit, ec)) continue;
        fs::remove(unit, ec);
        if (!ec) {
            removed_any = true;
            out << "removed " << unit.string() << "\n";
        }
    }
    if (removed_any && !env.no_systemd) install::run("systemctl --user daemon-reload 2>/dev/null");
}

#ifdef _WIN32
bool safe_cmd_path(const std::string& p) { return !p.empty() && p.find_first_of("\"%&|<>^\r\n") == std::string::npos; }

// Windows does not delete a program that runs: the files tona.exe of this very run sits in stay, and a detached cmd
// removes them a few seconds after this process has ended (the ping is the portable sleep of cmd)
void remove_later(const std::vector<fs::path>& paths, const fs::path& root, bool models, std::ostream& out) {
    std::string script = "ping -n 4 127.0.0.1 >NUL";
    for (const fs::path& p : paths) {
        const std::string np = install::native_path(p.string());
        if (!safe_cmd_path(np)) {
            out << "could not schedule the removal of " << np << "; delete it by hand\n";
            return;
        }
        script += " & rmdir /s /q \"" + np + "\"";
    }
    if (models) {
        const std::string nr = install::native_path(root.string());
        if (!safe_cmd_path(nr)) {
            out << "could not schedule the removal of " << nr << "; delete it by hand\n";
            return;
        }
        script += " & rmdir \"" + nr + "\"";
    }
    if (!install::spawn_detached({"cmd.exe", "/S", "/C", script}, {}, "NUL")) {
        out << "could not schedule the removal of " << install::native_path(root.string()) << "; delete it by hand\n";
        return;
    }
    out << "the program files of this run are removed a few seconds after it ends\n";
}
#endif

bool server_still_running(const Env& env) {
    if (server_answers(env.port)) return true;
    std::ifstream in(env.server_pid());
    uint32_t pid = 0;
    return (in >> pid) && pid > 0 && install::process_alive(pid);
}

bool stop_for_uninstall(const Env& env, Control& control, Io& io) {
    const std::string err = control.stop();
    if (err.empty()) return true;
    if (server_still_running(env)) {
        *io.err << "tona: cannot stop the running server: " << err << "\n";
        return false;
    }
    *io.out << "server: " << err << "\n";  // nothing to stop is fine
    return true;
}

// Everything in the install directory except the models; with `models` also those and then the directory itself
std::string remove_installation(const fs::path& root, bool models, [[maybe_unused]] std::ostream& out) {
    std::error_code ec;
    [[maybe_unused]] std::vector<fs::path> locked;
    for (const fs::directory_entry& e : fs::directory_iterator(root, ec)) {
        if (e.path().filename() == "models" && !models) continue;
        fs::remove_all(e.path(), ec);
#ifdef _WIN32
        if (ec) locked.push_back(e.path());  // the running program is in there
        ec.clear();
#else
        if (ec) return e.path().string() + ": " + ec.message();
#endif
    }
#ifdef _WIN32
    if (!locked.empty()) return remove_later(locked, root, models, out), std::string();
#endif
    if (models) fs::remove(root, ec);  // only when empty
    return {};
}

void remove_settings(const Env& env, std::ostream& out) {
    std::error_code ec;
    const fs::path dir = fs::path(env.conf).parent_path();  // the settings folder: tona.conf and the API key
    for (const fs::path& p : {dir, fs::path(env.state_dir)})
        if (fs::exists(p, ec)) fs::remove_all(p, ec), out << "removed " << install::native_path(p.string()) << "\n";
}

void disable_autostarts(const Env& env, std::ostream& out) {
    if (!env.macos && !env.windows && env.no_systemd) return;
    const auto discard = [](const std::string&) {};
    if (const std::string off = install::set_autostart(env.macos, env.root, false, false, discard); !off.empty())
        out << "autostart: " << off << "\n";
    if (const std::string off = install::set_agent_autostart(env.macos, env.root, false, false, discard); !off.empty())
        out << "agent autostart: " << off << "\n";
}

bool take_flag(std::vector<std::string>& args, const std::string& flag) {
    for (auto it = args.begin(); it != args.end(); ++it)
        if (*it == flag) return args.erase(it), true;
    return false;
}

}  // namespace

int run_uninstall(const Env& env, Control& control, const std::vector<std::string>& args_in, Io& io) {
    std::vector<std::string> args = args_in;
    const bool yes = take_flag(args, "--yes"), with_models = take_flag(args, "--models");
    if (!args.empty()) return *io.err << "usage: tona uninstall [--yes] [--models]\n", kExitUsage;
    const fs::path root = env.root;
    if (!env.release) return *io.err << "tona: uninstall is for a release installation\n", kExitFailed;
    if (!looks_like_installation(root))
        return *io.err << "tona: " << env.root << " is not a Tona installation (no versions/ folder)\n", kExitFailed;
    const std::string question = "Stop the server and remove Tona (" + env.root +
                                 ", the service, the settings and the API key in " +
                                 fs::path(env.conf).parent_path().string() + ")? The models stay.";
    if (!yes) {
        if (!io.ask) return *io.err << "tona: " << question << " Run it with --yes to answer yes.\n", kExitNeedsConfirm;
        if (!io.ask(question)) return kExitOk;
    }
    bool models = with_models;
    std::error_code ec;
    if (!models && io.ask && fs::exists(fs::path(env.models_dir), ec))
        models = io.ask("Also remove the models (" + env.models_dir + ")?");
    if (!stop_for_uninstall(env, control, io)) return kExitFailed;
    disable_autostarts(env, *io.out);
    remove_unit(env, *io.out);
    remove_command_link(root, *io.out);
    install::remove_desktop_launcher(install::default_launcher_paths(root.string(), env.macos, env.windows),
                                     [&](const std::string& l) { *io.out << l << "\n"; });
    install::remove_from_path(install::current_path_env(), [&](const std::string& l) { *io.out << l << "\n"; });
    if (env.windows)
        install::remove_from_user_path((root / "current/bin").string(),
                                       [&](const std::string& l) { *io.out << l << "\n"; });
    remove_settings(env, *io.out);
    if (const std::string err = remove_installation(root, models, *io.out); !err.empty())
        return *io.err << "tona: " << err << "\n", kExitFailed;
    *io.out << "removed " << install::native_path(env.root)
            << (models ? " with the models" : ", the models stay in " + install::native_path(env.models_dir)) << "\n";
    return kExitOk;
}

std::string version_of_exe(const std::string& exe, std::string_view fallback) {
    const std::string g = fs::path(exe).generic_string();
    const std::string marker = "/versions/";  // generic_string: the same on every platform
    const size_t at = g.rfind(marker);
    if (at != std::string::npos) {
        const size_t start = at + marker.size(), end = g.find('/', start);
        if (end != std::string::npos && end > start) return g.substr(start, end - start);
    }
    return !fallback.empty() ? std::string(fallback) : std::string("dev");
}

std::string version_of_exe(const std::string& exe) {
#if defined(TONA_BUILD_VERSION)
    return version_of_exe(exe, TONA_BUILD_VERSION);
#else
    return version_of_exe(exe, "");
#endif
}

std::string version_line(const std::string& exe) {
    // the backend module of this machine's GPU, as the setup picks it; "." because only the drive needs the checkout
    const install::Module* m = install::find_module(install::detect("."));
    const std::string backend = m ? (!m->alias().empty() ? m->alias() : m->name()) : "no supported GPU";
    std::string platform(update::kPlatform);
    if (const update::StateResult st = update::load_state(update::Layout{update::install_root()});
        st.ok && update::is_known_platform(st.state.platform))
        platform = st.state.platform;
    return "tona " + version_of_exe(exe) + " " + platform + " " + backend + "\n";
}

}  // namespace tona::client
