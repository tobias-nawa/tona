// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/commands/manage_cmd.h"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <ostream>
#include <vector>

#include "client/agents/agent_server.h"
#include "client/commands/help.h"
#include "core/catalog.h"
#include "core/desktop/launcher.h"
#include "core/hw.h"
#include "core/module.h"
#include "core/release/licence.h"
#include "core/service/autostart.h"
#include "core/service/shell_path.h"
#include "core/sys.h"
#include "core/unit.h"
#include "core/win/user_path.h"
#include "update/config.h"
#include "update/manifest.h"
#include "update/state.h"

namespace fs = std::filesystem;

namespace tona::client {

namespace {

fs::path normalize_path(const fs::path& p) {
    std::error_code ec;
    fs::path n = fs::weakly_canonical(p, ec);
    if (ec) n = p.lexically_normal();
    while (!n.has_filename() && n.has_parent_path() && n != n.root_path()) n = n.parent_path();
    return n;
}

// Windows paths do not differ by case ("C:\\" and "c:\\", the image name of a process and the folder it lives in)
bool same_component(const fs::path& a, const fs::path& b) {
#ifdef _WIN32
    return _wcsicmp(a.c_str(), b.c_str()) == 0;
#else
    return a == b;
#endif
}

bool path_inside_root(const fs::path& candidate, const fs::path& root) {
    if (candidate.empty() || root.empty()) return false;
    const fs::path nc = normalize_path(candidate);
    const fs::path nr = normalize_path(root);
    auto rit = nr.begin();
    auto cit = nc.begin();
    for (; rit != nr.end(); ++rit, ++cit) {
        if (cit == nc.end() || !same_component(*cit, *rit)) return false;
    }
    return true;
}

#ifdef _WIN32
bool shim_targets_root(const std::string& body, const fs::path& root) {
    const size_t open = body.find('"');
    const size_t close = open == std::string::npos ? std::string::npos : body.find('"', open + 1);
    if (close != std::string::npos && close > open + 1)
        return path_inside_root(fs::path(body.substr(open + 1, close - open - 1)), root);
    const fs::path norm = normalize_path(root);
    return body.contains(install::native_path(norm.string()) + "\\") || body.contains(norm.generic_string() + "/");
}
#endif

// Never remove something that is not an installation of ours: a wrong TONA_INSTALL_DIR (the home folder, a project)
// must not turn `tona uninstall` into a delete of the user's files
bool looks_like_installation(const fs::path& root) {
    if (root.empty()) return false;
    const fs::path norm = normalize_path(root);
    if (norm.empty() || norm == norm.root_path() || !norm.has_relative_path()) return false;
    const std::string home_str = install::home();
    if (!home_str.empty() && norm == normalize_path(fs::path(home_str))) return false;
    std::error_code ec;
    return fs::is_directory(norm / "versions", ec);
}

// The links of `tona`, `tona-app`, and `tona-agent` that setup made, only if they point into this installation
void remove_command_link(const fs::path& root, std::ostream& out) {
    std::error_code ec;
    for (const char* name : {"tona", "tona-app", "tona-agent"}) {
#ifdef _WIN32
        const fs::path shim = fs::path(install::home()) / ".local/bin" / (std::string(name) + ".cmd");
        if (!fs::exists(shim, ec)) continue;
        if (!shim_targets_root(install::read_file(shim.string()), root)) continue;
        fs::remove(shim, ec);
        if (!ec) out << "removed " << shim.string() << "\n";
#else
        const fs::path link = fs::path(install::home()) / ".local/bin" / name;
        if (!fs::is_symlink(link, ec)) continue;
        const fs::path target = fs::read_symlink(link, ec);
        const fs::path resolved = target.is_relative() ? link.parent_path() / target : target;
        if (ec || !path_inside_root(resolved, root)) continue;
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

bool safe_cmd_path(const std::string& p) { return !p.empty() && p.find_first_of("\"%&|<>^\r\n") == std::string::npos; }

#ifdef _WIN32
// Windows does not delete a program that runs: the files tona.exe of this very run sits in stay, and a detached cmd
// removes them a few seconds after this process has ended (the ping is the portable sleep of cmd)
void remove_later(const std::vector<fs::path>& paths, const fs::path& root, bool models, std::ostream& out) {
    const std::optional<std::string> ping_exe = install::win_system_exe("ping.exe");
    std::vector<std::string> native_paths;
    native_paths.reserve(paths.size());
    for (const fs::path& p : paths) native_paths.push_back(install::native_path(p.string()));
    const std::string nr = install::native_path(root.string());
    const std::string script =
        ping_exe ? build_win_remove_later_script(*ping_exe, native_paths, nr, models) : std::string();
    if (script.empty() || !install::spawn_cmd_detached(script)) {
        out << "could not schedule the removal of " << nr << "; delete it by hand\n";
        return;
    }
    out << "the program files of this run are removed a few seconds after it ends\n";
}
#endif

bool server_still_running(const Env& env) {
    // A server that accepts connections and answers late is still running
    if (const Reach r = server_reach(env.port, load_local_api_key(env)); r == Reach::Answered || r == Reach::Silent)
        return true;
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

// Ids of the processes of `name` ("tona-app"), without this one
std::vector<uint32_t> companion_pids(const char* name) {
    std::vector<uint32_t> pids;
#ifdef _WIN32
    const uint32_t self = install::current_pid();
    for (const uint32_t pid : install::process_ids_named(std::string(name) + ".exe"))
        if (pid != self) pids.push_back(pid);
#else
    const uint32_t self = install::current_pid();
    install::run_process({"pgrep", "-x", name}, [&](const std::string& l) {
        if (const long v = std::strtol(l.c_str(), nullptr, 10); v > 0 && static_cast<uint32_t>(v) != self)
            pids.push_back(static_cast<uint32_t>(v));
    });
#endif
    return pids;
}

// tona-app and tona-agent keep no pid file and run from the files that uninstall deletes: a program left running would
// keep answering on its port without its files (and on Windows keeps its exe from being removed). "tona" is the
// `tona app` wrapper and any other tona of this installation that waits on them. Only processes whose executable lies
// inside this installation are ended, and never this process.
void stop_companions(const Env& env, std::ostream& out) {
    constexpr int kStopWaitMs = 5000;
    std::error_code ec;
    const fs::path root = fs::weakly_canonical(fs::path(env.root), ec);
    for (const char* name : {"tona-app", "tona-agent", "tona"}) {
        for (const uint32_t pid : companion_pids(name)) {
            const std::string exe = install::process_path(pid);
            if (exe.empty() || !path_inside_root(fs::path(exe), root)) continue;
            if (install::terminate_process(pid, kStopWaitMs))
                out << name << ": stopped\n";
            else
                out << name << ": could not end process " << pid << "\n";
        }
    }
}

// Guard against deleting filesystem root, home, install root, or shared config/state parents if TONA_MODELS_DIR was
// misconfigured (such as ~/.local/share, ~/Library/Application Support, or %LOCALAPPDATA%).
bool safe_custom_models_dir(const Env& env, const fs::path& root, const fs::path& models_dir) {
    if (models_dir.empty()) return false;
    const fs::path norm = normalize_path(models_dir);
    if (norm.empty() || norm == norm.root_path() || !norm.has_relative_path()) return false;
    const std::string home_str = install::home();
    if (!home_str.empty() && norm == normalize_path(fs::path(home_str))) return false;
    if (path_inside_root(root, norm)) return false;
    const fs::path conf_dir = fs::path(env.conf).parent_path();
    if (!conf_dir.empty() && path_inside_root(conf_dir, norm)) return false;
    const fs::path state_dir(env.state_dir);
    if (!state_dir.empty() && path_inside_root(state_dir, norm)) return false;
    return true;
}

std::string check_custom_models_removable(const Env& env, const fs::path& root, const fs::path& models_dir,
                                          bool models) {
    if (!models || models_dir.empty()) return {};
    if (path_inside_root(models_dir, root) && normalize_path(models_dir) != normalize_path(root)) return {};
    if (!safe_custom_models_dir(env, root, models_dir)) {
        return "refusing to remove unsafe models directory: " + models_dir.string();
    }
    return {};
}

// A catalog folder is ours when it is a real directory (never a link out) that carries what model_fetch and the licence
// step write: a verification mark or TONA-LICENCE.txt. Anything else under a shared models folder is not ours.
bool owned_model_folder(const fs::path& dir) {
    std::error_code ec;
    if (fs::is_symlink(fs::symlink_status(dir, ec)) || ec || !fs::is_directory(dir, ec)) return false;
    for (const fs::directory_entry& e : fs::directory_iterator(dir, ec)) {
        const std::string name = e.path().filename().string();
        if (name == install::kLicenceFile || name.ends_with(".sha256ok")) return true;
    }
    return false;
}

// Removes only <models_dir>/<catalog id> folders that carry Tona's marks (remove_all unlinks symlinks, it never follows
// them), then the models folder itself if that left it empty.
std::string remove_custom_models_dir(const Env& env, const fs::path& root, const fs::path& models_dir) {
    if (const std::string err = check_custom_models_removable(env, root, models_dir, true); !err.empty()) return err;
    if (models_dir.empty() || path_inside_root(models_dir, root)) return {};
    std::error_code ec;
    if (!fs::exists(models_dir, ec)) return {};
    for (const install::CatalogEntry& e : install::embedded_catalog()) {
        const fs::path dir = install::model_dir(models_dir.string(), e);
        if (!owned_model_folder(dir)) continue;
        fs::remove_all(dir, ec);
        if (ec) return dir.string() + ": " + ec.message();
    }
    fs::remove(models_dir, ec);  // only succeeds when empty; foreign files keep the folder
    return {};
}

bool matches_preserved(const fs::path& norm_entry, const std::vector<fs::path>& preserve) {
    for (const fs::path& p : preserve)
        if (!p.empty() && norm_entry == p) return true;
    return false;
}

bool contains_preserved(const fs::path& norm_entry, const std::vector<fs::path>& preserve) {
    for (const fs::path& p : preserve)
        if (!p.empty() && path_inside_root(p, norm_entry)) return true;
    return false;
}

std::string remove_dir_preserving(const fs::path& dir, const std::vector<fs::path>& preserve,
                                  [[maybe_unused]] std::vector<fs::path>& locked) {
    std::error_code ec;
    for (const fs::directory_entry& e : fs::directory_iterator(dir, ec)) {
        const fs::path& entry = e.path();
        const fs::path norm_entry = normalize_path(entry);
        if (matches_preserved(norm_entry, preserve)) continue;
        std::error_code st_ec;
        const bool is_real_dir = !e.is_symlink(st_ec) && !st_ec && e.is_directory(st_ec) && !st_ec;
        if (is_real_dir && contains_preserved(norm_entry, preserve)) {
            if (const std::string err = remove_dir_preserving(entry, preserve, locked); !err.empty()) return err;
            continue;
        }
        fs::remove_all(entry, ec);
#ifdef _WIN32
        if (ec) locked.push_back(entry);  // the running program is in there
        ec.clear();
#else
        if (ec) return entry.string() + ": " + ec.message();
#endif
    }
    return {};
}

// Everything in the install directory except app workspace data (always kept) and models (kept unless `models` is true)
// The safety copies of the app data that a backup restore made (app.pre-restore-<time>) are user data like app/ itself
std::vector<fs::path> safety_copies(const fs::path& root) {
    std::vector<fs::path> found;
    std::error_code ec;
    for (const fs::directory_entry& e : fs::directory_iterator(root, ec))
        if (e.path().filename().string().starts_with("app.pre-restore-")) found.push_back(e.path());
    return found;
}

std::string remove_installation(const fs::path& root, const fs::path& models_path, bool models,
                                [[maybe_unused]] std::ostream& out) {
    std::vector<fs::path> preserve = {normalize_path(root / "app")};
    for (const fs::path& copy : safety_copies(root)) preserve.push_back(normalize_path(copy));
    if (!models_path.empty() && normalize_path(models_path) == normalize_path(root)) {
        // Models sit directly in the install root: keep every catalog folder as a safety net
        for (const install::CatalogEntry& e : install::embedded_catalog())
            preserve.push_back(normalize_path(root / e.id));
    }
    if (!models) {
        preserve.push_back(normalize_path(root / "models"));
        if (!models_path.empty() && path_inside_root(models_path, root) &&
            normalize_path(models_path) != normalize_path(root)) {
            preserve.push_back(normalize_path(models_path));
        }
    }
    std::vector<fs::path> locked;
    if (const std::string err = remove_dir_preserving(root, preserve, locked); !err.empty()) return err;
#ifdef _WIN32
    if (!locked.empty()) return remove_later(locked, root, models, out), std::string();
#endif
    std::error_code ec;
    fs::remove(root, ec);  // only when empty: setup may have created it, and nothing of ours should stay behind
    return {};
}

#ifndef _WIN32
// What the engine caches for speed ($XDG_CACHE_HOME/tona or ~/.cache/tona): rebuilt on demand, so nothing to keep
void remove_engine_cache(const fs::path& root, std::ostream& out) {
    const char* xdg = std::getenv("XDG_CACHE_HOME");
    const fs::path base = xdg && *xdg ? fs::path(xdg) : fs::path(install::home()) / ".cache";
    const fs::path dir = base / "tona";
    std::error_code ec;
    if (base.empty() || !fs::is_directory(fs::symlink_status(dir, ec)) || path_inside_root(root, dir)) return;
    fs::remove_all(dir, ec);
    if (!ec) out << "removed " << install::native_path(dir.string()) << "\n";
}
#endif

void remove_settings(const Env& env, std::ostream& out) {
    std::error_code ec;
    const fs::path dir = fs::path(env.conf).parent_path();  // the settings folder: tona.conf and the API key
    for (const fs::path& p : {dir, fs::path(env.state_dir)}) {
        if (!fs::exists(p, ec)) continue;
        fs::remove_all(p, ec);
        // The key is the one thing here that cannot be made again with the same value: say that it went
        out << "removed " << install::native_path(p.string()) << (p == dir ? " (the settings and the API key)" : "")
            << "\n";
    }
}

void disable_autostarts(const Env& env, std::ostream& out) {
    if (!env.macos && !env.windows && env.no_systemd) return;
    const auto discard = [](const std::string&) {};
    if (const std::string off = install::set_autostart(env.macos, env.root, false, true, discard); !off.empty())
        out << "autostart: " << off << "\n";
    if (const std::string off = install::set_agent_autostart(env.macos, env.root, false, true, discard); !off.empty())
        out << "agent autostart: " << off << "\n";
}

bool take_flag(std::vector<std::string>& args, const std::string& flag) {
    for (auto it = args.begin(); it != args.end(); ++it)
        if (*it == flag) return args.erase(it), true;
    return false;
}

void remove_desktop_and_path(const Env& env, const fs::path& root, std::ostream& out) {
    install::remove_desktop_launcher(install::default_launcher_paths(root.string(), env.macos, env.windows),
                                     [&](const std::string& l) { out << l << "\n"; });
    install::remove_from_path(install::current_path_env(), [&](const std::string& l) { out << l << "\n"; });
    if (env.windows)
        install::remove_from_user_path((root / "current/bin").string(),
                                       [&](const std::string& l) { out << l << "\n"; });
}

// What `--models` removes: below the install root everything there, in a folder of the user only Tona's own model
// folders
std::string models_removal_text(const Env& env) {
    if (path_inside_root(fs::path(env.models_dir), fs::path(env.root)))
        return "models in " + env.models_dir + " will be removed.";
    return "the model folders Tona downloaded into " + env.models_dir + " will be removed; other files there stay.";
}

bool ask_remove_models(const Env& env, bool yes, Io& io) {
    std::error_code ec;
    if (yes || !io.ask || !fs::exists(fs::path(env.models_dir), ec)) return false;
    return io.ask("Also remove the models? " + models_removal_text(env));
}

int confirm_uninstall(const Env& env, bool yes, bool with_models, Io& io) {
    if (yes) return kExitOk;
    const std::string tail = with_models ? "App data stays; " + models_removal_text(env) : "App data and models stay.";
    const std::string question = "Stop the server and remove Tona (" + env.root +
                                 ", the service, the settings and the API key in " +
                                 fs::path(env.conf).parent_path().string() + ")? " + tail;
    if (!io.ask) return *io.err << "tona: " << question << " Run it with --yes to answer yes.\n", kExitNeedsConfirm;
    return io.ask(question) ? kExitOk : kExitUsage;  // kExitUsage sentinel: caller turns into kExitOk decline
}

void print_uninstall_summary(const Env& env, const fs::path& root, bool models, std::ostream& out) {
    std::error_code ec;
    const fs::path app_dir = root / "app";
    out << "removed " << install::native_path(env.root);
    if (models)
        out << " with the models";
    else if (fs::exists(fs::path(env.models_dir), ec))
        out << ", the models stay in " << install::native_path(env.models_dir);
    if (fs::exists(app_dir, ec)) out << "; app data stays in " << install::native_path(app_dir.string());
    for (const fs::path& copy : safety_copies(root))
        out << "; restore safety copy stays in " << install::native_path(copy.string());
    out << "\n";
}

}  // namespace

void end_installation_programs(const Env& env, std::ostream& out) { stop_companions(env, out); }

int run_uninstall(const Env& env, Control& control, const std::vector<std::string>& args_in, Io& io) {
    std::vector<std::string> args = args_in;
    const bool yes = take_flag(args, "--yes"), with_models = take_flag(args, "--models");
    if (!args.empty()) return usage_error(*io.err, "uninstall", "unexpected argument '" + args[0] + "'");
    const fs::path root = env.root;
    if (!env.config_error.empty()) *io.err << "tona: warning: " << env.config_error << "\n";
    if (!env.release) return *io.err << "tona: uninstall is for a release installation\n", kExitFailed;
    if (!looks_like_installation(root))
        return *io.err << "tona: " << env.root << " is not a Tona installation (no versions/ folder)\n", kExitFailed;
    if (const int c = confirm_uninstall(env, yes, with_models, io); c != kExitOk) return c == kExitUsage ? kExitOk : c;
    const bool models = with_models || ask_remove_models(env, yes, io);
    const fs::path models_path(env.models_dir);
    if (const std::string err = check_custom_models_removable(env, root, models_path, models); !err.empty())
        return *io.err << "tona: " << err << "\n", kExitFailed;
    if (!stop_for_uninstall(env, control, io)) return kExitFailed;
    disable_autostarts(env, *io.out);
    stop_companions(env, *io.out);
    remove_unit(env, *io.out);
    remove_command_link(root, *io.out);
    remove_desktop_and_path(env, root, *io.out);
    remove_settings(env, *io.out);
#ifndef _WIN32
    remove_engine_cache(root, *io.out);
#endif
    std::string err = remove_installation(root, models_path, models, *io.out);
    if (err.empty() && models) err = remove_custom_models_dir(env, root, models_path);
    if (!err.empty()) return *io.err << "tona: " << err << "\n", kExitFailed;
    print_uninstall_summary(env, root, models, *io.out);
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
    if (const update::StateResult st = update::load_state(update::Layout{update::install_root_for(exe)});
        st.ok && update::is_known_platform(st.state.platform))
        platform = st.state.platform;
    return "tona " + version_of_exe(exe) + " " + platform + " " + backend + "\n";
}

std::string build_win_remove_later_script(const std::string& ping_exe, const std::vector<std::string>& paths,
                                          const std::string& root, bool models) {
    if (!safe_cmd_path(ping_exe)) return {};
    std::string script = "\"" + ping_exe + "\" -n 4 127.0.0.1 >NUL";
    for (const std::string& np : paths) {
        if (!safe_cmd_path(np)) return {};
        script += " & rmdir /s /q \"" + np + "\"";
    }
    if (models) {
        if (!safe_cmd_path(root)) return {};
        script += " & rmdir \"" + root + "\"";
    }
    return script;
}

}  // namespace tona::client
