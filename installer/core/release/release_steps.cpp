// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/release/release_steps.h"

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>

#include "core/catalog.h"
#include "core/config.h"
#include "core/desktop/launcher.h"
#include "core/flow.h"
#include "core/module.h"
#include "core/release/release_base.h"
#include "core/service/autostart.h"
#include "core/service/shell_path.h"
#include "core/sys.h"
#include "core/win/owner_only.h"
#include "core/win/user_path.h"
#include "update/config.h"
#include "update/crypto.h"
#include "update/fsutil.h"
#include "update/install.h"
#include "update/keys.h"
#include "update/state.h"
#include "update/switch.h"

namespace fs = std::filesystem;

namespace tona::install {

namespace {

std::string key_path() { return native_path(config_dir() + "/api-key"); }
std::optional<update::UpdateEnv> default_update_env(const Hardware& h, const Settings& s, const Target& t,
                                                    std::string& error) {
    update::UpdateEnv env;
    env.layout.root = t.root;
    env.platform = release_platform(h, s);
    env.keys = update::release_keys();
    const auto base = setup_release_base(own_version(), error);
    if (!base) return std::nullopt;
    env.base = *base;
    env.fetch.allow_http_loopback = base->allow_http_loopback;
    return env;
}

int install_signed_release(const Hardware& h, const Settings& s, const ReleaseSources& src, const Target& t,
                           const LineFn& out) {
    std::string error;
    const auto env = src.update ? src.update : default_update_env(h, s, t, error);
    if (!env) return out("Nothing installed: " + error), 1;
    const update::CheckOutcome check = update::check_for_update(*env);
    if (check.kind == update::CheckOutcome::Kind::Failed) return out("Nothing installed: " + hinted(check.error)), 1;
    const update::Manifest& m = check.release.manifest;
    if (const std::string wrong = pinned_mismatch(env->base, m.version); !wrong.empty())
        return out("Nothing installed: " + wrong), 1;
    out(std::format("release {} (sequence {}), {} MB, signature and manifest verified", m.version, m.seq,
                    m.total_bytes() / 1000000));
    update::InstallHooks hooks;
    int shown = -1;
    hooks.progress = [&](uint64_t done, uint64_t total) {
        const int pct = total ? static_cast<int>(done * 20 / total) : 0;  // a line per 5 %
        if (pct != shown) out(std::format("  downloaded {} of {} MB", done / 1000000, total / 1000000)), shown = pct;
    };
    const update::InstallOutcome in = update::install_release(*env, check.release, hooks);
    if (!in.ok) return out("Nothing installed: " + in.error), 1;
    out("installed version " + m.version + " as " + native_path(t.root + "/current"));
    return 0;
}

// Init-captures make non-const copies: a closure holding a const object copies it when moved, and that copy may
// throw (bugprone-exception-escape, move constructors)
Step model_step(const Target& t, const Settings& s, const std::string& id, const ReleaseSources& src) {
    const CatalogEntry* e = find_entry(id);
    const std::string title = "Fetch and verify " + id + " (SHA-256)";
    if (!e)
        return {title, "(not in the catalog of this installer)", false, [id = id](const LineFn& out) {
                    out("unknown model: " + id);
                    return 1;
                }};
    auto kind = std::make_shared<StepFailure>();
    return {title, std::format("(download of {:.1f} GB at revision {}, resumable)", e->size_gb(), e->revision),
            model_present(t.models_dir, *e),
            [e, dir = t.models_dir, from = src.models, local = s.model_from, kind](const LineFn& out) {
                return fetch_model_step(*e, dir, from, local, out, *kind);
            },
            kind};
}

Step profile_step(const Target& t, const std::string& model) {
    const ProfileBlob* p = find_profile(model);
    const fs::path dest = fs::path(t.root) / "profiles" / (model + ".bin");
    std::error_code ec;
    const bool done = !p || (fs::exists(dest) && fs::file_size(dest, ec) == p->bytes.size());
    return {"Expert profile " + model, "(written from the installer to " + native_path(dest.string()) + ")", done,
            [p, dest = dest](const LineFn& out) {
                const std::string err = write_atomic(dest, std::string(p->bytes.begin(), p->bytes.end()), 0644);
                if (!err.empty()) out("Failed: " + err);
                return err.empty() ? 0 : 1;
            }};
}

bool key_needed(const Settings& s) { return s.api_key || s.network; }

Step key_step(const Settings& s) {
    std::error_code ec;
    const bool done = !key_needed(s) || (fs::exists(key_path()) && fs::file_size(key_path(), ec) > 0);
    return {"API key", "(random key, " + owner_only_text() + ", " + key_path() + ")", done, [](const LineFn& out) {
                const std::string err = ensure_api_key(key_path());
                if (!err.empty()) out("Failed: " + err);
                return err.empty() ? 0 : 1;
            }};
}

Step unit_step(const Settings& s, const Target& t) {
    const std::string file = t.unit_dir + "/" + kUnitName + ".service";
    const std::string title = s.service ? "Install the background service (starts now and at every login)"
                                        : "Install the background service (does not start at login)";
    return {title, "(" + file + ", then systemctl --user daemon-reload" + (s.service ? ", enable --now)" : ")"), false,
            [s = s, t = t](const LineFn& out) { return install_systemd_unit(t.root, t.unit_dir, s.service, out); }};
}

// Windows: no service manager. With "At login" a value of the Run key starts `tona start` at every login
// (autostart.h); without it an entry of an earlier installation is removed. Both start tona-agent at every login.
Step run_key_step(const Settings& s, const Target& t) {
    const std::string title = s.service
                                  ? "Start the server at every login (and now)"
                                  : "Start the background helper at every login (schedules, reminders, and phone app)";
    return {title, "(HKCU Run key Tona)", false, [s = s, t = t](const LineFn& out) {
                return install_login_autostart(false, t.root, s.service, s.service, out);
            }};
}

// macOS: no systemd. With "At login" a LaunchAgent runs `tona start --foreground` at every login (autostart.h);
// without it an agent of an earlier installation is removed. Both start tona-agent at every login.
Step login_agent_step(const Settings& s, const Target& t) {
    const std::string title = s.service
                                  ? "Start the server at every login (and now)"
                                  : "Start the background helper at every login (schedules, reminders, and phone app)";
    return {title, "(" + launch_agent_path() + ")", false,
            [s = s, t = t](const LineFn& out) { return install_login_autostart(true, t.root, s.service, true, out); }};
}

// ~/.local/bin/tona points into current/, so it follows every update (`tona app` launches tona-app)
Step links_step(const Target& t) {
    return {"Command tona in " + t.bin_dir, "(links to " + native_path(t.root + "/current/bin/tona") + ")", false,
            [t = t](const LineFn& out) {
                link_commands(t.bin_dir, {{"tona", t.root + "/current/bin/tona"}}, out);
                return 0;
            }};
}

// Per-user desktop launcher (Linux .desktop, macOS ~/Applications/tona.app, Windows Start Menu shortcut).
Step desktop_launcher_step(const Target& t, const PathEnv& env) {
    const std::string detail = t.windows ? "(Start Menu shortcut tona.lnk and icon)"
                               : t.macos ? "(~/Applications/tona.app)"
                                         : "(~/.local/share/applications/tona.desktop and icon)";
    return {"Desktop app launcher (tona)", detail, false, [t = t, env = env](const LineFn& out) {
                LauncherPaths paths = default_launcher_paths(t.root, t.macos, t.windows);
                paths.home = env.home, paths.xdg_data_home = env.xdg_data, paths.appdata = env.appdata;
                const std::string err = install_desktop_launcher(paths, out);
                if (!err.empty() && out) out("desktop launcher skipped: " + err);
                return 0;
            }};
}

// Linux: the background helper has its own choice. Without the tick it is not enabled, and one an earlier setup
// enabled is switched off
Step phone_login_step(const Settings& s, const Target& t) {
    const bool on = s.phone_login;
    return {on ? "Start the background helper at every login (and now)" : "No background helper at login",
            "(systemctl --user " + std::string(on ? "enable --now " : "disable --now ") + kAgentUnitName + ")", false,
            [on = on, root = t.root](const LineFn& out) {
                if (!update::systemd_user_available()) {
                    if (out) out("warning: systemd --user is not available; the background helper is not set up");
                    return 0;
                }
                const std::string err = set_agent_autostart(false, root, on, true, out);
                if (!err.empty() && out) out("Failed: " + err);
                return err.empty() ? 0 : 1;
            }};
}

Step conf_step(const Settings& s, const Target& t) {
    Settings out_s = s;
    if (!t.models_dir.empty()) out_s.models_dir = (t.models_dir == t.root + "/models") ? "" : t.models_dir;
    if (!t.cache_dir.empty()) out_s.cache_dir = (t.cache_dir == t.root + "/prompt-cache") ? "" : t.cache_dir;
    const std::string path = !t.conf_file.empty() ? t.conf_file : native_path(config_dir() + "/tona.conf");
    return {kReleaseConfTitle, "(" + path + ")", false, [s = std::move(out_s), path = path](const LineFn& out) {
                std::error_code ec;
                const std::string text = render_release_conf(s);
                const std::string err = fs::exists(path, ec)
                                            ? set_values(path, parse_values(text), cleared_optional_keys(s))
                                            : write_atomic(path, text, 0644);
                out(err.empty() ? "written: " + path : "Failed: " + err);
                return err.empty() ? 0 : 1;
            }};
}

// The switch key c of tona sets (Updater::set_checks): checks_enabled in state.json, the highest accepted seq kept
Step update_checks_step(const Settings& s, const Target& t) {
    const bool on = s.update_checks;
    return {std::string("Update checks: ") + (on ? "on, once a day" : "off"),
            "(" + native_path(t.root + "/state.json") + ")", false,
            [on = on, layout = update::Layout{t.root}](const LineFn& out) {
                update::StateResult st = update::load_state(layout);
                if (!st.ok) return out("Failed: " + st.error), 1;
                st.state.checks_enabled = on, st.state.checks_chosen = true;
                std::string err;
                try {
                    update::ensure_private_root(layout);
                    err = update::save_state(layout, st.state);
                } catch (const std::exception& e) {
                    err = e.what();
                }
                out(err.empty() ? std::string("update checks ") + (on ? "on" : "off") : "Failed: " + err);
                return err.empty() ? 0 : 1;
            }};
}

int macos_perf_threads() {
#ifdef __APPLE__
    int n = 0;
    size_t len = sizeof n;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &n, &len, nullptr, 0) == 0 && n > 0) return std::clamp(n, 2, 8);
#endif
    return 6;
}

int discrete_amd_index() {
    if (const char* v = std::getenv("ROCR_VISIBLE_DEVICES"); v && *v) {
        char* end = nullptr;
        const long idx = std::strtol(v, &end, 10);
        if (end != v && idx >= 0) return static_cast<int>(idx);
    }
    return 0;
}

}  // namespace

UnitSpec unit_spec(const Settings& s, const Target& t) {
    UnitSpec u;
    u.root = t.root;
    const std::string& models_dir = s.models_dir.empty() ? t.models_dir : s.models_dir;
    const std::string& cache_dir = s.cache_dir.empty() ? t.cache_dir : s.cache_dir;
    if (const CatalogEntry* m = is_side_model(s.model) ? nullptr : find_entry(s.model))
        u.model_file = (model_dir(models_dir, *m) / m->files[0].name()).string();
    if (const CatalogEntry* d = find_entry(drafter_entry_id(s.drafter, s.model))) {
        const std::string file = (model_dir(models_dir, *d) / d->files[0].name()).string();
        std::error_code ec;
        // A drafter file that is not there would stop the model from loading: start without it and say so
        if (fs::is_regular_file(file, ec))
            u.drafter_flag = "--" + s.drafter, u.drafter_file = file;
        else
            u.drafter_missing = file;
    }
    if (!u.model_file.empty()) u.profile = t.root + "/profiles/" + s.model + ".bin";
    u.prompt_cache = cache_dir;
    u.models_dir = models_dir;
    const bool key = s.api_key || s.network;
    u.api_key_file = key ? key_path() : "";
    // other PCs only with a key: a server open to the network without one would answer anyone
    if (s.network && key) u.host = "0.0.0.0";
    u.port = s.port, u.ctx = s.ctx, u.seqs = engine_picks_agents(s) ? 0 : s.seqs;
    u.idle_unload_s = s.idle_unload ? kDefaultIdleUnloadS : 0;
    u.ram_gb = s.ram_gb, u.vram_gb = s.vram_limit ? s.vram_gb : 0, u.prompt_cache_gb = s.prompt_cache_gb;
    u.oea = s.oea, u.role_effort = s.role_effort, u.clock_hold = s.clock_hold;
    u.priority = s.priority;
    u.backend = s.backend;
    u.gpu_index = discrete_amd_index();
    u.omp_threads = macos_perf_threads();
    return u;
}

std::string write_unit_file(const std::string& root, const std::string& unit_dir) {
    if (std::string err =
            write_atomic(fs::path(unit_dir) / (std::string(kUnitName) + ".service"), render_unit(root), 0644);
        !err.empty())
        return err;
    return write_atomic(fs::path(unit_dir) / (std::string(kAgentUnitName) + ".service"), render_agent_unit(root), 0644);
}

namespace {

std::string agents_release_lines(const Settings& s) {
    std::string out;
    if (!engine_picks_agents(s)) out += std::format("TONA_SEQS={}\n", s.seqs);
    out += std::format("TONA_SEQS_AUTO={}\n", s.agents_auto ? 1 : 0);
    return out;
}

}  // namespace

std::string render_release_conf(const Settings& s) {
    // The whole of Settings: the command tona reads the port, effort and key file, and `tona start` starts the server
    // from the rest
    const bool key = s.api_key || s.network;
    const std::string primary = is_side_model(s.model) ? std::string{} : s.model;
    return std::format(
        "# written by tona setup; the one file of the settings: tona start reads it and starts the server with them.\n"
        "TONA_PORT={}\nTONA_EFFORT={}\nTONA_API_KEY_FILE={}\nTONA_NETWORK={}\nTONA_IDLE_UNLOAD_S={}\n"
        "TONA_MODEL_ID={}\nTONA_DRAFTER={}\nTONA_CTX={}\nTONA_CTX_AUTO={}\n{}TONA_RAM_GB={:g}\n{}"
        "TONA_OEA_K0={}\nTONA_CLOCK_HOLD={}\nTONA_PROMPT_CACHE_GB={:g}\nTONA_MODELS={}\nTONA_LANGS={}\n"
        "TONA_DOCUMENTS={}\nTONA_USE={}\nTONA_PRIORITY={}\n{}",
        s.port, s.effort, key ? key_path() : "none", s.network ? 1 : 0, s.idle_unload ? kDefaultIdleUnloadS : 0,
        primary, s.drafter, s.ctx, s.ctx_auto ? 1 : 0, agents_release_lines(s), s.ram_gb, vram_limit_line(s, false),
        s.oea ? 7 : 0, s.clock_hold ? 1 : 0, s.prompt_cache_gb, join_list(models_of(s)), join_list(s.languages),
        documents_chosen(s) ? "on" : "off", s.use, s.priority,
        (s.knowledge_languages.empty() ? "" : "TONA_KNOWLEDGE_LANGS=" + join_list(s.knowledge_languages) + "\n") +
            (s.role_effort.empty() ? "" : "TONA_ROLE_EFFORT=" + s.role_effort + "\n") +
            (s.backend.empty() ? "" : "TONA_BACKEND=" + s.backend + "\n") +
            (s.models_dir.empty() ? "" : "TONA_MODELS_DIR=" + s.models_dir + "\n") +
            (s.cache_dir.empty() ? "" : "TONA_CACHE_DIR=" + s.cache_dir + "\n"));
}

void link_commands(const std::string& bin_dir, const std::vector<CommandLink>& links, const LineFn& out) {
    std::error_code ec;
    fs::create_directories(bin_dir, ec);
    for (const CommandLink& l : links) {
#ifdef _WIN32
        const fs::path plain = fs::path(bin_dir) / l.name;
        if (fs::exists(plain, ec)) {
            out(plain.string() + " exists and is not a link: left alone");
            continue;
        }
        const fs::path shim = fs::path(bin_dir) / (l.name + ".cmd");
        const std::string body = "@echo off\r\n\"" + l.target + "\" %*\r\n";
        const std::string err = write_atomic(shim, body, 0755);
        out(err.empty() ? "linked  " + shim.string() : err);
#else
        const fs::path link = fs::path(bin_dir) / l.name;
        if (fs::exists(fs::symlink_status(link, ec)) && !fs::is_symlink(link)) {
            out(link.string() + " exists and is not a link: left alone");
            continue;
        }
        fs::remove(link, ec);
        fs::create_symlink(l.target, link, ec);
        out(ec ? link.string() + ": " + ec.message() : "linked  " + link.string());
#endif
    }
}

std::vector<std::string> path_hint(const std::string& bin_dir, const std::string& path_env) {
    if (on_path(path_env, bin_dir)) return {};
    return hint_lines(bin_dir, home());
}

std::string ensure_api_key(const std::string& path) {
    std::error_code ec;
    if (fs::exists(path) && fs::file_size(path, ec) > 0) return "";
    uint8_t raw[32];
    update::random_bytes(raw, sizeof raw);
    return write_atomic(path, update::to_hex(raw, sizeof raw), 0600);
}

Target release_target(const std::string& root) {
    Target t;
    t.release = true;
    t.root = absolute_dir(root.empty() ? update::install_root() : root);
    t.models_dir = t.root + "/models";
    t.cache_dir = t.root + "/prompt-cache";
    t.unit_dir = home() + "/.config/systemd/user";
    t.conf_file = native_path(config_dir() + "/tona.conf");
#ifdef __APPLE__
    t.macos = true;
#endif
#ifdef _WIN32
    t.windows = true;
    t.bin_dir = t.root + "/current/bin";  // the folder of the command: no link, it is the same on every update
#else
    t.bin_dir = home() + "/.local/bin";
#endif
    return t;
}

namespace {

std::string linux_release_platform(const Hardware& h, const Settings& s) {
    if (s.backend == "cuda") return std::string(update::kPlatformLinuxCuda);
    if (is_hip_backend(s.backend) || s.backend == "cpu") return std::string(update::kPlatformLinux);
    if (cuda_nvidia_module().pick(h) != nullptr && hip_gfx1200_module().pick(h) == nullptr)
        return std::string(update::kPlatformLinuxCuda);
    return std::string(update::kPlatformLinux);
}

std::string windows_release_platform(const Hardware& h, const Settings& s) {
    if (s.backend == "cpu") return std::string(update::kPlatformWindows);
    if (is_hip_backend(s.backend)) return std::string(update::kPlatformWindowsHip);
    if (s.backend == "cuda") return std::string(update::kPlatformWindowsCuda);
    if (const Module* m = find_module(h)) {
        if (is_hip_backend(m->name())) return std::string(update::kPlatformWindowsHip);
        if (m->name() == "cuda") return std::string(update::kPlatformWindowsCuda);
    }
    return std::string(update::kPlatformWindows);
}

Step release_step(const Hardware& h, const Settings& s, const Target& t, const ReleaseSources& src) {
    const update::Layout layout{t.root};
    if (!src.update && is_developer_install(own_version(), layout)) return developer_install_step(t);
    const std::string want = src.update ? src.update->platform : release_platform(h, s);
    const update::StateResult cur_st = update::load_state(layout);
    const bool done = fs::exists(layout.current()) && cur_st.ok && cur_st.state.platform == want;
    return {"Fetch the signed release, verify it and install it into " + native_path(t.root),
            "(minisign signature, then SHA-256 of every file; installs versions/<v> and current)", done,
            [h = h, s = s, src = src, t = t](const LineFn& out) { return install_signed_release(h, s, src, t, out); }};
}

}  // namespace

std::string release_platform(const Hardware& h, const Settings& s) {
    if (h.os == "windows") return windows_release_platform(h, s);
    if (h.os == "macos") return std::string(update::kPlatformMacos);
    if (h.os == "linux") return linux_release_platform(h, s);
    return std::string(update::kPlatform);
}

namespace {

void append_unique_step(std::vector<Step>& st, std::vector<std::string>& seen, const std::string& id, const Target& t,
                        const Settings& s, const ReleaseSources& src) {
    if (id.empty() || std::find(seen.begin(), seen.end(), id) != seen.end()) return;
    seen.push_back(id);
    st.push_back(model_step(t, s, id, src));
}

void append_companion_steps(std::vector<Step>& st, const Settings& s, const Target& t, const ReleaseSources& src) {
    std::vector<std::string> seen_drafters, seen_mmproj;
    for (const std::string& id : models_of(s)) {
        const std::string kind = id == s.model ? s.drafter : default_drafter(id, s);
        if (kind != "none") append_unique_step(st, seen_drafters, drafter_entry_id(kind, id), t, s, src);
    }
    for (const std::string& id : models_of(s)) append_unique_step(st, seen_mmproj, mmproj_entry_id(id), t, s, src);
}

}  // namespace

std::vector<Step> plan_release_steps(const Hardware& h, const Settings& s, const Target& t, const ReleaseSources& src) {
    std::vector<Step> st;
    st.push_back(release_step(h, s, t, src));
    if (s.shell && !t.windows) st.push_back(links_step(t));
    if (key_needed(s)) st.push_back(key_step(s));  // no step for a key that is not needed
    for (const std::string& id : models_of(s)) st.push_back(model_step(t, s, id, src));
    append_companion_steps(st, s, t, src);
    for (const std::string& id : models_of(s))
        if (find_profile(id)) st.push_back(profile_step(t, id));  // no step for a model that ships no profile
    st.push_back(conf_step(s, t));  // after what can fail, so a failed run keeps the old settings; the service reads it
    if (s.unit) st.push_back(t.windows ? run_key_step(s, t) : t.macos ? login_agent_step(s, t) : unit_step(s, t));
    return st;
}

// The tasks after the installation that the user ticks on the Finish screen (or names on the command line)
std::vector<Step> finish_steps(const Settings& s, const Target& t, const PathEnv& env) {
    std::vector<Step> st;
    const std::string bin = t.bin_dir.empty() ? env.home + "/.local/bin" : t.bin_dir;
    if (s.shell && s.modify_path && !on_path(env.path, bin))
        st.push_back(t.windows ? user_path_step(bin, env.path) : path_step(bin, env));
    if (t.release && s.desktop_launcher) st.push_back(desktop_launcher_step(t, env));
    if (phone_login_offered(t)) st.push_back(phone_login_step(s, t));
    if (t.release) st.push_back(update_checks_step(s, t));
    return st;
}

}  // namespace tona::install
