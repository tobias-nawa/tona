// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/foreground.h"

#ifdef _WIN32
#include <direct.h>
#include <process.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <ostream>
#include <sstream>
#include <vector>

#include "client/supervisor_run.h"
#include "core/catalog.h"
#include "core/flow.h"
#include "core/policy/use_policy.h"
#include "core/release/release_steps.h"
#include "core/sys.h"
#include "offer/offer.h"
#include "third_party/nlohmann/json.hpp"

namespace fs = std::filesystem;

namespace tona::client {

namespace {

bool is_llm_catalog_entry(const install::CatalogEntry& e) {
    return e.kind == "model" && !e.files.empty() && !e.id.ends_with("-mmproj") && !install::is_side_model(e.id);
}

// Companion vision tower next to the model: pinned entry first, else any mmproj*.gguf in the same folder
std::string find_mmproj_path(const std::string& models_dir, const install::CatalogEntry& e,
                             const fs::path& model_file) {
    std::error_code ec;
    if (const install::CatalogEntry* vp = install::find_entry(install::mmproj_entry_id(e.id));
        vp && !vp->files.empty()) {
        const fs::path vf = install::model_dir(models_dir, *vp) / vp->files[0].name();
        if (fs::is_regular_file(vf, ec)) return vf.string();
    }
    std::vector<std::string> found;
    for (const auto& f : fs::directory_iterator(model_file.parent_path(), ec)) {
        if (!f.is_regular_file(ec)) continue;
        const std::string name = f.path().filename().string();
        if ((name.starts_with("mmproj") || name.ends_with("-mmproj.gguf")) && name.ends_with(".gguf"))
            found.push_back(f.path().string());
    }
    std::sort(found.begin(), found.end());
    return found.empty() ? std::string{} : found.front();
}

nlohmann::json catalog_entry_json(const Env& env, const install::Settings& s, const std::string& models_dir,
                                  const install::CatalogEntry& e, const fs::path& model_file) {
    nlohmann::json item = {{"id", e.id},
                           {"display_name", e.title},
                           {"model_path", model_file.string()},
                           {"profile_path", env.root + "/profiles/" + e.id + ".bin"},
                           {"n_ctx", s.ctx}};
    if (const offer::ModelCard* card = offer::model_card(e.id); card && !card->tasks.empty()) {
        item["task"] = card->tasks.front();
        item["tasks"] = card->tasks;
    }
    std::error_code ec;
    const std::string kind = e.id == s.model ? s.drafter : install::default_drafter(e.id, s);
    if (const install::CatalogEntry* d = install::find_entry(install::drafter_entry_id(kind, e.id))) {
        const fs::path df = install::model_dir(models_dir, *d) / d->files[0].name();
        if (fs::is_regular_file(df, ec)) {
            item["drafter_flag"] = "--" + kind;
            item["drafter_path"] = df.string();
        }
    }
    if (const std::string mmproj = find_mmproj_path(models_dir, e, model_file); !mmproj.empty())
        item["mmproj_path"] = mmproj;
    return item;
}

// Writes a JSON catalog of every installed model for live hot-swapping in tona-server; returns the path or "".
std::string write_models_catalog(const Env& env, const install::Settings& s) {
    nlohmann::json models = nlohmann::json::array();
    std::error_code ec;
    const std::string& models_dir = s.models_dir.empty() ? env.models_dir : s.models_dir;
    for (const install::CatalogEntry& e : install::embedded_catalog()) {
        if (!is_llm_catalog_entry(e)) continue;
        const fs::path model_file = install::model_dir(models_dir, e) / e.files[0].name();
        if (!fs::is_regular_file(model_file, ec)) continue;
        if (!install::policy_start_gate(e, install::use_policy_of(e), models_dir).empty()) continue;
        models.push_back(catalog_entry_json(env, s, models_dir, e, model_file));
    }
    if (models.empty() || env.state_dir.empty()) return {};
    const fs::path dest = fs::path(env.state_dir) / "models-catalog.json";
    const nlohmann::json doc = {{"version", 1}, {"models", std::move(models)}};
    return install::write_atomic(dest, doc.dump(2) + "\n", 0644).empty() ? dest.string() : std::string{};
}

// A speech or document model is there: the server then starts without a chat model and serves those routes
bool has_installed_side_model(const std::string& models_dir) {
    if (models_dir.empty()) return false;
    std::error_code ec;
    for (const install::CatalogEntry& e : install::embedded_catalog()) {
        if (!install::is_side_model(e.id) || e.files.empty()) continue;
        const fs::path dir = install::model_dir(models_dir, e);
        if (fs::is_regular_file(dir / e.files[0].name(), ec)) return true;
        if (install::is_document_model(e.id)) continue;  // its folder also holds a projector: the reader file decides
        if (!fs::is_directory(dir, ec)) continue;
        for (const auto& f : fs::directory_iterator(dir, ec)) {
            if (f.is_regular_file(ec) && f.path().extension() == ".gguf") return true;
        }
    }
    return false;
}

// The refusal of the use policy of the model the settings name, empty when it may start
std::string policy_error(const std::string& model, const std::string& models_dir) {
    const install::CatalogEntry* e = model.empty() ? nullptr : install::find_entry(model);
    return e ? install::start_gate(*e, install::use_policy_of(*e), models_dir) : std::string();
}

}  // namespace

ForegroundPlan plan_foreground(const Env& env) {
    ForegroundPlan p;
    if (!env.release) {
        p.error = "start --foreground is for a release installation; a checkout starts with just start";
        return p;
    }
    const install::Settings s = load_settings(env);
    install::UnitSpec spec = install::unit_spec(s, env.target());
    const std::string& models_dir = spec.models_dir.empty() ? env.models_dir : spec.models_dir;
    const bool audio_only =
        (s.model.empty() || install::is_side_model(s.model)) && has_installed_side_model(models_dir);
    if (!audio_only && (spec.model_file.empty() || !fs::exists(spec.model_file))) {
        const std::string why = s.model.empty()           ? "no model configured"
                                : spec.model_file.empty() ? "unknown model " + s.model
                                                          : "model file missing: " + spec.model_file;
        p.error = why + "; run tona setup";
        return p;
    }
    if (!audio_only) {
        if (const std::string err = policy_error(s.model, models_dir); !err.empty()) {
            p.error = err;
            return p;
        }
    }
    spec.models_catalog = audio_only ? std::string{} : write_models_catalog(env, s);
    p.launch = install::server_launch(spec, env.macos, env.windows);
    p.ram_gb = spec.ram_gb;
    if (!spec.drafter_missing.empty())
        p.note = "the drafter file " + spec.drafter_missing + " is missing: starting without a drafter";
    return p;
}

std::string own_unit_name(const std::string& cgroup_text) {
    std::istringstream in(cgroup_text);
    std::string line, last;
    while (std::getline(in, line))
        if (!line.empty()) last = line;
    const size_t slash = last.rfind('/');
    const std::string leaf = slash == std::string::npos ? last : last.substr(slash + 1);
    return leaf.ends_with(".service") ? leaf : std::string();
}

std::string memory_property_args(double ram_gb) {
    return "MemoryHigh=" + std::to_string(install::memory_high_bytes(ram_gb)) +
           " MemoryMax=" + std::to_string(install::memory_max_bytes(ram_gb)) + " MemorySwapMax=0";
}

namespace {

// MemoryHigh (90%) and MemoryMax follow the RAM limit of tona.conf, which the unit does not know. A warning, not a
// stop: the server keeps to TONA_RAM_GB itself, the cgroup limit is the second line of defense.
void limit_memory(double ram_gb, std::ostream& err) {
    std::ifstream in("/proc/self/cgroup");
    if (!in) return;
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string unit = own_unit_name(ss.str());
    if (unit.empty() || ram_gb <= 0) return;
    const install::RunResult r = install::run("systemctl --user set-property --runtime " + install::quote(unit) + " " +
                                              memory_property_args(ram_gb) + " 2>&1");
    if (r.status != 0)
        err << "tona: could not set the memory limit of " << unit << ": " << install::trim(r.out) << "\n";
}

// Without a service manager: the pid file that `tona stop` reads names this process, the supervisor of the server
void write_pid_file(const Env& env) {
    std::error_code ec;
    fs::create_directories(env.state_dir, ec);
#ifdef _WIN32
    const auto pid = _getpid();
#else
    const auto pid = ::getpid();
#endif
    // Through a rename: `tona start` reads this file while it waits, and a rewrite in place can be read half done
    (void)install::write_atomic(env.server_pid(), std::to_string(pid) + "\n", 0644);
}

// The pid file names this process only while it runs: a newer start may have written its own by the time this one ends
void remove_own_pid_file(const Env& env) {
    std::error_code ec;
    if (install::trim(install::read_file(env.server_pid())) == std::to_string(install::current_pid()))
        fs::remove(env.server_pid(), ec);
}

}  // namespace

int run_foreground(const Env& env, std::ostream& err) {
    const ForegroundPlan p = plan_foreground(env);
    if (!p.error.empty()) return err << "tona: " << p.error << "\n", 1;
    if (!p.note.empty()) err << "tona: " << p.note << "\n";
    if (env.background())
        write_pid_file(env);
    else
        limit_memory(p.ram_gb, err);
#ifdef _WIN32
    for (const auto& [name, value] : p.launch.env) _putenv_s(name.c_str(), value.c_str());
    _putenv_s("NoDefaultCurrentDirectoryInExePath", "1");
    if (_chdir(p.launch.workdir.c_str()) != 0) return err << "tona: cannot enter " << p.launch.workdir << "\n", 1;
#else
    for (const auto& [name, value] : p.launch.env) ::setenv(name.c_str(), value.c_str(), 1);
    if (::chdir(p.launch.workdir.c_str()) != 0) return err << "tona: cannot enter " << p.launch.workdir << "\n", 1;
#endif
    if (env.background()) {
        // No service manager: this process stays as the parent of the server and starts it again after a crash
        // (supervisor.h), the rule that the systemd unit applies on Linux
        const int code = run_supervised(p.launch.argv, env.server_log(), env.server_restarting(), {}, err);
        remove_own_pid_file(env);
        std::error_code ec;
        fs::remove(env.server_restarting(), ec);
        return code;
    }
#ifndef _WIN32
    std::vector<char*> argv;
    argv.reserve(p.launch.argv.size() + 1);
    for (const std::string& a : p.launch.argv) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);
    ::execv(argv[0], argv.data());
    err << "tona: cannot start " << p.launch.argv[0] << ": " << std::strerror(errno) << "\n";
#endif
    return 1;
}

}  // namespace tona::client
