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

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <ostream>
#include <sstream>
#include <vector>

#include "core/catalog.h"
#include "core/flow.h"
#include "core/policy/use_policy.h"
#include "core/release_steps.h"
#include "core/sys.h"
#include "offer/offer.h"
#include "third_party/nlohmann/json.hpp"

namespace fs = std::filesystem;

namespace tona::client {

namespace {

bool is_llm_catalog_entry(const install::CatalogEntry& e) {
    return e.kind == "model" && !e.files.empty() && !e.id.ends_with("-mmproj") && !install::is_side_model(e.id);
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

// macOS and Windows: the pid file that `tona stop` reads. macOS: the server keeps this pid through the exec; Windows:
// this process stays, the server is its child in a job that ends with it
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

}  // namespace

namespace {

#ifdef _WIN32
// The server as a child that dies with this process: `tona stop` ends this process, and the job takes the server along
// (a child of a terminated process would otherwise run on). The server gets this process's standard handles, which
// `tona start` pointed at server.log.
int run_in_job(const std::vector<std::string>& argv, std::ostream& err) {
    std::error_code ec;
    if (argv.empty() || !fs::is_regular_file(argv[0], ec))
        return err << "tona: cannot start " << (argv.empty() ? std::string("server") : argv[0]) << "\n", 1;
    std::string cmd = install::join_win_cmdline(argv);
    HANDLE job = CreateJobObjectA(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!job || !SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof limits)) {
        const DWORD e = GetLastError();
        if (job) CloseHandle(job);
        return err << "tona: cannot create the job of the server: error " << e << "\n", 1;
    }
    STARTUPINFOA si{};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE), si.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    PROCESS_INFORMATION pi{};
    // suspended, so that the server is in the job before it can start a child of its own
    if (!CreateProcessA(argv[0].c_str(), cmd.data(), nullptr, nullptr, TRUE, CREATE_SUSPENDED | CREATE_NO_WINDOW,
                        nullptr, nullptr, &si, &pi)) {
        const DWORD e = GetLastError();
        CloseHandle(job);
        err << "tona: cannot start " << argv[0] << ": error " << e << "\n";
        return 1;
    }
    if (!AssignProcessToJobObject(job, pi.hProcess)) {
        const DWORD e = GetLastError();
        TerminateProcess(pi.hProcess, 1);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        CloseHandle(job);
        err << "tona: cannot assign the server to a job: error " << e << "\n";
        return 1;
    }
    ResumeThread(pi.hThread);
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    CloseHandle(job);
    return static_cast<int>(code);
}
#endif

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
    const int code = run_in_job(p.launch.argv, err);
    std::error_code ec;
    fs::remove(env.server_pid(), ec);
    return code;
#else
    for (const auto& [name, value] : p.launch.env) ::setenv(name.c_str(), value.c_str(), 1);
    if (::chdir(p.launch.workdir.c_str()) != 0) return err << "tona: cannot enter " << p.launch.workdir << "\n", 1;
    std::vector<char*> argv;
    argv.reserve(p.launch.argv.size() + 1);
    for (const std::string& a : p.launch.argv) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);
    ::execv(argv[0], argv.data());
    err << "tona: cannot start " << p.launch.argv[0] << ": " << std::strerror(errno) << "\n";
    return 1;
#endif
}

}  // namespace tona::client
