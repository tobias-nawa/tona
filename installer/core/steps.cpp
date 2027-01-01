// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/steps.h"

#include <algorithm>
#include <filesystem>
#include <format>
#include <fstream>
#include <optional>

#include "core/catalog.h"
#include "core/config.h"
#include "core/flow.h"
#include "core/module.h"
#include "core/release/release_steps.h"
#include "core/sys.h"

namespace fs = std::filesystem;

namespace tona::install {

namespace {

bool model_present(const std::vector<ModelInfo>& cat, const std::string& id) {
    for (const ModelInfo& m : cat)
        if (m.id == id) return m.present;
    return false;
}

// the interpreter's name: python3 does not exist on Windows
std::string python_of(const Hardware& h) { return h.os == "windows" ? "python" : "python3"; }

// exit 0 when the JSON on stdin says ready (no jq: Windows has none)
const char* const kReadyCheck = "'import json,sys; sys.exit(0 if json.load(sys.stdin).get(\"ready\") else 1)'";

std::string get_model(const std::string& py, const std::string& id, const std::string& from) {
    std::string c = py + " -I tools/get_model.py " + id;
    if (!from.empty()) c += " --from " + quote(from);
    return c;
}

// ~/.local/bin/tona -> <repo>/work/build/engine/tona: a program, so it works in every shell (PATH: shell_path.h)
bool tona_linked(const std::string& repo) {
    std::error_code ec;
    const fs::path link = fs::path(home()) / ".local/bin/tona";
    return fs::is_symlink(link, ec) && fs::read_symlink(link, ec) == fs::path(repo) / "work/build/engine/tona";
}

int link_tona(const std::string& repo, const LineFn& out) {
    const std::string bin = home() + "/.local/bin";
    link_commands(bin, {{"tona", repo + "/work/build/engine/tona"}}, out);
    return 0;
}

void append_mmproj_steps(std::vector<Step>& st, const Hardware& h, const Settings& s,
                         const std::vector<ModelInfo>& cat) {
    std::vector<std::string> seen;
    for (const std::string& id : models_of(s)) {
        const std::string mid = mmproj_entry_id(id);
        if (mid.empty() || std::find(seen.begin(), seen.end(), mid) != seen.end()) continue;
        seen.push_back(mid);
        st.push_back({"Fetch and verify vision tower " + mid + " (SHA-256)",
                      get_model(python_of(h), mid, id == s.model ? s.model_from : ""),
                      model_present(cat, mid),
                      {}});
    }
}

}  // namespace

std::vector<Step> plan_steps(const Hardware& h, const Settings& s, const Target& t) {
    if (t.release) return plan_release_steps(h, s, t, ReleaseSources{});
    const std::string& repo = t.repo;
    std::vector<Step> st;
    const Module* mod = find_module(h);
    if (mod)
        for (Step& tc : mod->toolchain(repo)) st.push_back(std::move(tc));
    const std::vector<ModelInfo> cat = load_catalog(repo);
    // An existing download is verified and linked instead of fetched again (--model-from, the drafter's old folder).
    // The model the server starts with comes first; the drafter belongs to it.
    for (const std::string& id : models_of(s))
        st.push_back({"Fetch and verify model " + id + " (SHA-256)",
                      get_model(python_of(h), id, id == s.model ? s.model_from : ""),
                      model_present(cat, id),
                      {}});
    if (s.drafter != "none") {
        const std::string id = drafter_entry_id(s.drafter, s.model);
        st.push_back({"Fetch and verify drafter " + id,
                      get_model(python_of(h), id,
                                fs::exists(fs::path(repo) / "work/models/draft") ? repo + "/work/models/draft" : ""),
                      model_present(cat, id),
                      {}});
    }
    append_mmproj_steps(st, h, s, cat);
    // Only the HIP backend's models have an expert profile (Metal keeps every expert in the mapping)
    for (const std::string& id : models_of(s)) {
        const std::string prof = "work/profile/" + id + ".bin";
        if (fs::exists(fs::path(repo) / "toolchain/profiles" / (id + ".bin")))
            st.push_back({"Expert profile " + id,
                          std::format("mkdir -p work/profile && cp toolchain/profiles/{}.bin {}", id, prof),
                          fs::exists(fs::path(repo) / prof),
                          {}});
    }
    st.push_back({kDevConfTitle, "(written by tona setup)", false,
                  [s = s, repo = repo](const LineFn& out) {  // copies (release_steps.cpp)
                      if (!save(s, repo)) return 1;
                      out("written: " + conf_path(repo));
                      return 0;
                  }});
    st.push_back({"Build the engine", "just build", false, {}});
    const std::string url = std::format("http://127.0.0.1:{}", s.port);
    // never touch a server that is already running (e.g. the installed service). Loading takes 1 to 3 min; after
    // 10 min (the limit of every wait in the project) the run stops the server and fails with the log's place
    st.push_back(
        {"Trial run: start the server, measure the speed (~2 min), stop it",
         std::format(
             "if curl -sf -m 1 {0}/status >/dev/null; then echo 'a server is already running on port {1}, "
             "trial run skipped'; exit 0; fi; just start && end=$(($(date +%s) + 600)) && until curl -sf -m 1 "
             "{0}/status | {3} -I -c {4} >/dev/null 2>&1; do if ! just alive >/dev/null 2>&1; then echo 'the server "
             "stopped while loading; its log:'; just log; just stop; exit 1; fi; if [ $(date +%s) -ge $end ]; then "
             "echo 'server not ready "
             "after 10 min, trial run aborted (log: just start printed it)'; just stop; exit 1; fi; sleep 1; done && "
             "TONA_API_KEY_FILE={2} {3} -I scripts/bench-set.py {0}; r=$?; just stop; exit $r",
             url, s.port, s.api_key ? quote(config_dir() + "/api-key") : "none", python_of(h), kReadyCheck),
         false,
         {}});
    if (s.service) st.push_back({"Set up the service (starts at login)", "just install-service", false, {}});
    if (s.shell)
        st.push_back({"Command tona in ~/.local/bin", "(link to " + repo + "/work/build/engine/tona)",
                      tona_linked(repo), [repo = repo](const LineFn& out) { return link_tona(repo, out); }});
    return st;
}

bool settings_untouched(const std::vector<Step>& steps, size_t failed) {
    for (size_t i = failed + 1; i < steps.size(); i++)
        if (steps[i].title.starts_with(kDevConfTitle) || steps[i].title.starts_with(kReleaseConfTitle)) return true;
    return false;
}

int run_step(const Step& st, const std::string& repo, const LineFn& on_line) {
    if (st.action) return st.action(on_line);
#ifdef _WIN32
    // the steps are shell: Git Bash runs them, from a script file (no quoting between cmd.exe and bash)
    const std::optional<std::string> bash = git_bash();
    if (!bash) {
        on_line("Git for Windows not found (bash.exe): install it from https://gitforwindows.org");
        return 1;
    }
    const fs::path script = fs::path(repo) / "work" / "tona-step.sh";
    std::error_code ec;
    fs::create_directories(script.parent_path(), ec);
    std::ofstream(script, std::ios::binary) << windows_step_script(repo, st.cmd);
    const int status = run_process({with_separator(*bash, '\\'), script.string()}, on_line).status;
    fs::remove(script, ec);
    return status;
#else
    return run("cd " + quote(repo) + " && " + st.cmd, on_line).status;
#endif
}

void append_mmproj_steps(std::vector<Step>& st, const Hardware& h, const Settings& s,
                         const std::vector<ModelInfo>& cat) {
    std::vector<std::string> seen;
    for (const std::string& id : models_of(s)) {
        const std::string mid = mmproj_entry_id(id);
        if (mid.empty() || std::find(seen.begin(), seen.end(), mid) != seen.end()) continue;
        seen.push_back(mid);
        st.push_back({"Fetch and verify vision tower " + mid + " (SHA-256)",
                      get_model(python_of(h), mid, id == s.model ? s.model_from : ""),
                      model_present(cat, mid),
                      {}});
    }
}

}  // namespace tona::install
