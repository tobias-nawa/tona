// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// tona setup without a screen: --print, --dry-run, --json, --yes, --config. It builds the plan from the same start
// and the same choices as the pages (core/start.h) and runs the steps one by one.
#include "headless.h"

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include <csignal>
#include <cstdio>
#include <filesystem>
#include <format>
#include <iostream>
#include <string>

#include "core/catalog.h"
#include "core/cli_plan.h"
#include "core/exit_codes.h"
#include "core/policy/use_policy.h"
#include "core/release/model_fetch.h"
#include "core/release/release_steps.h"
#include "core/service/shell_path.h"
#include "core/service/start.h"
#include "core/sys.h"
#include "core/win/user_path.h"
#include "offer/offer.h"

namespace tona::install {

namespace {

bool headless_has_terminal() {
#ifdef _WIN32
    return _isatty(_fileno(stdin)) != 0 && _isatty(_fileno(stdout)) != 0;
#else
    return isatty(STDIN_FILENO) != 0 && isatty(STDOUT_FILENO) != 0;
#endif
}

bool ask_yes_no_tty(const std::string& question) {
    std::printf("%s [y/N] ", question.c_str());
    std::fflush(stdout);
    std::string answer;
    if (!std::getline(std::cin, answer)) return false;
    return answer == "y" || answer == "Y" || answer == "yes" || answer == "YES";
}

std::vector<std::string> model_limitations(const std::string& id) {
    std::vector<std::string> out;
    const offer::ModelCard* c = offer::model_card(id);
    if (!c) return out;
    for (const offer::Remark& w : c->weaknesses) {
        const std::string text = w.text.empty() ? w.brief : w.text;
        if (!text.empty()) out.push_back(text);
    }
    return out;
}

// The exit code of a step that failed: a download has its own, so a script can retry only that
int failed_code(const Step& st) { return st.title.starts_with("Fetch and verify") ? kExitDownload : kExitFailed; }

}  // namespace

std::string step_header(size_t index, size_t count, const Step& st) {
    // a step that is done keeps its number and its line: the numbers of the steps that run have no gap
    return std::format("\n== {}/{} {}{}\n", index + 1, count, st.title, st.done ? " (already done)" : "");
}

// Runs the steps one by one; stops at the first failure. The failure line names the reason the step gave (its last
// line of output, as the screen does) and falls back to the command or description when it said nothing.
int run_steps(const std::vector<Step>& st, const std::string& repo, std::FILE* err) {
    for (size_t i = 0; i < st.size(); i++) {
        std::fputs(step_header(i, st.size(), st[i]).c_str(), stdout);
        std::fflush(stdout);
        if (st[i].done) continue;
        std::string last;
        const int r = run_step(st[i], repo, [&last](const std::string& l) {
            std::printf("%s\n", l.c_str());
            std::fflush(stdout);
            const std::string text = l.substr(0, l.find_last_not_of(" \t\r\n") + 1);
            if (text.empty()) return;
            const size_t nl = text.find_last_of('\n');
            last = nl == std::string::npos ? text : text.substr(nl + 1);
        });
        if (r != 0) {
            std::fprintf(err, "Step failed (status %d): %s\n", r, (last.empty() ? st[i].cmd : last).c_str());
            if (settings_untouched(st, i)) std::fprintf(err, "Settings left as they were.\n");
            return failed_code(st[i]);
        }
    }
    return kExitOk;
}

namespace {

std::string done_text(bool release, bool macos, bool has_app) {
    const std::string app = has_app ? "Chat app: tona app, " : "";
    if (release && macos)
        return "\nDone. " + app +
               "control center: tona, API & key: tona api, server: tona start (stop: tona stop). Start at login: tona "
               "autostart on.\n";
    return release ? "\nDone. " + app +
                         "control center: tona (also updates), API & key: tona api, server: tona start. Start at "
                         "login: tona autostart on.\n"
                   : "\nDone. " + app +
                         "control center: tona, API & key: tona api, agents: tona claude | opencode | junie | pi\n";
}

}  // namespace

std::string ensure_headless_policies(const Settings& s, const std::string& models_dir, const ModelSource& src,
                                     const AcceptIo& io) {
    for (const std::string& id : models_of(s)) {
        const CatalogEntry* e = find_entry(id);
        if (!e) continue;
        const UsePolicy p = use_policy_of(*e);
        if (p.url.empty()) continue;
        if (!io.ask) {
            if (policy_start_gate(*e, p, models_dir).empty()) continue;
            return std::format(
                "{}: the use policy ({}) has not been accepted yet. Run interactively on a terminal "
                "(or run: tona accept {}), or select another model (for example: tona setup --models ornith --yes).",
                id, p.url, id);
        }
        if (const std::string err = accept_policy(*e, p, models_dir, src, model_limitations(id), io); !err.empty())
            return err;
    }
    return "";
}

namespace {

bool check_headless_policies(const Settings& s, const Target& t) {
    AcceptIo policy_io;
    policy_io.show = [](const std::string& text) {
        std::fputs(text.c_str(), stdout);
        std::fflush(stdout);
    };
    if (headless_has_terminal()) policy_io.ask = ask_yes_no_tty;
    if (const std::string err = ensure_headless_policies(s, models_dir_of(t), ModelSource{}, policy_io); !err.empty()) {
        std::fprintf(stderr, "\ntona setup: %s\n", err.c_str());
        return false;
    }
    return true;
}

void print_headless_done(const Settings& s, const Target& t, const PathEnv& env) {
    const std::string bin = t.bin_dir.empty() ? env.home + "/.local/bin" : t.bin_dir;
    const char* app_name = t.windows ? "tona-app.exe" : "tona-app";
    const std::filesystem::path app_path = t.release
                                               ? std::filesystem::path(t.root) / "current" / "bin" / app_name
                                               : std::filesystem::path(t.repo) / "work" / "build" / "app" / app_name;
    std::error_code ec;
    const bool app_found = !t.dir().empty() && std::filesystem::is_regular_file(app_path, ec);
    std::fputs(done_text(t.release, t.macos, app_found).c_str(), stdout);
    if (!s.shell) return;
    for (const std::string& line :
         t.windows ? user_path_advice(bin, env.path, s.modify_path) : path_advice(env, bin, s.modify_path))
        std::printf("%s\n", line.c_str());
}

}  // namespace

namespace {

// Ctrl+C asks the running download to stop at its next chunk. A second Ctrl+C ends the program at once (the default
// handler is back after the first), for a step that is not a download.
class StopOnSignal {
public:
    StopOnSignal() {
        download_stop() = false;
        old_int_ = std::signal(SIGINT, on_signal);
        old_term_ = std::signal(SIGTERM, on_signal);
    }
    ~StopOnSignal() {
        std::signal(SIGINT, old_int_);
        std::signal(SIGTERM, old_term_);
    }
    StopOnSignal(const StopOnSignal&) = delete;
    StopOnSignal& operator=(const StopOnSignal&) = delete;

private:
    static void on_signal(int sig) {
        download_stop() = true;
        std::signal(sig, SIG_DFL);
    }
    using Handler = void (*)(int);
    Handler old_int_, old_term_;
};

}  // namespace

int run_steps_stoppable(const std::vector<Step>& st, const std::string& repo, std::FILE* err) {
    int r = kExitOk;
    {
        const StopOnSignal stop_on_signal;
        r = run_steps(st, repo, err);
    }
    if (r != kExitOk && download_stop()) std::fputs(download_stopped_text().c_str(), err);
    return r;
}

int run_headless_plan(const Options& o, const Target& t, const Start& st, PlanDoc& plan, bool dry, std::FILE* err) {
    const PathEnv env = current_path_env();
    if (st.module) {
        plan.steps = plan_steps(st.h, st.settings, t);
        for (Step& f : finish_steps(st.settings, t, env)) plan.steps.push_back(std::move(f));
    }
    const int code = plan_exit_code(plan);
    std::fputs((o.json ? plan_json(plan) : plan_text(plan)).c_str(), stdout);
    // the last lines are what the user reads: the reason stands right above "Aborted", and under a dry run too (its
    // exit code is the same, and a script that reads only stderr needs it)
    if (code != kExitOk) std::fprintf(err, "\n%s", plan_abort_reason(plan, t.release).c_str());
    if (dry) return code;
    if (code != kExitOk) {
        std::fprintf(err, "Aborted: fix the errors above first, then run again.\n");
        return code;
    }
    if (!check_headless_policies(st.settings, t)) return kExitFailed;
    const int r = run_steps_stoppable(plan.steps, t.dir(), stderr);
    if (r == kExitOk) print_headless_done(st.settings, t, env);
    return r;
}

int run_headless(const Options& o, const Target& t, bool dry) {
    Start st;
    FlowError err;
    if (!make_start(o, t, false, st, err)) {
        std::fprintf(stderr, "tona setup: %s\n", err.text.c_str());
        return err.code;
    }
    PlanDoc plan = make_plan(st.h, st.module, st.selection, st.settings, t.release, models_dir_of(t));
    return run_headless_plan(o, t, st, plan, dry, stderr);
}

}  // namespace tona::install
