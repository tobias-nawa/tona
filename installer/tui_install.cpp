// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The installation thread of the wizard and the rows that show its progress.
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <format>

#include "core/config.h"
#include "core/describe.h"
#include "core/port.h"
#include "core/release_steps.h"
#include "core/shell_path.h"
#include "core/space.h"
#include "core/start.h"
#include "core/sys.h"
#include "core/win/user_path.h"
#include "offer/offer.h"
#include "tui.h"
#include "tui_widgets.h"

using namespace ftxui;

namespace tona::install {

namespace {

// Columns of "What next": the command, then what it does
constexpr int kCommandWidth = 24;
constexpr const char* kAgentsTitle = "Code with an agent against Tona";
constexpr std::string_view kNotInstalled = "Not installed: ";

// The agents `tona <agent>` starts (engine/client/agents/agent.cpp): program name and product name
struct AgentName {
    const char* program;
    const char* product;
};
// Screen updates per second at most: a fast line reports far more often, and every update redraws the page
constexpr auto kProgressInterval = std::chrono::milliseconds(250);

}  // namespace

const AgentName kAgents[] = {{"claude", "Claude Code"}, {"opencode", "OpenCode"}, {"junie", "Junie"}, {"pi", "Pi"}};

std::vector<std::string> installed_agents() {
    std::vector<std::string> out;
    for (const AgentName& a : kAgents)
        if (which(a.program)) out.emplace_back(a.program);
    return out;
}

std::vector<std::string> what_next_lines(const std::vector<std::string>& path_hint,
                                         const std::vector<std::string>& installed, bool has_tona_app, bool server_up) {
    std::vector<std::string> out;
    const auto row = [&](const std::string& cmd, const std::string& what) {
        out.emplace_back(ui::pad(cmd, kCommandWidth) + what);
    };
    // Without "Start at login" nothing has started the server: say how, before anything that needs it
    if (!server_up) row("tona start", "start the server (agents start it themselves)");
    if (has_tona_app) row("tona app", "open the local chat and notes app");
    row("tona", "open the control center");
    row("tona status", "see the state, also over SSH");
    row("tona api", "OpenAI & Anthropic endpoints + API key");
    out.emplace_back(kAgentsTitle);
    // One row per agent that is there; the others share one line, so the page fits 24 rows with a path hint under it
    std::string missing;
    for (const AgentName& a : kAgents) {
        if (std::find(installed.begin(), installed.end(), a.program) != installed.end())
            row(std::string("tona ") + a.program + " ~/project", a.product);
        else
            missing += (missing.empty() ? "" : ", ") + std::string(a.product);
    }
    if (installed.empty()) {
        out.emplace_back("No coding agent found (" + missing + "). Install one first:");
        out.emplace_back(ui::docs_link("docs/use/client.md#coding-agents"));
    } else if (!missing.empty()) {
        out.emplace_back(std::string(kNotInstalled) + missing);
    }
    if (!path_hint.empty()) out.emplace_back();
    out.insert(out.end(), path_hint.begin(), path_hint.end());
    return out;
}

// The labels are read from the disk once: a model the install just fetched must not turn into "already here"
void Wizard::make_plan() {
    plan_ = plan_steps(st_.h, s(), target_);
    labels_.clear();
    for (const Step& st : plan_) labels_.push_back(step_text(st, models_dir_of(target_)));
}

void Wizard::log_line(const std::string& line) {
    {
        std::lock_guard lk(log_mu_);
        // A message with the command on its own line is two entries: the log view cuts at 79 columns
        for (size_t from = 0; from <= line.size();) {
            const size_t nl = line.find('\n', from);
            const std::string part = line.substr(from, nl == std::string::npos ? std::string::npos : nl - from);
            log_.push_back(part), step_out_.push_back(part);
            if (log_.size() > 400) log_.pop_front();
            if (nl == std::string::npos) break;
            from = nl + 1;
        }
    }
    screen_.PostEvent(Event::Custom);
}

void Wizard::on_progress(const Progress& p) {
    const auto now = std::chrono::steady_clock::now();
    {
        std::lock_guard lk(log_mu_);
        // a new phase always shows: the end of the download must not hide the start of the verification
        if (has_progress_ && p.phase == progress_.phase && p.done < p.total && now - last_progress_ < kProgressInterval)
            return;
        last_progress_ = now;
        has_progress_ = true, progress_ = p;
        const double t = std::chrono::duration<double>(now - started_).count();
        meters_[static_cast<int>(p.phase)].add(t, p.done);
        if (p.phase == Phase::Download) dl_step_total_ = p.total, total_meter_.add(t, dl_base_ + p.done);
    }
    screen_.PostEvent(Event::Custom);
}

void Wizard::reset_progress() {
    std::lock_guard lk(log_mu_);
    has_progress_ = false;
    step_out_.clear();
    for (RateMeter& m : meters_) m.reset();
}

std::string stop_advice(bool release_step_failed, const std::string& error) {
    if (!release_step_failed) return "Stopped, see the log (l). After fixing it, run tona setup again.";
    // A signature or hash that does not match is not something the user can fix; a retry fetches the files again
    const bool mismatch = error.contains("signature check failed") || error.contains("does not match");
    if (mismatch)
        return "Nothing was installed: the download did not match (log: l). Run the install command again; if it "
               "repeats, report it at https://github.com/tobias-nawa/tona/issues";
    // "request failed" is the client's word for a connection that did not come about (no network, name, timeout)
    if (error.contains("request failed"))
        return "Nothing was installed. Check the network and run the install command again.";
    return "Nothing was installed. The step below says why; then run the install command again.";
}

std::string model_of_step_title(const std::string& title) {
    const std::string head = "Fetch and verify ";
    const std::string tail = " (SHA-256)";
    if (!title.starts_with(head) || title.starts_with(head + "drafter")) return "";
    std::string id = title.substr(head.size());
    if (id.starts_with("model ")) id.erase(0, 6);
    if (id.ends_with(tail)) id.resize(id.size() - tail.size());
    return id;
}

void Wizard::run_install_steps() {
    set_progress_sink([this](const Progress& p) { on_progress(p); });
    for (size_t i = 0; i < plan_.size() && result_ == 0; i++) {
        if (plan_[i].done) {
            {
                std::lock_guard lk(log_mu_);
                state_[i] = StepState::Done;
            }
            continue;
        }
        reset_progress();
        {
            std::lock_guard lk(log_mu_);
            state_[i] = StepState::Running;
        }
        screen_.PostEvent(Event::Custom);
        result_ = runner_(plan_[i], target_.dir(), [this](const std::string& l) { log_line(l); });
        {
            std::lock_guard lk(log_mu_);
            state_[i] = result_ == 0 ? StepState::Done : StepState::Failed;
            dl_base_ += dl_step_total_, dl_step_total_ = 0;
        }
        if (result_ != 0) {
            // A command is named so that the user can repeat it. A step that ran inside the installer has said why it
            // failed; only a silent one needs the line.
            bool silent;
            {
                std::lock_guard lk(log_mu_);
                silent = step_out_.empty();
            }
            if (!plan_[i].action)
                log_line(std::format("Step failed (status {}): {}", result_.load(), plan_[i].cmd));
            else if (silent)
                log_line(std::format("Step failed (status {}).", result_.load()));
            failure_ = plan_[i].failure ? plan_[i].failure->kind : FailureKind::Other;
            fetch_failed_ = plan_[i].title.starts_with("Fetch and verify");
        }
    }
    // The next run starts from the choices of this one until every step is done
    if (result_ == 0) clear_unfinished(target_);
    finished_ = true;
    screen_.PostEvent(Event::Custom);
}

void Wizard::start_install() {
    make_plan();
    mark_unfinished(s(), target_);
    {
        std::lock_guard lk(log_mu_);
        state_.assign(plan_.size(), StepState::Waiting);
    }
    result_ = 0, finished_ = false, installing_ = true;
    dl_total_ = load_split(s(), models_dir_of(target_)).download, dl_base_ = dl_step_total_ = 0;
    total_meter_.reset();
    worker_ = std::thread([this] { run_install_steps(); });
}

// The lines under a step: its progress while it runs, its whole error when it failed. Called with log_mu_ held.
Elements Wizard::step_detail(StepState st, size_t last_lines) {
    constexpr int kMark = 3;
    Elements l;
    if (st == StepState::Running && has_progress_) {
        const int pct = percent_of(progress_);
        const char* what = progress_.phase == Phase::Download ? "downloading" : "verifying SHA-256";
        l.push_back(hbox({ui::dim(ui::pad("", kMark) + ui::pad(what, 18)), ui::progress_bar(pct, 30),
                          ui::plain(std::format(" {} %", pct))}));
        l.push_back(ui::dim(ui::pad("", kMark) + progress_text(progress_, meters_[static_cast<int>(progress_.phase)])));
    } else if (st == StepState::Failed) {
        // The whole error, wrapped: the cause and the command to fix it must not be cut at the screen edge
        for (size_t k = step_out_.size() > last_lines ? step_out_.size() - last_lines : 0; k < step_out_.size(); k++)
            for (const std::string& w : ui::wrap_lines(step_out_[k], 72)) l.push_back(ui::bad(ui::pad("", kMark) + w));
    } else if (st == StepState::Running && !log_.empty()) {
        l.push_back(ui::dim(ui::pad("", kMark) + ui::fit(log_.back(), 66)));
    }
    return l;
}

Elements Wizard::step_row(size_t i) {
    Elements l;
    if (step_label(i).empty()) return l;  // the drafter is part of its model
    const StepState st = state_[i];
    // a character as well as a colour: NO_COLOR keeps the state readable
    const char* mark = st == StepState::Done      ? "✓"
                       : st == StepState::Running ? "▸"
                       : st == StepState::Failed  ? "✗"
                                                  : "·";
    constexpr int kMark = 3;
    const std::vector<std::string> text = ui::wrap_lines(step_label(i), 72);
    for (size_t k = 0; k < text.size(); k++) {
        const std::string prefix = ui::pad(k == 0 ? mark : "", kMark);
        if (st == StepState::Done)
            l.push_back(hbox({ui::good(prefix), ui::plain(text[k])}));
        else if (st == StepState::Running)
            l.push_back(ui::title(prefix + text[k]));
        else if (st == StepState::Failed)
            l.push_back(ui::bad(prefix + text[k]));
        else
            l.push_back(ui::dim(prefix + text[k]));
    }
    // A failed download says why in one plain sentence; the raw text and the progress lines are in the log (l)
    const bool plain = st == StepState::Failed && plan_[i].failure && !plan_[i].failure->plain.empty();
    if (plain) {
        for (const std::string& w : ui::wrap_lines(plan_[i].failure->plain, 72)) l.push_back(ui::bad("   " + w));
    } else {
        for (Element& e : step_detail(st, 4)) l.push_back(std::move(e));
    }
    return l;
}

// A stop before anything was loaded shows no bar: "0 %" says nothing, and the rows are needed for the advice
bool Wizard::total_wanted(bool done, bool failed) const {
    return !done && !show_log_ && installing_ && !(failed && dl_base_ == 0);
}

// A rule and one bar over everything to download (not the hash passes): percent, bytes, time left. Nothing to
// download, nothing to show. Called with log_mu_ held.
Element Wizard::total_rows() {
    if (dl_total_ == 0) return ui::blank();
    const bool fetching = has_progress_ && progress_.phase == Phase::Download;
    const uint64_t done = std::min(dl_total_, dl_base_ + (fetching ? progress_.done : dl_step_total_));
    const int pct = static_cast<int>(done * 100 / dl_total_);
    std::string tail = std::format(" {} %  {} of {}", pct, size_text(double(done)), size_text(double(dl_total_)));
    const double left = fetching ? total_meter_.remaining(dl_total_) : -1;
    if (left >= 0) tail += "  " + duration_text(left) + " left";
    std::string rule;
    for (int i = 0; i < 78; i++) rule += "─";
    return vbox({ui::dim(rule), hbox({ui::plain(ui::pad("Total", 8)), ui::progress_bar(pct, 24), ui::plain(tail)})});
}

namespace {

Element api_key_ready_row(bool reveal) {
    const std::string key = trim(read_file(native_path(config_dir() + "/api-key")));
    const std::string shown = key.empty()      ? "(saved in ~/.config/tona/api-key)"
                              : reveal         ? key
                              : key.size() > 8 ? key.substr(0, 4) + "••••••••" + key.substr(key.size() - 4)
                                               : "••••••••";
    return hbox(
        {ui::dim("API key     "), ui::plain(shown), ui::dim("   [k] " + std::string(reveal ? "hide" : "reveal"))});
}

void append_what_next_line(Elements& l, const std::string& line) {
    if (line == kAgentsTitle || line.starts_with(kNotInstalled) || line.starts_with("No coding agent"))
        l.push_back(ui::dim(line));
    else if (line.starts_with("✓"))
        l.push_back(hbox({ui::good("✓"), ui::plain(line.substr(3))}));
    else if (line.starts_with("tona") && line.size() > kCommandWidth)
        l.push_back(hbox({ui::title(line.substr(0, kCommandWidth)), ui::plain(line.substr(kCommandWidth))}));
    else if (line.size() <= 78)
        l.push_back(ui::plain(line));
    else
        for (const std::string& w : ui::wrap_lines(line, 78)) l.push_back(ui::plain(w));
}

// Setup deletes nothing: a model that is no longer chosen keeps its files, and the page says so
void append_kept_lines(Elements& l, const std::vector<KeptModel>& kept) {
    for (const KeptModel& k : kept)
        for (const std::string& w : ui::wrap_lines(kept_line(k), 78)) l.push_back(ui::dim(w));
}

}  // namespace

// The advice under a stopped installation. Called with log_mu_ held.
Elements Wizard::stop_rows() {
    Elements l;
    if (show_log_) return l;
    size_t failed = state_.size();
    for (size_t i = 0; i < state_.size() && failed == state_.size(); i++)
        if (state_[i] == StepState::Failed) failed = i;
    std::string said;
    for (const std::string& row : log_) said += row + "\n";
    for (const std::string& w : ui::wrap_lines(stop_advice(target_.release && failed == 0, said), ui::kWidth))
        l.push_back(ui::bad(w));
    if (failed < plan_.size() && settings_untouched(plan_, failed))
        l.push_back(ui::plain("Settings left as they were."));
    return l;
}

// The first line of the last page. The server runs when the steps started it ("Start at login", which also starts it
// now) or when it ran before this setup
static Element ready_headline(const Settings& s, const std::string& base_url, bool server_up) {
    const std::string model = offer::model_card(s.model) ? offer::model_card(s.model)->name : s.model;
    return hbox({ui::good("✓ "), ui::plain(server_up ? std::format("Server {} · Model {}", base_url, model)
                                                     : std::format("Model {} · server not started yet", model))});
}

// A server of this install answers on the port its settings file names: setup cannot tell more than that, so it says
// nothing about a server it did not find
void Wizard::probe_running_server() {
    const std::string conf = target_.release ? target_.conf_file : conf_path(target_.repo);
    std::error_code ec;
    if (!st_.had_conf || conf.empty() || !std::filesystem::exists(conf, ec)) return;
    const Settings was = load(conf, st_.settings);
    if (probe_port(was.port) == PortState::Ours) running_ = was;
}

// The headline of the last page and, over a server that ran before, what it keeps until a restart. A server of an
// earlier run keeps the settings it started with, on its old port.
Elements Wizard::server_rows(std::string& url, bool& up) {
    const std::string host = s().network ? "0.0.0.0" : "127.0.0.1";
    const bool started = s().service && s().unit;
    const Settings* before = running_ && !started ? &*running_ : nullptr;
    url = std::format("http://{}:{}", host, before ? before->port : s().port);
    up = started || before;
    Elements l = {ready_headline(before ? *before : s(), url, up)};  // the model it names is the one that runs now
    const std::vector<std::string> changed =
        before ? server_changes(*before, s(), target_.repo) : std::vector<std::string>{};
    if (changed.empty()) return l;
    std::string names;
    for (const std::string& c : changed) names += (names.empty() ? "" : ", ") + c;
    for (const std::string& w : ui::wrap_lines(
             "The running server keeps its settings (changed: " + names + "). Restart to apply them: tona restart", 78))
        l.push_back(ui::warn(w));
    return l;
}

Elements Wizard::finish_rows() {
    Elements l;
    if (!finished_) return l;
    if (result_ != 0) {
        // the log view is the log: it does not point at itself
        return stop_rows();
    }
    l.push_back(ui::blank());
    std::string shown_url;
    bool server_up = false;
    for (Element& r : server_rows(shown_url, server_up)) l.push_back(std::move(r));
    append_kept_lines(l, kept_models(s(), models_dir_of(target_)));
    l.push_back(ui::blank());
    l.push_back(ui::title("What next"));
    const std::string bin = target_.bin_dir.empty() ? home() + "/.local/bin" : target_.bin_dir;
    const std::vector<std::string> hint = !s().shell        ? std::vector<std::string>{}
                                          : target_.windows ? user_path_advice(bin, path_env_.path, s().modify_path)
                                                            : path_advice(path_env_, bin, s().modify_path);
    const char* app_name = target_.windows ? "tona-app.exe" : "tona-app";
    const std::filesystem::path app_path =
        target_.release ? std::filesystem::path(target_.root) / "current" / "bin" / app_name
                        : std::filesystem::path(target_.repo) / "work" / "build" / "app" / app_name;
    std::error_code ec;
    const bool app_found = !target_.dir().empty() && std::filesystem::is_regular_file(app_path, ec);
    for (const std::string& line : what_next_lines(hint, agents_ ? *agents_ : installed_agents(), app_found, server_up))
        append_what_next_line(l, line);
    l.push_back(ui::dim(std::format("OpenAI API  {}/v1   Anthropic  {}", shown_url, shown_url)));
    if (s().api_key || s().network) l.push_back(api_key_ready_row(show_api_key_));
    return l;
}

// "Setting up Tona" with the number of the running step, then "Tona is installed" and "Tona is ready"
std::pair<std::string, std::string> Wizard::run_header() const {
    size_t shown = 0, done = 0;
    {
        std::lock_guard lk(log_mu_);
        for (size_t i = 0; i < plan_.size(); i++) {
            if (step_label(i).empty()) continue;
            shown++;
            if (state_[i] == StepState::Done) done++;
        }
    }
    if (finishing_now()) return {"Tona is installed", std::format("all {} steps done", shown)};
    if (finished_ && result_ == 0) return {"Tona is ready", ""};
    return {"Setting up Tona", std::format("step {} of {}", std::min(done + 1, shown), shown)};
}

// The last `rows` rows of the log, each entry wrapped to `width` (cut nowhere, a long line takes more rows)
std::vector<std::string> log_tail(const std::deque<std::string>& log, int width, int rows) {
    std::vector<std::string> wrapped;
    for (size_t i = log.size(); i-- > 0 && static_cast<int>(wrapped.size()) < rows;) {
        std::vector<std::string> parts = ui::wrap_lines(log[i], width);
        if (parts.empty()) parts.emplace_back();
        wrapped.insert(wrapped.begin(), parts.begin(), parts.end());
    }
    if (static_cast<int>(wrapped.size()) > rows) wrapped.erase(wrapped.begin(), wrapped.end() - rows);
    return wrapped;
}

namespace {

void append(Elements& to, Elements rows) {
    for (Element& r : rows) to.push_back(std::move(r));
}

}  // namespace

Element Wizard::step_rows() {
    std::lock_guard lk(log_mu_);
    Elements l;
    // after a good run the steps give way to the last page: it needs the room
    const bool done = finished_ && result_ == 0;
    // after a failed run the next action comes first: a long error under a step must not push it off the screen
    const bool failed = finished_ && result_ != 0;
    if (failed) append(l, finish_rows());
    for (size_t i = 0; i < (show_log_ || done ? 0 : plan_.size()); i++) append(l, step_row(i));
    if (total_wanted(done, failed)) l.push_back(total_rows());
    if (show_log_)
        for (const std::string& row : log_tail(log_, std::max(ui::kWidth - 1, cols_ - 1), std::max(16, rows_ - 5)))
            l.push_back(ui::dim(row));
    if (!failed && !show_log_) append(l, finish_rows());  // the log view is the log: what comes next is behind l
    if (!message_.empty()) l.push_back(ui::warn(message_));
    return vbox(l);
}

}  // namespace tona::install
