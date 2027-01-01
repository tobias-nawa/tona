// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Terminal wizard of the installer (FTXUI): 2-step progressive disclosure (Languages & Coding, Recommended for you
// with all supported models inline) plus an automatic Hardware screen on preflight failure, 80 x 24, consistent keys.
// Options (context, agents, room, directory, server) sit behind `o`, deeper engine tuning behind `e`, details behind
// `i`.
#pragma once

#include <atomic>
#include <chrono>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/cli_args.h"
#include "core/flow.h"
#include "core/policy/use_policy.h"
#include "core/release/model_fetch.h"
#include "core/report.h"
#include "core/room.h"
#include "core/service/shell_path.h"
#include "core/service/start.h"
#include "core/setup/recommend.h"
#include "core/space.h"
#include "core/steps.h"
#include "core/ui/model_list.h"
#include "core/ui/progress.h"
#include "ftxui/component/component.hpp"
#include "ftxui/component/screen_interactive.hpp"
#include "ftxui/dom/elements.hpp"
#include "tui_widgets.h"

namespace tona::install {

// Columns of "What next": the command, then what it does
inline constexpr int kCommandWidth = 24;
inline constexpr const char* kAgentsTitle = "Code with an agent against Tona";
inline constexpr std::string_view kNotInstalled = "Not installed: ";

// What decides the rows of "What next"
struct NextInfo {
    bool has_app = false;       // tona-app is installed: `tona app` works
    bool server_up = true;      // the server runs: otherwise the first row says how to start it
    bool tona_command = true;   // the command tona is installed ("Command tona"); false: only its path is shown
    bool coding_agents = true;  // a coding task or language was chosen: the block about agents is shown
    std::string tona_path;      // without the command: the program to run
};
// The lines of the final page "What next": the PATH note first (the commands need it), then the commands in fixed
// columns, then one row per coding agent that is there (the missing ones share one line)
std::vector<std::string> what_next_lines(const std::vector<std::string>& path_hint,
                                         const std::vector<std::string>& installed, const NextInfo& info = {});

// A coding task or language was chosen: only then the last page lists the coding agents
bool has_coding_model(const Settings& s);
// The program `tona` of this install, for the page of an install without the command
std::string tona_program(const Target& t);

// The models the last page names: the chat model that starts with the server, the other chat models that were
// downloaded, and the audio models (transcription), all by their display name
struct ReadyModels {
    std::string chat;
    std::vector<std::string> also, audio;
};
ReadyModels ready_models(const Settings& s);
// The first line of the last page; an audio-only install has no chat model to name
std::string ready_headline_text(const ReadyModels& m, const std::string& base_url, bool server_up);
// The rows under it: which chat model starts with the server when there are several; with no chat model, the audio
// models
std::vector<std::string> ready_model_rows(const ReadyModels& m);
// The agent programs (claude, opencode, junie, pi) found on PATH
std::vector<std::string> installed_agents();

// The last `rows` rows of the log, each entry wrapped to `width` (cut nowhere, a long line takes more rows)
std::vector<std::string> log_tail(const std::deque<std::string>& log, int width, int rows);

// The line under a stopped installation. `release_step_failed`: the failed step is the install of the signed release
// (the first step of a release plan), so nothing is installed and there is no `tona` to run. `error` is what that step
// said. After a later step the program is installed and `tona setup` goes on.
std::string stop_advice(bool release_step_failed, const std::string& error);
// The model name for `tona setup --models` from the title of a download step; empty for any other step and for a
// drafter (it follows its model)
std::string model_of_step_title(const std::string& title);

// What the failed-download page offers. The order comes from the kind of failure the fetch step reported (steps.h),
// never from the wording of its message. `space_fits`: the free space, read again just now, holds what is left to
// download (only a full drive asks).
enum class FailChoice { Resume, DownloadAgain, FreeSpace, Untick, Quit, QuitSetToken, QuitFixPermissions };
struct FailPlan {
    std::vector<FailChoice> choices;
    int preselect = 0;
};
FailPlan failed_plan(FailureKind kind, bool space_fits);
std::string failed_choice_label(FailChoice c);
// The one sentence about what is left on disk
std::string failed_files_sentence(FailureKind kind, bool bytes_kept);

// What the screen shows besides the 2 main pages
enum class View { Pages, Options, Details, Advanced, Help, NoGpu, NoSpace, Policy, Failed, Plan };

// One row of the model page: a model of a task table, or the speaker-label row (no `ranked`, no task)
struct PickRow {
    std::string task;
    const RankedModel* ranked = nullptr;
    const offer::ModelCard* card = nullptr;
};

// The tables of the model page and their rows in screen order; `rows` points into `tables`
struct PickPage {
    std::vector<TaskTable> tables;
    std::vector<PickRow> rows;
};

// State of one step while the installation runs
enum class StepState { Waiting, Running, Done, Failed };

// Fetch state of a model's live use policy while View::Policy is open
enum class PolicyLoad { Idle, Loading, Ready, Failed };

class Wizard {
public:
    Wizard(Start start, Options opts, Target target);
    ~Wizard();
    Wizard(const Wizard&) = delete;
    Wizard& operator=(const Wizard&) = delete;

    // Runs until the user quits; returns the exit status of the installation (0 if none ran).
    int run();

    // For the tests: the machine's PATH and profiles, the state after the steps, a key, the screen as text
    void set_path_env(PathEnv e) { path_env_ = std::move(e); }
    // The coding agents the last page lists as installed; without it the page looks them up on PATH
    void set_agents(std::vector<std::string> a) { agents_ = std::move(a); }
    void stage_finished();
    void stage_failed(const std::string& message);  // the last step failed and said `message`
    bool press(const ftxui::Event& e) { return on_event(e); }
    // Replaces what runs a step (the tests: no download, no install); the default is run_step
    using StepRunner = std::function<int(const Step&, const std::string&, const LineFn&)>;
    void set_step_runner(StepRunner r) { runner_ = std::move(r); }
    // The reading of the free space while a page says there is too little of it (refresh_free_disk), and the wait
    // between two readings. run() sets the real one; tests give their own and no wait.
    using DiskProbe = std::function<int64_t()>;
    void set_free_disk_probe(DiskProbe probe, std::chrono::milliseconds every) {
        disk_probe_ = std::move(probe), disk_every_ = every;
    }
    // Where the models could go when they do not fit (find_places reads the real mounts). Tests give a fixed list, so a
    // screen reads the same on every machine.
    using PlacesProbe = std::function<std::vector<Place>(const std::string&)>;
    void set_places_probe(PlacesProbe probe) { places_probe_ = std::move(probe); }
    // Replaces the HTTP source used to fetch model use policies (tests with a loopback server)
    void set_policy_model_source(ModelSource src) { policy_source_ = std::move(src); }
    // What run() does when the screen has ended: asks a running installation to stop (true if there was one). A test
    // calls it in place of the Ctrl+C that ends the screen loop.
    bool stop_running_install();
    // Waits for the installation thread (the tests); the state after it is the one the user would see
    void wait_installed() {
        if (worker_.joinable()) worker_.join();
    }
    // What run() returns, and what it prints when the user left before anything was installed
    int exit_code() const { return left_early_ ? 1 : result_.load(); }
    std::string exit_message() const { return left_early_ ? "Nothing was installed." : ""; }
    bool done() const { return exited_; }  // the user left: q, Esc on the last stop, Enter after the run
    std::string screen_text() {
        sync_view();  // the installation thread cannot change the view itself
        refresh_free_disk();
        return ui::render_text(frame(body(), keys_element()), cols_, rows_);
    }
    void set_size(int cols, int rows) { cols_ = cols, rows_ = rows; }
    // Where the user is: the page, and the overlay or state on it (the tests name every one)
    Page page() const { return page_; }
    // Rows the page of the moment needs at the width of the terminal; more than it has (rows - 4) means the bottom is
    // cut
    int body_rows() {
        sync_view();
        ftxui::Element e = body();
        ftxui::Screen s = ftxui::Screen::Create(ftxui::Dimension::Fixed(cols_), ftxui::Dimension::Fit(e));
        ftxui::Render(s, e);
        return s.dimy();
    }
    View view() const { return view_; }
    void set_interactive(bool on) { interactive_ = on; }
    ftxui::Screen screen_image() { return ui::render_screen(frame(body(), keys_element()), cols_, rows_); }
    // The all-models picker shows these models instead of the offer data (tests with many models)
    void use_models(list::ListInput in) { models_override_ = std::move(in); }
    const Settings& settings() const { return st_.settings; }

    // Every page and state as text at 80 x 24, for the documentation and for a look without a terminal. Uses the
    // machine as it is; the states that need a special machine are staged.
    std::string dump_all();

private:
    void stage_second_download();  // tui_dump.cpp
    // rendering (tui.cpp)
    ftxui::Element render();
    ftxui::Element frame(const ftxui::Element& body, ftxui::Element keys);
    ftxui::Element too_small(int w, int h);
    std::string page_name(Page p) const;
    ftxui::Element body();
    ftxui::Element keys_element();
    int page_keys() const;
    int policy_keys() const;
    int key_line(View v) const;
    int details_top_ = 0;  // rows of the details page scrolled off the top

    // Step 1 and hardware pages (tui_pages.cpp)
    ftxui::Element machine_body();
    ftxui::Element hardware_strip() const;
    ftxui::Elements machine_rows();
    ftxui::Element support_row() const;
    ftxui::Elements preflight_rows() const;
    ftxui::Element tasks_body();
    ftxui::Elements plan_rows() const;
    ftxui::Element plan_body() const;
    std::vector<std::string> speed_lines(const offer::ModelCard& c) const;
    ftxui::Elements details_rows() const;
    int details_overflow() const;
    ftxui::Element details_body() const;
    // speed of a model on this machine under the current settings; hi == 0 without a backend module
    Estimate model_estimate(const std::string& id) const;
    bool key_tasks(const ftxui::Event& e);
    bool key_details(const ftxui::Event& e);

    // shared model helpers and legacy list view (tui_models.cpp)
    ftxui::Element models_body();
    ftxui::Elements model_notes() const;
    ftxui::Element model_totals(const std::string& dir) const;
    ftxui::Element list_element(const list::ListView& v, int width) const;
    list::ListInput model_input() const;
    list::Item model_item(const offer::ModelCard& c, const std::string& dir, size_t index) const;
    bool key_models(const ftxui::Event& e);
    bool key_model_row(const ftxui::Event& e, const list::ListInput& in);
    bool searching() const { return false; }

    // options behind `o` and advanced settings behind `e` (tui_room.cpp)
    ftxui::Element options_body();
    ftxui::Element advanced_body();
    bool key_options(const ftxui::Event& e);
    bool key_advanced(const ftxui::Event& e);
    bool key_advanced_row(const ftxui::Event& e);
    void options_changed();
    double planned_ram() const;
    void change_option_row(int dir);
    // Options > Directory (tui_folder.cpp)
    bool models_dir_editable() const;
    bool options_on_folder() const;  // the cursor of the Options page is on the models folder, which can be changed
    void start_models_dir_edit();
    void apply_models_dir();
    bool key_models_dir(const ftxui::Event& e);
    ftxui::Element models_dir_value(bool here);
    ftxui::Element install_dir_line();
    int advanced_rows() const;
    Limits limits_now() const { return st_.module ? limits_of(*st_.module, st_.settings) : Limits{}; }

    // Step 2 (Recommended for you) and states (tui_states.cpp)
    ftxui::Element review_body();
    // the model page (tui_pick.cpp)
    PickPage pick_page() const;
    ftxui::Element pick_body();
    ftxui::Elements pick_lines(const PickPage& page, int name_w, int speed_w, std::vector<int>& hits, int& focus_line);
    ftxui::Elements pick_notes() const;
    ftxui::Element pick_header(const std::string& task, int name_w, int speed_w) const;
    std::string also_in(const PickRow& r) const;
    ftxui::Element pick_row(const PickRow& r, bool here, int name_w, int speed_w) const;
    ftxui::Elements pick_detail(const PickRow& r, int width) const;
    ftxui::Element pick_download_line() const;
    bool pick_short_of_space() const;
    uint64_t selected_download() const;  // bytes still to download for the current selection
    std::string pick_speed_text(const PickRow& r) const;
    int pick_window(int focus_line, int total, int rows);
    void pick_toggle(const PickRow& r);
    void tick_audio_defaults();
    bool audio_text_ticked() const;
    bool key_pick(const ftxui::Event& e);
    bool mouse_pick(const ftxui::Event& e);
    ftxui::Element help_body();
    ftxui::Element no_gpu_body();
    ftxui::Element no_space_body();
    ftxui::Element failed_body();
    bool key_review(const ftxui::Event& e);
    bool key_review_installing(const ftxui::Event& e);
    bool key_no_space(const ftxui::Event& e);
    bool key_failed(const ftxui::Event& e);
    bool key_no_gpu(const ftxui::Event& e);
    void sync_view();
    std::string step1_signature() const;
    Settings selected_settings() const;
    void sync_selection_settings();
    void sync_step2_models(bool force);
    void check_space();
    void recheck_space();
    bool disk_short() const;
    int64_t read_free_disk() const;
    void refresh_free_disk();
    void apply_space_option(size_t i);

    // navigation and events (tui.cpp)
    bool on_event(const ftxui::Event& e);
    void leave() { exited_ = true, screen_.Exit(); }
    // q or a screen too small for the pages: before the installation started nothing was installed
    void quit() { left_early_ = !installing_, leave(); }
    bool key_common(const ftxui::Event& e);
    bool on_view_event(const ftxui::Event& e);
    void enter_page(Page p);
    void forward();
    void leave_machine_page();
    void back();

    // use-policy confirmation before download (tui_policy.cpp)
    std::vector<std::string> unaccepted_policy_models() const;
    bool begin_policy_review();
    void start_policy_fetch();
    void finish_policy_fetch();
    void accept_policies();
    ftxui::Elements policy_rows() const;
    ftxui::Element policy_body();
    bool key_policy(const ftxui::Event& e);

    // installation (tui_install.cpp)
    void start_install();
    void run_install_steps();
    void log_line(const std::string& line);  // one entry per line of `line`
    void on_progress(const Progress& p);
    void reset_progress();
    std::string step_label(size_t i) const { return labels_[i]; }
    void make_plan();  // sets plan_ and labels_ together
    ftxui::Element step_rows();
    ftxui::Elements step_row(size_t i);
    ftxui::Elements step_detail(StepState st, size_t last_lines);
    ftxui::Elements finish_rows();
    void probe_running_server();
    ftxui::Elements server_rows(std::string& url, bool& up);
    ftxui::Elements stop_rows();
    bool total_wanted(bool done, bool failed) const;
    std::string failed_models();
    void enter_failed();
    std::string failed_step_text();
    ftxui::Elements failed_details();
    bool act_failed(FailChoice c);
    void leave_failed();
    ftxui::Element total_rows();                             // rule and the bar over all downloads, while the steps run
    std::pair<std::string, std::string> run_header() const;  // the header line while the steps run and after them

    // the Finish screen (tui_finish.cpp): the tasks after the steps, each with the user's tick
    bool finishing();  // the steps are done and the screen has not been applied yet
    bool finishing_now() const { return installing_ && finished_ && result_ == 0 && !finish_applied_; }
    void build_finish();
    ftxui::Element finish_body();
    bool key_finish(const ftxui::Event& e);
    void apply_finish();

    enum class FinishKind { Path, Launcher, Phone, Updates };
    struct FinishRow {
        std::string label, note;
        bool on = true;
        FinishKind kind = FinishKind::Updates;
    };

    struct PolicyPrompt {
        std::vector<std::string> queue;  // models with a policy that is not accepted yet
        std::vector<UsePolicy> policies;
        std::vector<PolicyText> live;  // what the publishers serve now: what the acceptance records
        std::vector<bool> drift;       // the live text differs from the reviewed one: not shown, a review matter
        PolicyLoad state = PolicyLoad::Idle;
        int fetches = 0;  // how often the terms were asked for: a retry that fails again shows its count
    };

    // Largest members first: no padding holes (clang-analyzer-optin.performance.Padding)
    uint64_t dl_total_ = 0, dl_base_ = 0, dl_step_total_ = 0;
    std::chrono::steady_clock::time_point started_ = std::chrono::steady_clock::now(), last_progress_ = started_;
    std::thread worker_;
    std::thread policy_worker_;
    ModelSource policy_source_;
    PolicyPrompt policy_;
    std::vector<Package> pk_;
    std::vector<SpaceOption> space_opts_;
    std::vector<Place> places_;
    PlacesProbe places_probe_;
    std::vector<SetupRec> recs_;
    std::vector<std::string> unfit_;  // proposed models that stay off because the drive is too small
    std::vector<FinishRow> finish_;
    std::vector<std::string> finish_errors_;  // what a failed Finish task said; the page stays until Enter succeeds
    std::vector<Step> plan_;                  // the steps, computed when install starts
    // step_text of each step, fixed when the plan is made (the disk changes during the run)
    std::vector<std::string> labels_;
    std::vector<StepState> state_;       // guarded by log_mu_
    std::vector<std::string> step_out_;  // what the running step said (guarded by log_mu_): shown if it fails
    Progress progress_;
    std::string edit_;
    std::string message_;  // one line below the page: why Enter did nothing
    std::string current_;
    bool documents_declined_ = false;  // the reader was unticked by the user (page 2) or by an earlier setup
    std::string step1_sig_;            // tracks Step 1 inputs so Step 2 recomputes only when Step 1 changes
    StepRunner runner_ = [](const Step& st, const std::string& repo, const LineFn& l) { return run_step(st, repo, l); };
    mutable std::mutex log_mu_;
    std::deque<std::string> log_;
    RateMeter total_meter_;
    list::ListState list_;  // the all-models picker: sort, search, cursor
    std::optional<list::ListInput> models_override_;
    ftxui::ScreenInteractive screen_ = ftxui::ScreenInteractive::Fullscreen();
    RateMeter meters_[2];  // one per phase: the download rate survives a hash pass in between
    PathEnv path_env_ = current_path_env();
    std::optional<std::vector<std::string>> agents_;
    Target target_;
    Options opts_;
    Start st_;
    // The settings file a Tona server was started from, when one answers on its port now (a second setup over a
    // running install); what setup changes since then applies at its next restart
    std::optional<Settings> running_;
    Page page_ = Page::Tasks;
    View view_ = View::Pages;
    View before_help_ = View::Pages;
    View before_details_ = View::Pages;
    View before_advanced_ = View::Pages;
    int cols_ = ui::kWidth, rows_ = ui::kHeight;  // the terminal, at least 80 x 24
    std::vector<int> pick_hits_;                  // per body line of the model page: the row it shows, -1 for none
    int pick_rows_ = 0, pick_scroll_ = 0;
    int cursor_ = 0;      // row/chip on the current page or state
    int adv_cursor_ = 0;  // row in the advanced settings
    Priority priority_ = Priority::Balanced;
    std::atomic<int> result_ = 0;
    bool show_machine_ = false;  // true only when a hardware warning exists
    bool show_api_key_ = false;  // [k] reveal/hide API key on Ready screen
    bool report_ = false;        // the hardware report on the page without a graphics card
    bool show_log_ = false;
    FailureKind failure_ = FailureKind::None;  // why the download stopped (the failed step's kind)
    bool bytes_kept_ = false;                  // the failed model has bytes on disk
    FailPlan fail_plan_;                       // the choices of the failed-download page
    std::atomic<bool> fetch_failed_ = false;   // the installation stopped at a download
    bool server_only_ = false;
    bool editing_ = false;  // a number or path is being typed
    bool finish_built_ = false, finish_applied_ = false;
    bool installing_ = false;
    std::atomic<bool> finished_ = false;
    bool has_progress_ = false;  // a step reports numbers (guarded by log_mu_)
    bool left_early_ = false;    // q before the installation started: exit code 1
    bool exited_ = false;        // screen_.Exit() was asked (a screen that never ran cannot say so)
    bool interactive_ = false;   // true only when running on an interactive TTY (Wizard::run)
    DiskProbe disk_probe_;
    std::chrono::milliseconds disk_every_{5000};  // a person who frees space sees it within a few seconds
    std::chrono::steady_clock::time_point disk_read_at_ = std::chrono::steady_clock::now();
    std::atomic<bool> disk_watch_ = false;  // a page shows too little space: run() wakes the screen for a reading
    bool more_languages_ = false;           // "+ More" expanded on Step 1 spoken languages
    bool ram_custom_ = false;               // user edited RAM limit in Advanced or loaded a custom value from tona.conf
    bool drafter_custom_ = false;           // user edited drafter in Advanced or loaded a custom value from tona.conf

    Settings& s() { return st_.settings; }
    const Settings& s() const { return st_.settings; }
};

}  // namespace tona::install
