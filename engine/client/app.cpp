// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/app.h"

#include "core/policy/use_policy.h"
#include "offer/offer.h"

#ifdef _WIN32
#include <direct.h>
#include <windows.h>
#else
#include <poll.h>
#include <sys/ioctl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>

#include "client/commands/doctor.h"
#include "client/history.h"
#include "client/views/format.h"
#include "client/views/screen.h"
#include "client/views/term.h"
#include "client/views/text.h"
#include "client/views/view.h"
#include "core/hw.h"
#include "core/sys.h"

namespace fs = std::filesystem;

namespace tona::client {

namespace {

constexpr int kFrameMs = 250;  // the poller asks four times a second; drawing faster shows nothing new
constexpr auto kSlowEvery = std::chrono::seconds(5);

int port_of(const std::string& url) {
    const size_t colon = url.rfind(':');
    return colon == std::string::npos ? 0 : to_int(url.substr(colon + 1));
}

bool is_local_server_action(ActionKind kind) {
    return kind == ActionKind::SwitchModel || kind == ActionKind::StartServer || kind == ActionKind::StartOnFreePort ||
           kind == ActionKind::RestartServer || kind == ActionKind::StopServer;
}

#ifdef _WIN32
std::string read_win32_pipe(HANDLE hin, int timeout_ms, bool& eof) {
    if (GetFileType(hin) != FILE_TYPE_PIPE) {
        std::this_thread::sleep_for(std::chrono::milliseconds(timeout_ms));
        return {};
    }
    DWORD avail = 0;
    if (!PeekNamedPipe(hin, nullptr, 0, nullptr, &avail, nullptr)) {
        eof = true;
        return {};
    }
    if (avail == 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(timeout_ms));
        return {};
    }
    char buf[64];
    DWORD got = 0;
    const DWORD want = std::min<DWORD>(avail, static_cast<DWORD>(sizeof buf));
    return ReadFile(hin, buf, want, &got, nullptr) && got > 0 ? std::string(buf, got) : std::string{};
}

std::string read_win32_console(HANDLE hin, int timeout_ms, uint16_t& high_surrogate) {
    if (WaitForSingleObject(hin, static_cast<DWORD>(timeout_ms)) != WAIT_OBJECT_0) return {};
    DWORD avail = 0;
    if (!GetNumberOfConsoleInputEvents(hin, &avail) || avail == 0) return {};
    constexpr DWORD kMaxEvents = 64;
    INPUT_RECORD recs[kMaxEvents];
    DWORD got = 0;
    const DWORD want = std::min<DWORD>(avail, kMaxEvents);
    if (!ReadConsoleInputW(hin, recs, want, &got) || got == 0) return {};
    std::string bytes;
    for (DWORD i = 0; i < got; ++i) {
        if (recs[i].EventType != KEY_EVENT) continue;
        const KEY_EVENT_RECORD& ke = recs[i].Event.KeyEvent;
        const WinKeyEvent ev{ke.bKeyDown != 0, static_cast<uint16_t>(ke.wRepeatCount),
                             static_cast<uint16_t>(ke.wVirtualKeyCode), static_cast<uint16_t>(ke.uChar.UnicodeChar),
                             static_cast<uint32_t>(ke.dwControlKeyState)};
        bytes += win_key_event_to_bytes(ev, high_surrogate);
    }
    return bytes;
}
#endif

}  // namespace

#ifndef _WIN32
std::string read_posix_input(int fd, int timeout_ms, bool& eof) {
    eof = false;
    pollfd pfd{fd, POLLIN, 0};
    const int rc = ::poll(&pfd, 1, timeout_ms);
    if (rc <= 0) {
        if (rc < 0 && errno != EINTR) eof = true;
        return {};
    }
    if ((pfd.revents & POLLIN) == 0) {
        if ((pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) != 0) eof = true;
        return {};
    }
    char buf[64];
    const ssize_t n = ::read(fd, buf, sizeof buf);
    if (n > 0) return std::string(buf, static_cast<size_t>(n));
    if (n == 0 || (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK)) eof = true;
    return {};
}
#endif

Center::Center(const Env& env, CenterOptions opts) : Center(env, std::move(opts), system_control(env)) {}

Center::Center(Env env, CenterOptions opts, std::unique_ptr<Control> control)
    : env_(std::move(env)), opts_(std::move(opts)), control_(std::move(control)) {
    if (opts_.url.empty()) opts_.url = env_.url();
    local_ = is_loopback_url(opts_.url);
    if (local_) {
        if (const int port = port_of(opts_.url); port > 0) env_.port = port;
    }
    port_.store(env_.port);
    ui_.local = local_;
    ui_.config = load_config(env_);
    ui_.api_url = opts_.url;
    ui_.api_key = load_api_key_for_url(env_, opts_.url);
    std::string note;
    if (local_) updater_ = update::make_default_updater(opts_.url, note, ui_.api_key);
    ui_.launches = load_launches(env_.state_dir);
    std::error_code ec;
    ui_.agents.agent = default_agent();
    ui_.agents.project = top::sanitize_terminal_text(fs::current_path(ec).string());
    ui_.languages = detect_languages(ui_.agents.project);
    const std::string effort = ui_.config.s.effort;
    ui_.agents.effort = effort == "low" ? 0 : effort == "high" ? 2 : 1;
    if (opts_.tab == "models") ui_.tab = Tab::Models;
    if (opts_.tab == "agents") ui_.tab = Tab::Agents;
    if (opts_.tab == "settings") ui_.tab = Tab::Settings;
}

Center::~Center() { stop_threads(); }

Env Center::current_env() const {
    Env snap = env_;
    snap.port = port_.load();
    return snap;
}

void Center::request_quit() {
    {
        std::lock_guard lk(slow_mu_);
        quit_ = true;
    }
    slow_cv_.notify_all();
    if (control_) control_->cancel_downloads();  // a running download must not hold the exit
}

void Center::stop_threads() {
    request_quit();
    if (slow_.joinable()) slow_.join();
    for (std::thread& t : workers_) {
        if (t.joinable()) t.join();
    }
    workers_.clear();
    updater_.reset();
}

void Center::post(std::function<void(UiState&)> change) {
    std::lock_guard lk(post_mu_);
    posted_.push_back(std::move(change));
}

void Center::drain_posted() {
    std::vector<std::function<void(UiState&)>> now;
    {
        std::lock_guard lk(post_mu_);
        now.swap(posted_);
    }
    for (auto& change : now) change(ui_);
}

void Center::background(const std::string& what, std::function<std::string()> work, bool restarts) {
    if (busy_.exchange(true)) {
        ui_.message = tr("msg_busy");
        return;
    }
    ui_.job = what + " …";
    ui_.restarting = restarts;
    workers_.emplace_back([this, what = what, work = std::move(work)] {  // non-const copies: a const one throws on move
        const std::string err = work();
        post([what = what, err = err](UiState& ui) {
            ui.job.clear(), ui.restarting = false;
            if (!err.empty()) ui.message = top::sanitize_terminal_text(what + ": " + err);
        });
        busy_ = false;
    });
}

// Models whose use policy is accepted in its current form (the stored record only: no network)
std::vector<std::string> Center::accepted_policies() const {
    std::vector<std::string> accepted;
    for (const offer::ModelCard& m : offer::model_cards()) {
        const install::CatalogEntry* e = install::find_entry(m.id);
        if (!e) continue;
        const install::UsePolicy p = install::use_policy_of(*e);
        if (!p.url.empty() && install::policy_start_gate(*e, p, env_.models_dir).empty()) accepted.push_back(m.id);
    }
    return accepted;
}

void Center::refresh_slow() {
    const install::Hardware hw = install::detect(env_.target().dir());
    double vram = 0;
    for (const install::Gpu& g : hw.gpus)
        if (!g.integrated) vram = std::max(vram, (double)g.vram_total / 1e9);
    post([ram = (double)hw.ram_total / 1e9, vram](UiState& ui) { ui.ram_total_gb = ram, ui.vram_total_gb = vram; });
    while (!quit_) {
        const Env snap = current_env();
        const std::vector<install::ModelInfo> catalog = installed_catalog(snap);
        const bool down = server_down_ > 0;
        std::vector<Check> checks;
        int free_port = 0;
        if (down && local_) {
            checks = run_checks(gather_facts(snap, load_settings(snap)));
            for (int p = snap.port + 1; p < snap.port + 20 && !free_port; p++)
                if (probe_port(p) == PortState::Free) free_port = p;
        }
        const std::vector<std::string> accepted = accepted_policies();
        post([catalog, checks, free_port, accepted](UiState& ui) {
            ui.catalog = catalog, ui.offer = build_offer();
            for (ModelCard& c : ui.offer.cards) c.policy_accepted = std::ranges::find(accepted, c.id) != accepted.end();
            if (!checks.empty()) ui.checks = checks, ui.free_port = free_port;
        });
        std::unique_lock lk(slow_mu_);
        slow_cv_.wait_for(lk, kSlowEvery, [this] { return quit_.load(); });
    }
}

void Center::refresh_update() {
    UpdateInfo& u = ui_.update;
    u = {};
    if (!updater_) return;
    const update::UpdateView v = updater_->view();
    u.switching = v.phase == update::UpdateView::Phase::Switching;
    u.enabled = v.enabled, u.checks_on = v.checks_on, u.available = v.available, u.security = v.security;
    u.checking = v.phase == update::UpdateView::Phase::Checking;
    u.downloading = v.phase == update::UpdateView::Phase::Downloading;
    u.fraction = v.download_bytes ? (double)v.done_bytes / (double)v.download_bytes : 0;
    u.version = top::sanitize_terminal_text(v.version);
    u.message = top::sanitize_terminal_text(v.message);
    u.failed = v.failed;
    u.changelog = top::sanitize_terminal_text(v.changelog);
    u.download_mb = (double)v.download_bytes / 1e6;
}

void Center::refresh_loaded() {
    ui_.loaded_id = model_id_of_file(ui_.catalog, ui_.server.model_file);
    server_down_ = ui_.server.up ? 0 : 1;
    if (ui_.switching_to.empty() || !ui_.server.ready) return;
    if (ui_.loaded_id == ui_.switching_to) ui_.switching_from.clear(), ui_.switching_to.clear();
}

void Center::tick() {
#ifdef _WIN32
    CONSOLE_SCREEN_BUFFER_INFO csbi{};
    const bool ok = GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &csbi) != 0;
    ui_.width = ok ? csbi.srWindow.Right - csbi.srWindow.Left + 1 : 80;
    ui_.height = ok ? csbi.srWindow.Bottom - csbi.srWindow.Top + 1 : 24;
#else
    winsize ws{};
    ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws);
    ui_.width = ws.ws_col ? ws.ws_col : 80, ui_.height = ws.ws_row ? ws.ws_row : 24;
#endif
    ui_.now = (long long)std::time(nullptr);
    fill_from_feed(ui_, sh_);
    drain_posted();
    refresh_update();
    refresh_loaded();
    ui_.show_log = show_log_;
}

void Center::draw() {
    const std::string frame = frame_text(render(ui_), !no_color_requested());
#ifdef _WIN32
    DWORD written = 0;
    WriteFile(GetStdHandle(STD_OUTPUT_HANDLE), frame.data(), static_cast<DWORD>(frame.size()), &written, nullptr);
#else
    (void)!write(STDOUT_FILENO, frame.data(), frame.size());
#endif
}

void Center::read_keys() {
    bool eof = false;
#ifdef _WIN32
    HANDLE hin = GetStdHandle(STD_INPUT_HANDLE);
    if (!hin || hin == INVALID_HANDLE_VALUE) {
        std::this_thread::sleep_for(std::chrono::milliseconds(kFrameMs));
        return;
    }
    DWORD mode = 0;
    const std::string bytes = GetConsoleMode(hin, &mode) ? read_win32_console(hin, kFrameMs, win_high_surrogate_)
                                                         : read_win32_pipe(hin, kFrameMs, eof);
#else
    const int fd = input_fd_ >= 0 ? input_fd_ : STDIN_FILENO;
    const std::string bytes = read_posix_input(fd, kFrameMs, eof);
#endif
    if (eof) {
        request_quit();
        return;
    }
    if (bytes.empty()) return;
    for (const Key& key : parse_keys(bytes)) {
        // On the too-small page only q works: nothing else is visible
        if (ui_.width < kMinWidth || ui_.height < kMinHeight) {
            if (key.code == KeyCode::Char && key.ch == 'q') apply({ActionKind::Quit, ""});
            continue;
        }
        ui_.message.clear();
        apply(handle_key(ui_, key));
    }
}

bool Center::apply_local_server(const Action& a) {
    if (!is_local_server_action(a.kind)) return false;
    if (!local_) {
        ui_.message = tr("msg_remote_readonly");
        return true;
    }
    switch (a.kind) {
        case ActionKind::SwitchModel:
            do_switch(a.arg);
            break;
        case ActionKind::StartServer:
            do_start(false);
            break;
        case ActionKind::StartOnFreePort:
            do_start(true);
            break;
        case ActionKind::RestartServer:
            background(tr("job_restart"), [this] { return control_->restart(); }, true);
            break;
        case ActionKind::StopServer:
            background(tr("job_stop"), [this] { return control_->stop(); });
            break;
        default:
            break;
    }
    return true;
}

void Center::apply(const Action& a) {
    if (apply_local_server(a)) return;
    switch (a.kind) {
        case ActionKind::None:
            break;
        case ActionKind::Quit:
            do_quit(false, a.arg);
            break;
        case ActionKind::QuitAndStop:
            do_quit(true, a.arg);
            break;
        case ActionKind::Download:
            do_download(a.arg);
            break;
        case ActionKind::FetchPolicy:
            do_fetch_policy(a.arg);
            break;
        case ActionKind::AcceptPolicy:
            do_accept_policy(a.arg);
            break;
        case ActionKind::DownloadRecommended:
            if (!ui_.offer.cards.empty()) do_download(ui_.offer.cards.front().id);
            break;
        case ActionKind::Remove:
            background(tr("job_remove"), [this, id = a.arg] { return control_->remove(id); });
            break;
        default:
            apply_page(a);
            break;
    }
}

void Center::apply_page(const Action& a) {
    switch (a.kind) {
        case ActionKind::ToggleLog:
            show_log_ = !show_log_;
            break;
        case ActionKind::UpdateKey:
            do_update_key(a.arg);
            break;
        case ActionKind::SaveConfig:
            do_save();
            break;
        case ActionKind::ApplyRecommendation:
            do_recommendation();
            break;
        case ActionKind::LaunchAgent:
            do_launch_agent();
            break;
        case ActionKind::RunInstaller:
            exec_.argv = {env_.launcher(), "setup"};
            request_quit();
            break;
        case ActionKind::ProjectChanged:
            do_project_changed();
            break;
        default:
            break;
    }
}

#ifdef _WIN32
namespace {

std::string resolve_handoff_exe_win32(const std::string& prog) {
    if (prog.empty()) return {};
    std::error_code ec;
    if (prog.find_first_of("/\\:") != std::string::npos) {
        const fs::path abs = fs::absolute(prog, ec);
        return !ec && fs::is_regular_file(abs, ec) ? abs.string() : std::string();
    }
    const std::optional<std::string> found = install::which(prog);
    return found && fs::is_regular_file(*found, ec) ? *found : std::string();
}

int exec_handoff_win32(std::vector<std::string>& argv_in, const std::vector<std::pair<std::string, std::string>>& env,
                       const std::string& chdir_to) {
    if (argv_in.empty()) return 127;
    const std::string app = resolve_handoff_exe_win32(argv_in[0]);
    if (app.empty()) return 127;
    for (const auto& [k, v] : env) _putenv_s(k.c_str(), v.c_str());
    _putenv_s("NoDefaultCurrentDirectoryInExePath", "1");
    if (!chdir_to.empty() && _chdir(chdir_to.c_str()) != 0) return 1;
    std::string cmd = install::join_win_cmdline(argv_in);
    STARTUPINFOA si{};
    si.cb = sizeof si;
    PROCESS_INFORMATION pi{};
    if (!CreateProcessA(app.c_str(), cmd.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi)) return 127;
    SetConsoleCtrlHandler(nullptr, TRUE);
    WaitForSingleObject(pi.hProcess, INFINITE);
    SetConsoleCtrlHandler(nullptr, FALSE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return static_cast<int>(code);
}

}  // namespace
#endif

int Center::run() {
    top::PollerConfig cfg{opts_.url, opts_.autostart, local_, &quit_, &show_log_, [this] { start_pending_ = true; }};
    // Send the local API key to loopback targets or when TONA_API_KEY_FILE was set explicitly for a remote URL.
    cfg.api_key = load_api_key_for_url(env_, opts_.url);
    std::thread poller([&] { top::poll_status(sh_, cfg); });
    slow_ = std::thread([this] { refresh_slow(); });
    top::term_setup();
    while (!quit_) {
        tick();
        draw();
        if (updater_) updater_->tick();
        if (start_pending_.exchange(false)) do_start(false);  // set by the poller when --start found no server
        read_keys();
    }
    top::term_restore();
    request_quit();
    poller.join();
    stop_threads();
    if (stop_on_exit_) {
        std::puts(tr("job_stop").c_str());
        if (const std::string err = control_->stop(); !err.empty()) std::fprintf(stderr, "%s\n", err.c_str());
    }
    if (!exec_.argv.empty()) {
#ifdef _WIN32
        return exec_handoff_win32(exec_.argv, exec_.env, exec_.chdir);
#else
        for (const auto& [k, v] : exec_.env) ::setenv(k.c_str(), v.c_str(), 1);
        if (!exec_.chdir.empty() && ::chdir(exec_.chdir.c_str()) != 0) return 1;
        std::vector<char*> argv(exec_.argv.size());
        std::transform(exec_.argv.begin(), exec_.argv.end(), argv.begin(), [](std::string& a) { return a.data(); });
        argv.push_back(nullptr);
        ::execvp(argv[0], argv.data());
        std::perror(exec_.argv[0].c_str());
        return 127;
#endif
    }
    return 0;
}

}  // namespace tona::client
