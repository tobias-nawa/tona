// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/routes/http_util.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>

#include <csignal>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <ctime>
#include <format>
#include <fstream>
#include <mutex>
#include <random>
#include <utility>

#include "base/env.h"
#include "base/io/httplib_include.h"
#include "base/stop_event.h"

namespace tona::server {

namespace {
std::mutex g_identity_mu;
// Function-local: built on first use, so a failed allocation is an exception in a caller instead of a crash at startup
ModelIdentity& identity() {
    static ModelIdentity id{kDefaultModelId, kDefaultModelDisplayName};
    return id;
}
}  // namespace

namespace {
bool is_alnum(char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }

// Lowercase letters, digits and dots; every other run of characters becomes one '-', none at either end
std::string slug_of(const std::string& name) {
    std::string id;
    for (const char c : name) {
        if (is_alnum(c) || c == '.') {
            id += static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
        } else if (!id.empty() && id.back() != '-') {
            id += '-';
        }
    }
    while (!id.empty() && id.back() == '-') id.pop_back();
    return id;
}
}  // namespace

ModelIdentity identity_of(const std::string& gguf_name_raw) {
    const std::string gguf_name = sanitize_utf8(gguf_name_raw);
    if (gguf_name == kCoderGgufName) return {kModelName, "Qwen3.8 Flash Next Coder (local)"};
    const std::string id = slug_of(gguf_name);
    if (id.empty()) return {kDefaultModelId, kDefaultModelDisplayName};
    return {id, gguf_name + " (local)"};
}

void set_model_identity(ModelIdentity id) {
    std::lock_guard lk(g_identity_mu);
    identity() = std::move(id);
}

std::string model_id() {
    std::lock_guard lk(g_identity_mu);
    return identity().id;
}

std::string model_display_name() {
    std::lock_guard lk(g_identity_mu);
    return identity().display_name;
}

std::string rand_id(const char* prefix) {
    static std::mt19937_64 rng(std::random_device{}());
    static std::mutex mu;
    std::lock_guard lk(mu);
    return std::format("{}{:016x}{:08x}", prefix, rng(), (uint32_t)rng());
}

std::string hms() {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    char b[16];
    std::strftime(b, sizeof b, "%H:%M:%S", &tm);
    return b;
}

void log_refused(const Job& j, size_t prompt_tokens, int64_t max_ctx) {
    fprintf(stderr, "%s %s\n", hms().c_str(), refused_row(j, prompt_tokens, max_ctx).c_str());
}

std::function<bool()> client_alive(const httplib::Request& req) {
    return [closed = req.is_connection_closed] { return !closed(); };
}

void log_stopped(const Job& j, size_t done) { fprintf(stderr, "%s %s\n", hms().c_str(), stopped_row(j, done).c_str()); }

void dump_request(const httplib::Request& req) {
    const char* dd = tona::env::text("TONA_DUMP_DIR");
    if (!dd || !*dd) return;
    static std::atomic<int> nreq{0};
    std::string stamp = hms();
    std::replace(stamp.begin(), stamp.end(), ':', '-');  // Windows forbids ':' in filenames
    std::ofstream(std::format("{}/{}-{:04d}.json", dd, stamp, nreq++), std::ios::binary) << req.body;
}

std::string sse(const std::string& event, const json& data) {
    return (event.empty() ? "" : "event: " + event + "\n") +
           "data: " + data.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
}

json anthropic_error(const std::string& type, const std::string& msg) {
    return {{"type", "error"}, {"error", {{"type", type}, {"message", msg}}}};
}

namespace {

struct ParkedWatch {
    int64_t ping_ms = 5000;
    std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
    bool was_parked = false;

    bool tick(bool parked, const std::function<bool()>& on_parked, std::chrono::steady_clock::time_point now) {
        if (!parked || !on_parked) {
            was_parked = false;
            return true;
        }
        if (was_parked && now - last < std::chrono::milliseconds(ping_ms)) return true;
        was_parked = true;
        last = now;
        return on_parked();
    }
};

}  // namespace

void drain(Job& j, const std::function<bool(const std::string&)>& on_piece, const std::function<bool()>& alive,
           const std::function<bool()>& on_parked) {
    const int64_t ping_ms = std::max<int64_t>(10, tona::env::integer("TONA_PARKED_PING_MS", 5000));
    const auto wait_ms = std::min(kAliveCheckInterval, std::chrono::milliseconds(ping_ms));
    auto last = std::chrono::steady_clock::now();
    ParkedWatch pw{ping_ms, last, false};
    while (true) {
        std::string s;
        bool fin;
        {
            std::unique_lock lk(j.mu);
            j.cv.wait_for(lk, wait_ms, [&] { return j.done || !j.pieces.empty(); });
            if (!j.pieces.empty()) {
                s = std::move(j.pieces.front());
                j.pieces.pop_front();
            }
            fin = j.done && j.pieces.empty();
        }
        if (!s.empty() && !on_piece(s)) {
            j.cancel = true;
            return;
        }
        if (fin && s.empty()) return;
        const auto now = std::chrono::steady_clock::now();
        if (!pw.tick(j.live_state.load() == 3, on_parked, now)) {
            j.cancel = true;
            return;
        }
        if (!fin && now - last >= kAliveCheckInterval) {
            last = now;
            if (!alive()) {
                j.cancel = true;
                return;
            }
        }
    }
}

bool wait_started(Job& j, const std::function<bool()>& ping, const std::function<bool()>& alive,
                  std::chrono::milliseconds check, std::chrono::milliseconds ping_every) {
    std::unique_lock lk(j.mu);
    auto last_ping = std::chrono::steady_clock::now();
    while (!j.cv.wait_for(lk, check, [&] { return j.started; })) {
        lk.unlock();
        bool ok = !alive || alive();
        if (ok && std::chrono::steady_clock::now() - last_ping >= ping_every) {
            ok = ping();
            last_ping = std::chrono::steady_clock::now();
        }
        lk.lock();
        if (!ok) {
            j.cancel = true;
            return false;
        }
    }
    return true;
}

namespace {
#ifdef _WIN32
std::atomic<HANDLE> g_stop_event{nullptr};
std::atomic<bool> g_win_signaled{false};
std::atomic<bool> g_session_end{
    false};  // the stop comes with the end of the session: the system waits only a short time
std::atomic<std::function<void()>*> g_on_second{nullptr};

BOOL WINAPI on_win_ctrl(DWORD ctrl_type) {
    const bool session =
        ctrl_type == CTRL_CLOSE_EVENT || ctrl_type == CTRL_LOGOFF_EVENT || ctrl_type == CTRL_SHUTDOWN_EVENT;
    if (session || ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT) {
        if (session) g_session_end.store(true, std::memory_order_release);
        if (g_win_signaled.exchange(true, std::memory_order_acq_rel)) {
            if (auto* f = g_on_second.load(std::memory_order_acquire); f && *f) (*f)();  // the second one
            return TRUE;
        }
        if (HANDLE ev = g_stop_event.load(std::memory_order_acquire)) SetEvent(ev);
        return TRUE;
    }
    return FALSE;
}

void win_watch(HANDLE event, HANDLE asked, const std::function<void()>* on_stop) {
    HANDLE handles[2] = {event, asked};
    const DWORD woke = WaitForMultipleObjects(asked ? 2 : 1, handles, FALSE, INFINITE);
    if (woke == WAIT_OBJECT_0 + 1) g_win_signaled.store(true, std::memory_order_release);
    if (asked) CloseHandle(asked);
    if (g_win_signaled.load(std::memory_order_acquire) && *on_stop) (*on_stop)();
}

// What the system says it waits for an application that does not answer the end of the session
double session_wait_s() {
    int ms = 0;
    return SystemParametersInfoW(SPI_GETWAITTOKILLTIMEOUT, 0, &ms, 0) && ms > 0 ? ms / 1000.0 : 0.0;
}
#else
std::atomic<int> g_sig_write_fd{-1};

// The first signal runs the stop; the watcher goes on reading, and a second one ends the stop at once
void posix_watch(int fd, const std::function<void()>* on_stop, const std::function<void()>* on_second) {
    bool first = true;
    for (char b = 0;;) {
        const ssize_t r = ::read(fd, &b, 1);
        if (r < 0 && errno == EINTR) continue;
        if (r != 1 || b != 'S') return;
        const std::function<void()>& f = first ? *on_stop : *on_second;
        if (f) f();
        first = false;
    }
}
struct sigaction g_prev_int{};
struct sigaction g_prev_term{};

void on_posix_signal(int) {
    const int fd = g_sig_write_fd.load(std::memory_order_relaxed);
    if (fd >= 0) {
        const char b = 'S';
        const ssize_t ignored = ::write(fd, &b, 1);
        (void)ignored;
    }
}
#endif
}  // namespace

double stop_budget_s() {
    const double normal = base::stop_save_budget_s();
#ifdef _WIN32
    const double wait = session_wait_s();
    if (g_session_end.load(std::memory_order_acquire) && wait > 0)
        return std::min(normal, wait * base::kSaveShareOfGrace);
#endif
    return normal;
}

SignalStopGuard::SignalStopGuard(std::function<void()> on_stop, std::function<void()> on_second)
    : on_stop_(std::move(on_stop)), on_second_(std::move(on_second)) {
#ifdef _WIN32
    g_win_signaled.store(false, std::memory_order_relaxed);
    g_on_second.store(&on_second_, std::memory_order_release);
    event_ = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!event_) return;
    g_stop_event.store(static_cast<HANDLE>(event_), std::memory_order_release);
    SetConsoleCtrlHandler(on_win_ctrl, TRUE);
    // The supervisor of `tona start --foreground` asks for a stop with a named event (base/stop_event.h): the server
    // has no console to send a console event to
    HANDLE asked = base::open_stop_event_from_env();
    watcher_ = std::thread(win_watch, static_cast<HANDLE>(event_), asked, &on_stop_);
#else
    if (::pipe(pipe_fd_) != 0) return;
    ::fcntl(pipe_fd_[1], F_SETFL, O_NONBLOCK);
    g_sig_write_fd.store(pipe_fd_[1], std::memory_order_release);
    struct sigaction sa{};
    sa.sa_handler = on_posix_signal;
    sigemptyset(&sa.sa_mask);
    ::sigaction(SIGINT, &sa, &g_prev_int);
    ::sigaction(SIGTERM, &sa, &g_prev_term);
    watcher_ = std::thread(posix_watch, pipe_fd_[0], &on_stop_, &on_second_);
#endif
}

SignalStopGuard::~SignalStopGuard() {
#ifdef _WIN32
    SetConsoleCtrlHandler(on_win_ctrl, FALSE);
    g_on_second.store(nullptr, std::memory_order_release);
    g_stop_event.store(nullptr, std::memory_order_release);
    if (event_) SetEvent(static_cast<HANDLE>(event_));
    if (watcher_.joinable()) watcher_.join();
    if (event_) CloseHandle(static_cast<HANDLE>(event_));
#else
    if (pipe_fd_[0] < 0) return;
    ::sigaction(SIGINT, &g_prev_int, nullptr);
    ::sigaction(SIGTERM, &g_prev_term, nullptr);
    g_sig_write_fd.store(-1, std::memory_order_release);
    const char q = 'Q';
    const ssize_t ignored = ::write(pipe_fd_[1], &q, 1);
    (void)ignored;
    if (watcher_.joinable()) watcher_.join();
    ::close(pipe_fd_[0]);
    ::close(pipe_fd_[1]);
#endif
}

}  // namespace tona::server
