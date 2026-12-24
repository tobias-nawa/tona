// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// POSIX: the server ends when the supervisor that started it ends, however it ended (kill -9, a crash). The supervisor
// (client/supervisor_run.cpp) keeps the write end of a pipe and the server inherits the read end, named in
// TONA_PARENT_PIPE. The pipe closes with the supervisor, so the read end reports end-of-file at once, also when the
// supervisor ended before the watch began. kqueue would not cover that case, and macOS has no parent-death signal.
// Windows needs none: the supervisor's job ends the server with it.
#pragma once

#ifndef _WIN32
#include <fcntl.h>
#include <poll.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>
#include <functional>
#include <string>
#include <thread>

namespace tona::base {

inline constexpr const char* kParentPipeEnv = "TONA_PARENT_PIPE";

// The descriptor named by TONA_PARENT_PIPE, -1 when the variable is unset or does not name an open descriptor above 2
inline int parent_pipe_from_env() {
    const char* v = std::getenv(kParentPipeEnv);
    if (!v || !*v || std::string(v).find_first_not_of("0123456789") != std::string::npos || std::string(v).size() > 6)
        return -1;
    const int fd = static_cast<int>(std::strtol(v, nullptr, 10));
    return fd > 2 && fcntl(fd, F_GETFD) != -1 ? fd : -1;
}

// Calls `on_gone` once from a thread when the other end of `fd` is closed; the destructor ends the thread without a
// call
class ParentWatch {
public:
    ParentWatch(int fd, std::function<void()> on_gone) : fd_(fd), on_gone_(std::move(on_gone)) {
        if (::pipe(wake_) != 0) return;
        thread_ = std::thread([this] { run(); });
    }
    ~ParentWatch() {
        if (!thread_.joinable()) return;
        const char b = 'x';
        const ssize_t ignored = ::write(wake_[1], &b, 1);
        (void)ignored;
        thread_.join();
        ::close(wake_[0]);
        ::close(wake_[1]);
    }
    ParentWatch(const ParentWatch&) = delete;
    ParentWatch& operator=(const ParentWatch&) = delete;

private:
    void run() {
        for (;;) {
            pollfd fds[2] = {{fd_, POLLIN, 0}, {wake_[0], POLLIN, 0}};
            if (::poll(fds, 2, -1) < 0) continue;
            if (fds[1].revents) return;
            if (!fds[0].revents) continue;
            char c;
            const ssize_t n = ::read(fd_, &c, 1);  // nothing is ever written: 0 is the end of the writer
            if (n == 0 || (n < 0 && errno != EINTR && errno != EAGAIN)) return on_gone_();
        }
    }
    int fd_;
    std::function<void()> on_gone_;
    int wake_[2] = {-1, -1};
    std::thread thread_;
};

}  // namespace tona::base
#endif
