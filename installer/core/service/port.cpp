// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/service/port.h"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <cerrno>
#include <string>

#include "base/io/httplib_include.h"
#include "base/json_safe.h"
#include "update/switch.h"

namespace tona::install {

namespace {

std::function<PortState(int)>& probe_override() {
    static std::function<PortState(int)> f;
    return f;
}

constexpr int kSearch = 50;
constexpr size_t kMaxProbeBodyBytes = size_t(2) << 20;  // 2 MiB cap on /health and /status probe bodies

bool is_tona_status_response(const std::string& body) {
    if (body.size() > kMaxProbeBodyBytes) return false;
    const auto j = tona::safe_json_parse(body);
    return j.is_object() && j.contains("ready") && j["ready"].is_boolean();
}

enum class Probe { Ours, Other, Silent, Absent };

// Other: something answered, but not as a Tona server. Silent: the connection was accepted and no answer came within
// the read timeout (httplib reports that as a read error). Absent: nothing listens.
Probe probe_tona_http(int port) {
    // The URL form: the (host, port) constructor of httplib trips a GCC array-bounds false positive with -Werror
    httplib::Client c("http://127.0.0.1:" + std::to_string(port));
    c.set_connection_timeout(0, 300000);
    c.set_read_timeout(1, 0);
    // Probe unauthenticated /health and loopback /status only; never send Authorization to an unverified listener.
    const auto h = c.Get("/health");
    if (!h) return h.error() == httplib::Error::Read ? Probe::Silent : Probe::Absent;
    if (h->body.size() <= kMaxProbeBodyBytes && tona::check_json_depth(h->body) &&
        update::is_tona_health_response(h->status, h->body))
        return Probe::Ours;
    if (h->status != 404 && h->status != 405) return Probe::Other;
    const auto r = c.Get("/status");
    return r && r->status == 200 && is_tona_status_response(r->body) ? Probe::Ours : Probe::Other;
}

#ifndef _WIN32
// True when something accepts a connection on 127.0.0.1:port. A refusal (nothing listens) is false; a connect that
// neither succeeds nor is refused within the timeout (full backlog, filter) counts as a listener.
bool listener_accepts(int port) {
#ifdef SOCK_CLOEXEC
    const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
#else  // macOS has no SOCK_CLOEXEC; the flag follows at once (an agent launched in between keeps the socket)
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd >= 0) ::fcntl(fd, F_SETFD, FD_CLOEXEC);
#endif
    if (fd < 0) return false;  // cannot tell: do not claim a conflict
    ::fcntl(fd, F_SETFL, ::fcntl(fd, F_GETFL) | O_NONBLOCK);
    sockaddr_in addr{};
    addr.sin_family = AF_INET, addr.sin_port = htons(static_cast<uint16_t>(port));
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    bool accepts = false;
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) == 0) {
        accepts = true;
    } else if (errno == EINPROGRESS) {
        pollfd p{fd, POLLOUT, 0};
        int err = 0;
        socklen_t len = sizeof err;
        const int ready = ::poll(&p, 1, 300);
        accepts = ready == 0 || (ready > 0 && ::getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len) == 0 && err == 0);
    }
    ::close(fd);
    return accepts;
}
#endif

}  // namespace

void set_port_probe(std::function<PortState(int)> probe) { probe_override() = std::move(probe); }

PortState probe_port(int port) {
    if (probe_override()) return probe_override()(port);
    const Probe probe = probe_tona_http(port);
    if (probe == Probe::Ours) return PortState::Ours;
    if (probe == Probe::Silent) return PortState::Silent;
    if (probe == Probe::Other) return PortState::Busy;
    // A bind test calls the closed connections of a server that just stopped (TIME_WAIT) "another program". With
    // SO_REUSEADDR the bind would pass them, but on macOS and the BSDs that flag also lets a bind to 127.0.0.1 succeed
    // beside a listener on all addresses, a real conflict. A connect answers the question itself on both: a listener
    // accepts, a port without one refuses at once. Windows keeps the bind test: SO_REUSEADDR lets a bind succeed over
    // a live listener there, and the false "busy" has not been seen on it.
#if defined(_WIN32)
    const SOCKET fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd == INVALID_SOCKET) return PortState::Free;  // cannot tell: do not claim a conflict
    sockaddr_in addr{};
    addr.sin_family = AF_INET, addr.sin_port = htons(static_cast<uint16_t>(port));
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    const bool bound = ::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) == 0;
    ::closesocket(fd);
    return bound ? PortState::Free : PortState::Busy;
#else
    return listener_accepts(port) ? PortState::Busy : PortState::Free;
#endif
}

PortState probe_port(int port, const std::string& /*api_key*/) { return probe_port(port); }

int next_free_port(int from) {
    for (int p = from; p < from + kSearch && p <= 65535; p++)
        if (const PortState s = probe_port(p); s == PortState::Free || s == PortState::Ours) return p;
    return from;
}

}  // namespace tona::install
