// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/port.h"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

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

bool probe_tona_http(int port) {
    // The URL form: the (host, port) constructor of httplib trips a GCC array-bounds false positive with -Werror
    httplib::Client c("http://127.0.0.1:" + std::to_string(port));
    c.set_connection_timeout(0, 300000);
    c.set_read_timeout(1, 0);
    // Probe unauthenticated /health and loopback /status only; never send Authorization to an unverified listener.
    const auto h = c.Get("/health");
    if (!h) return false;
    if (h->body.size() <= kMaxProbeBodyBytes && tona::check_json_depth(h->body) &&
        update::is_tona_health_response(h->status, h->body))
        return true;
    if (h->status != 404 && h->status != 405) return false;
    const auto r = c.Get("/status");
    return r && r->status == 200 && is_tona_status_response(r->body);
}

}  // namespace

void set_port_probe(std::function<PortState(int)> probe) { probe_override() = std::move(probe); }

PortState probe_port(int port) {
    if (probe_override()) return probe_override()(port);
    if (probe_tona_http(port)) return PortState::Ours;
#if defined(_WIN32)
    const SOCKET fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd == INVALID_SOCKET) return PortState::Free;  // cannot tell: do not claim a conflict
#elif defined(SOCK_CLOEXEC)
    const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return PortState::Free;  // cannot tell: do not claim a conflict
#else  // macOS has no SOCK_CLOEXEC; the flag follows at once (an agent launched in between keeps the socket)
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd >= 0) ::fcntl(fd, F_SETFD, FD_CLOEXEC);
    if (fd < 0) return PortState::Free;  // cannot tell: do not claim a conflict
#endif
    sockaddr_in addr{};
    addr.sin_family = AF_INET, addr.sin_port = htons(static_cast<uint16_t>(port));
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    const bool bound = ::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) == 0;
#ifdef _WIN32
    ::closesocket(fd);
#else
    ::close(fd);
#endif
    return bound ? PortState::Free : PortState::Busy;
}

PortState probe_port(int port, const std::string& /*api_key*/) { return probe_port(port); }

int next_free_port(int from) {
    for (int p = from; p < from + kSearch && p <= 65535; p++)
        if (probe_port(p) != PortState::Busy) return p;
    return from;
}

}  // namespace tona::install
