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

#include <cctype>
#include <string>

#include "base/env.h"
#include "base/io/httplib_include.h"
#include "core/config.h"
#include "core/sys.h"
#include "update/switch.h"

namespace tona::install {

namespace {

std::function<PortState(int)>& probe_override() {
    static std::function<PortState(int)> f;
    return f;
}

constexpr int kSearch = 50;

std::string load_default_api_key() {
    std::string file;
    if (const char* v = tona::env::text("TONA_API_KEY_FILE"); v && *v) {
        file = v;
    } else {
        const Values conf = read_values(config_dir() + "/tona.conf");
        const auto it = conf.find("TONA_API_KEY_FILE");
        const bool network = conf.contains("TONA_NETWORK") && conf.at("TONA_NETWORK") == "1";
        if (it != conf.end() && !it->second.empty() && (it->second != "none" || !network))
            file = it->second;
        else
            file = config_dir() + "/api-key";
    }
    if (file.empty() || file == "none") return {};
    std::string key = read_file(file);
    while (!key.empty() && std::isspace(static_cast<unsigned char>(key.back()))) key.pop_back();
    return key;
}

}  // namespace

void set_port_probe(std::function<PortState(int)> probe) { probe_override() = std::move(probe); }

PortState probe_port(int port, const std::string& api_key) {
    if (probe_override()) return probe_override()(port);
    // The URL form: the (host, port) constructor of httplib trips a GCC array-bounds false positive with -Werror
    httplib::Client c("http://127.0.0.1:" + std::to_string(port));
    c.set_connection_timeout(0, 300000);
    c.set_read_timeout(1, 0);
    httplib::Headers headers;
    if (!api_key.empty()) headers.emplace("Authorization", "Bearer " + api_key);
    if (auto r = c.Get("/status", headers)) {
        if (r->status == 200) return PortState::Ours;
        if (auto h = c.Get("/health", headers); h && update::is_tona_health_response(h->status, h->body))
            return PortState::Ours;
    }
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

PortState probe_port(int port) {
    if (probe_override()) return probe_override()(port);
    return probe_port(port, load_default_api_key());
}

int next_free_port(int from) {
    for (int p = from; p < from + kSearch && p <= 65535; p++)
        if (probe_port(p) != PortState::Busy) return p;
    return from;
}

}  // namespace tona::install
