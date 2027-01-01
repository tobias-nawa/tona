// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <vector>

#include "client/reach_http.h"

#ifdef _WIN32
#include <windows.h>

// Keep <windows.h> above these headers so clang-format does not reorder them
#include <iphlpapi.h>
#include <mstcpip.h>
#pragma comment(lib, "iphlpapi.lib")
#endif
#ifdef __APPLE__
#include <arpa/inet.h>
#include <libproc.h>
#include <sys/proc_info.h>
#endif

namespace tona::client {

void fast_refusal([[maybe_unused]] httplib::Client& c) {
#ifdef _WIN32
    // SIO_TCP_INITIAL_RTO with TCP_INITIAL_RTO_NO_SYN_RETRANSMISSIONS makes loopback refusal immediate on Windows 11.
    c.set_socket_options([](SOCKET sock) {
        TCP_INITIAL_RTO_PARAMETERS p{};
        p.Rtt = TCP_INITIAL_RTO_DEFAULT_RTT;
        p.MaxSynRetransmissions = TCP_INITIAL_RTO_NO_SYN_RETRANSMISSIONS;
        DWORD returned = 0;
        WSAIoctl(sock, SIO_TCP_INITIAL_RTO, &p, sizeof p, nullptr, 0, &returned, nullptr, nullptr);
    });
#endif
}

#ifdef __APPLE__
namespace {

// A TCP socket in LISTEN on the port in one of the processes this user may inspect (libproc, as lsof reads it).
bool macos_listener_on(int port) {
    std::vector<pid_t> pids(static_cast<size_t>(std::max(proc_listallpids(nullptr, 0), 0)) + 64);
    const int n = proc_listallpids(pids.data(), static_cast<int>(pids.size() * sizeof(pid_t)));
    for (int i = 0; i < n; ++i) {
        const int bytes = proc_pidinfo(pids[i], PROC_PIDLISTFDS, 0, nullptr, 0);
        if (bytes <= 0) continue;
        std::vector<proc_fdinfo> fds(static_cast<size_t>(bytes) / sizeof(proc_fdinfo) + 16);
        const int got =
            proc_pidinfo(pids[i], PROC_PIDLISTFDS, 0, fds.data(), static_cast<int>(fds.size() * sizeof(proc_fdinfo)));
        for (int k = 0; k < got / static_cast<int>(sizeof(proc_fdinfo)); ++k) {
            socket_fdinfo si{};
            if (fds[k].proc_fdtype != PROX_FDTYPE_SOCKET ||
                proc_pidfdinfo(pids[i], fds[k].proc_fd, PROC_PIDFDSOCKETINFO, &si, sizeof si) != sizeof si ||
                si.psi.soi_kind != SOCKINFO_TCP)
                continue;
            const tcp_sockinfo& t = si.psi.soi_proto.pri_tcp;
            if (t.tcpsi_state == TSI_S_LISTEN && ntohs(static_cast<uint16_t>(t.tcpsi_ini.insi_lport)) == port)
                return true;
        }
    }
    return false;
}

}  // namespace
#endif

bool local_listener_exists([[maybe_unused]] int port) {
#ifdef __APPLE__
    return macos_listener_on(port);
#elif defined(_WIN32)
    ULONG size = 0;
    GetExtendedTcpTable(nullptr, &size, FALSE, AF_INET, TCP_TABLE_OWNER_PID_LISTENER, 0);
    std::vector<char> buf(size + 4096);  // the table can grow between the two calls
    size = static_cast<ULONG>(buf.size());
    if (GetExtendedTcpTable(buf.data(), &size, FALSE, AF_INET, TCP_TABLE_OWNER_PID_LISTENER, 0) != NO_ERROR)
        return false;
    const auto* table = reinterpret_cast<const MIB_TCPTABLE_OWNER_PID*>(buf.data());
    const DWORD want = htons(static_cast<u_short>(port));
    for (DWORD i = 0; i < table->dwNumEntries; ++i) {
        const MIB_TCPROW_OWNER_PID& row = table->table[i];
        const bool loopback = row.dwLocalAddr == 0 || row.dwLocalAddr == htonl(INADDR_LOOPBACK);
        if (loopback && (row.dwLocalPort & 0xFFFF) == want) return true;
    }
    return false;
#else
    return false;
#endif
}

int port_of_url(const std::string& url) {
    const size_t colon = url.rfind(':');
    if (colon == std::string::npos || !url.contains("//") || colon < url.find("//") + 2) return 0;
    int port = 0;
    const char* const digits = url.c_str() + colon + 1;
    return std::from_chars(digits, url.c_str() + url.size(), port).ec == std::errc() ? port : 0;
}

Reach reach_of(const httplib::Result& res) {
    if (res) return Reach::Answered;
    switch (res.error()) {
        case httplib::Error::Connection:
            return Reach::Absent;
        case httplib::Error::ConnectionTimeout:
        case httplib::Error::Read:
            return Reach::Silent;
        default:
            return Reach::Failed;
    }
}

Reach reach_of(const httplib::Result& res, int port) {
    const Reach r = reach_of(res);
#ifdef __APPLE__
    // macOS also resets the connection to a full accept queue after the connect; the client then fails writing the
    // request (measured on macOS 27: 5 of 12 test runs with 4 in parallel).
    const bool refused = r == Reach::Absent || (!res && res.error() == httplib::Error::Write);
#else
    const bool refused = r == Reach::Absent;
#endif
    return refused && port > 0 && local_listener_exists(port) ? Reach::Silent : r;
}

std::string no_answer_text(const httplib::Result& res, const std::string& url, int read_s) {
    if (reach_of(res, port_of_url(url)) == Reach::Silent)
        return "the server at " + url + " accepts connections but did not answer in " + std::to_string(read_s) +
               " s: it is busy or loading, not stopped; try again later (tona status)";
    return "server not reachable at " + url + " (" + httplib::to_string(res.error()) + "); run `tona start`";
}

}  // namespace tona::client
