// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What a request to the local server tells: nothing listens, a listener accepts and does not answer in time, or it
// answered. Only the first may be called "not running": a server that computes on every core or loads a model keeps
// the connection and answers late.
#pragma once

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include "base/io/httplib_include.h"
#ifdef _WIN32
#include <windows.h>
#endif
#ifdef __APPLE__
#include <arpa/inet.h>
#include <libproc.h>
#include <sys/proc_info.h>
#endif
#ifdef _WIN32
#include <iphlpapi.h>
#include <mstcpip.h>
#pragma comment(lib, "iphlpapi.lib")
#endif

namespace tona::client {

// How long a server that accepts connections and does not answer is waited for, by purpose. A command people run to
// look (tona status) does not make them wait; a launcher that needs the server waits for it, because starting a second
// one beside a busy one would fill the graphics memory.
constexpr int kBusyWindowS = 5;  // one request of such a wait
constexpr int kStatusBusyWaitS = 2 * kBusyWindowS;
constexpr int kLauncherBusyWaitS = 6 * kBusyWindowS;

// Connect limit for the local server: a refusal arrives at once, so a connect that is still pending after this is a
// listener with a full accept queue. Windows retries the SYN to a closed loopback port and reports the refusal only
// after 2.1 s (4.1 s for "localhost", which tries ::1 first; measured on Windows 11); fast_refusal() below asks for no
// SYN retransmission, which makes the refusal immediate on a loopback address.
constexpr int kConnectTimeoutMs = 1000;
constexpr int kPollConnectTimeoutMs = 300;  // four polls a second: a short wait, a refusal is at once

// Call on a client of the local server (127.0.0.1) before its first request. SIO_TCP_INITIAL_RTO with
// TCP_INITIAL_RTO_NO_SYN_RETRANSMISSIONS (Windows, learn.microsoft.com/windows/win32/winsock/sio-tcp-initial-rto) must
// be set before the connection attempt; a Windows that does not know the code (WSAEOPNOTSUPP) keeps the slow refusal.
inline void fast_refusal([[maybe_unused]] httplib::Client& c) {
#ifdef _WIN32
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
// A TCP socket in LISTEN on the port in one of the processes this user may inspect (libproc, as lsof reads it); the
// server runs as the user who asks
inline bool macos_listener_on(int port) {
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
#endif

// True when a socket listens on this port of the local machine. Windows answers a connect to a listener whose accept
// queue is full with a refusal (measured: after 2 s, at once with fast_refusal), the same as a closed port, where Linux
// drops the SYN and the connect times out. macOS answers it with a reset or a refusal (measured on macOS 27: both,
// at once), which the HTTP client reports as the same connection error as a closed port. So a refusal there is only
// "not running" when no listener exists. Elsewhere a refusal is a refusal.
inline bool local_listener_exists([[maybe_unused]] int port) {
#ifdef __APPLE__
    return macos_listener_on(port);
#endif
#ifdef _WIN32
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
#endif
    return false;
}

// The port of "http://host:port"; 0 when there is none
inline int port_of_url(const std::string& url) {
    const size_t colon = url.rfind(':');
    if (colon == std::string::npos || !url.contains("//") || colon < url.find("//") + 2) return 0;
    int port = 0;
    const char* const digits = url.c_str() + colon + 1;
    return std::from_chars(digits, url.c_str() + url.size(), port).ec == std::errc() ? port : 0;
}

enum class Reach {
    Absent,    // connection refused
    Silent,    // accepted and not answered: no answer within the read timeout, or a full accept queue (connect timeout)
    Failed,    // another transport error (the text is in httplib::to_string)
    Answered,  // an HTTP answer, whatever its status
};

inline Reach reach_of(const httplib::Result& res) {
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

// reach_of() for a request to the local server on `port`: a refusal with a listener on the port is a busy server
inline Reach reach_of(const httplib::Result& res, int port) {
    const Reach r = reach_of(res);
#ifdef __APPLE__
    // macOS also resets the connection to a full accept queue after the connect; the client then fails writing the
    // request (measured on macOS 27: 5 of 12 test runs with 4 in parallel)
    const bool refused = r == Reach::Absent || (!res && res.error() == httplib::Error::Write);
#else
    const bool refused = r == Reach::Absent;
#endif
    return refused && port > 0 && local_listener_exists(port) ? Reach::Silent : r;
}

// The error line of a request that got no answer. Only a refused connection says to start the server; one that was
// accepted and then not answered is a busy server, which a start would not help (and a second one must not be started).
inline std::string no_answer_text(const httplib::Result& res, const std::string& url, int read_s) {
    if (reach_of(res, port_of_url(url)) == Reach::Silent)
        return "the server at " + url + " accepts connections but did not answer in " + std::to_string(read_s) +
               " s: it is busy or loading, not stopped; try again later (tona status)";
    return "server not reachable at " + url + " (" + httplib::to_string(res.error()) + "); run `tona start`";
}

}  // namespace tona::client
