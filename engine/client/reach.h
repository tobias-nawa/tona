// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What a request to the local server tells: nothing listens, a listener accepts and does not answer in time, or it
// answered. Only the first may be called "not running": a server that computes on every core or loads a model keeps
// the connection and answers late.
#pragma once

#include <string>

#include "base/io/httplib_include.h"

namespace tona::client {

// How long a server that accepts connections and does not answer is waited for, by purpose. A command people run to
// look (tona status) does not make them wait; a launcher that needs the server waits for it, because starting a second
// one beside a busy one would fill the graphics memory.
constexpr int kStatusBusyWaitS = 10;
constexpr int kLauncherBusyWaitS = 30;
constexpr int kBusyWindowS = 5;  // one request of such a wait

enum class Reach {
    Absent,    // connection refused (at once on Linux and macOS, after the connect timeout on Windows loopback)
    Silent,    // the connection was accepted and no answer came within the read timeout
    Failed,    // another transport error (the text is in httplib::to_string)
    Answered,  // an HTTP answer, whatever its status
};

inline Reach reach_of(const httplib::Result& res) {
    if (res) return Reach::Answered;
    switch (res.error()) {
        case httplib::Error::Connection:
        case httplib::Error::ConnectionTimeout:
            return Reach::Absent;
        case httplib::Error::Read:
            return Reach::Silent;
        default:
            return Reach::Failed;
    }
}

// The error line of a request that got no answer. Only a refused connection says to start the server; one that was
// accepted and then not answered is a busy server, which a start would not help (and a second one must not be started).
inline std::string no_answer_text(const httplib::Result& res, const std::string& url, int read_s) {
    if (reach_of(res) == Reach::Silent)
        return "the server at " + url + " accepts connections but did not answer in " + std::to_string(read_s) +
               " s: it is busy or loading, not stopped; try again later (tona status)";
    return "server not reachable at " + url + " (" + httplib::to_string(res.error()) + "); run `tona start`";
}

}  // namespace tona::client
