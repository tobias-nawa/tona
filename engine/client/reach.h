// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What a request to the local server tells: nothing listens, a listener accepts and does not answer in time, or it
// answered. Only the first may be called "not running": a server that computes on every core or loads a model keeps
// the connection and answers late. For httplib helpers, include client/reach_http.h.
#pragma once

#include <string>

namespace tona::client {

// How long a server that accepts connections and does not answer is waited for, by purpose. A command people run to
// look (tona status) does not make them wait; a launcher that needs the server waits for it, because starting a second
// one beside a busy one would fill the graphics memory.
constexpr int kBusyWindowS = 5;  // one request of such a wait
constexpr int kStatusBusyWaitS = 2 * kBusyWindowS;
constexpr int kLauncherBusyWaitS = 6 * kBusyWindowS;

// Connect limit for the local server: a refusal arrives at once, so a connect that is still pending after this is a
// listener with a full accept queue.
constexpr int kConnectTimeoutMs = 1000;
constexpr int kPollConnectTimeoutMs = 300;  // four polls a second: a short wait, a refusal is at once

// True when a socket listens on this port of the local machine (Windows / macOS accept-queue disambiguation).
bool local_listener_exists(int port);

// The port of "http://host:port"; 0 when there is none
int port_of_url(const std::string& url);

enum class Reach {
    Absent,    // connection refused
    Silent,    // accepted and not answered: no answer within the read timeout, or a full accept queue (connect timeout)
    Failed,    // another transport error (the text is in httplib::to_string)
    Answered,  // an HTTP answer, whatever its status
};

}  // namespace tona::client
