// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// HTTP transport helpers built on client/reach.h and cpp-httplib (kept out of reach.h so headers do not pull httplib).
#pragma once

#include <string>

#include "base/io/httplib_include.h"
#include "client/reach.h"

namespace tona::client {

// Call on a client of the local server (127.0.0.1) before its first request (disables Windows SYN retransmission).
void fast_refusal(httplib::Client& c);

Reach reach_of(const httplib::Result& res);

// reach_of() for a request to the local server on `port`: a refusal with a listener on the port is a busy server
Reach reach_of(const httplib::Result& res, int port);

// The error line of a request that got no answer. Only a refused connection says to start the server; one that was
// accepted and then not answered is a busy server, which a start would not help.
std::string no_answer_text(const httplib::Result& res, const std::string& url, int read_s);

}  // namespace tona::client
