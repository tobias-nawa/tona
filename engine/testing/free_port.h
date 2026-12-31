// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A loopback port that nothing listens on, for the tests that start a server on it later or call one that is down.
#pragma once

#include "base/io/httplib_include.h"

namespace tona::test {

// httplib's bind_to_any_port listens, and its destructor keeps the socket open. httplib sets SO_REUSEPORT, so a probe
// socket left open shares the port with the server started there later and the kernel gives it about half of the
// connections, which it never accepts. stop() closes the descriptor before the port is handed out.
inline int free_port() {
    httplib::Server probe;
    const int port = probe.bind_to_any_port("127.0.0.1");
    probe.stop();
    return port;
}

}  // namespace tona::test
