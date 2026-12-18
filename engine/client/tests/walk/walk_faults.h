// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Faults for the screen walker of `tona`, injected the way they happen: a fake HTTP server answers /status (and the
// release address of the updater) on a free loopback port, and the real poller and the real updater read it. The
// screens then show what a person sees when the server is down, slow, answers 500 or garbage, or the release page is
// gone. The ports 8662, 8667 and 8080 are never used.
#pragma once

#include <string>

#include "client/views/ui.h"

namespace tona::walk {

enum class Fault {
    None,       // answers a /status document
    Down,       // nothing listens
    Slow,       // answers after the read timeout of the client
    Http500,    // internal server error
    BadJson,    // 200 with text that is not JSON
    NotObject,  // 200 with JSON that is not an object
    TooBig,     // 200 with more than the client reads
};

const char* name_of(Fault f);

// Polls a fake server in the given state with the real poller and puts the result into `ui` (server, error text)
void poll_fault(client::UiState& ui, Fault fault, const std::string& status_doc);

// Runs the real updater against a fake release address that answers `http_status` (404: no release page) and puts
// what the Start page shows into `ui.update`
void check_update_fault(client::UiState& ui, int http_status);

}  // namespace tona::walk
