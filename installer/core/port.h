// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Is a TCP port of this machine free for the server? The same check `tona doctor` makes: ask /status first (a Tona
// server of ours counts as free: a new setup over an existing installation keeps its port), then try to bind.
#pragma once

#include <functional>
#include <string>

namespace tona::install {

// Silent: something accepts connections on the port but gives no answer within a second. A Tona server computing on
// all cores or loading a model does that, so does a foreign program that never answers; only Free means nothing listens
enum class PortState { Free, Ours, Busy, Silent };

PortState probe_port(int port);
PortState probe_port(int port, const std::string& api_key);

// The first free port from `from` on (a port of our own server counts as free, a silent one does not); `from` itself if
// nothing up to 50 further is free
int next_free_port(int from);

// Something holds the port that is not our server: another program, or a listener that does not answer
inline bool port_taken(PortState s) { return s == PortState::Busy || s == PortState::Silent; }

// For tests: replaces the probe (an empty function restores the real one)
void set_port_probe(std::function<PortState(int)> probe);

}  // namespace tona::install
