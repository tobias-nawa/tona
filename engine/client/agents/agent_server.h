// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the agent launcher asks the running server: is it up, what models and context does it have, is it idle. Plain
// HTTP on 127.0.0.1 with short timeouts (a server that does not answer within a second counts as not running).
#pragma once

#include <cstdint>
#include <iosfwd>
#include <optional>
#include <string>
#include <vector>

#include "client/agents/agent.h"
#include "client/env.h"
#include "client/reach.h"

namespace tona::client {

// GET /status answered with a 2xx
bool server_answers(int port, const std::string& key = "");

// One /status request: Absent (nothing listens), Silent (accepted, no answer within `timeout_s`), Answered
Reach server_reach(int port, const std::string& key = "", int timeout_s = 1);

// Window of one request while a busy server is waited for
constexpr int kBusyWindowS = 5;

// For a server that accepts and does not answer: waits up to `max_s` seconds (saying so once on `out`). True when it
// answered meanwhile; false when it stayed silent or nothing listens.
bool wait_while_busy(int port, const std::string& key, int max_s, std::ostream& out);

// The launcher's check: true when the server answers (also after waiting up to 30 s for one that accepts and answers
// late), false with a "busy, not stopped" line on `err` when it stays silent, nullopt when nothing listens (start one)
std::optional<bool> server_up_or_busy(int port, const std::string& key, std::ostream& out, std::ostream& err);

// The engine state of /status: "idle", "prefill", "decode"; empty when no server answers
std::string server_engine_state(int port, const std::string& key = "");

// n_ctx of GET /health, 0 when it is not there
int64_t server_context_size(int port);

// All registered models reported by GET /v1/models (empty when the route is missing or unreachable)
std::vector<AgentModel> server_models(int port, const std::string& key);

// Id and display name of the active/loaded model from GET /v1/models (the key is sent in case the server asks for one);
// both stay as they are when the server does not answer
void server_model_names(int port, const std::string& key, std::string& id, std::string& name);

// True when GET /v1/models says the active model reads images and an encoder runs; false when it does not answer
bool server_reads_images(int port, const std::string& key);

// Waits until the model is loaded and shows the current phase on `out`. False after an error while loading, when the
// service failed, or after `wait_s` seconds without an answer; the reason is on `err`.
bool wait_until_ready(int port, int wait_s, std::ostream& out, std::ostream& err, const std::string& key = "");

}  // namespace tona::client
