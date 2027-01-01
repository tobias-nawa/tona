// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// tona doctor --answers: five small questions to the model that is loaded, each with an answer that is right or wrong
// (a tool call with the right argument, JSON that follows a schema, a computed number, a fact from a pasted text, an
// instruction about the form). The verdict is a check of the answer, never a comparison with recorded tokens: tokens
// differ between cards and backends, a right answer does not. A wrong engine setting, a damaged chat template or a
// model that does not follow the format fails here while the files and the memory are fine.
#pragma once

#include <functional>
#include <string>
#include <vector>

#include "client/commands/doctor.h"
#include "third_party/nlohmann/json.hpp"

namespace tona::client {

// POST /v1/chat/completions with `request`, the body of the answer; throws std::runtime_error with the reason when the
// server does not answer or answers with an error (the message is shown)
using ChatCall = std::function<nlohmann::json(const nlohmann::json& request)>;

// The probes in order; each is greedy, thinking off, and ends by itself within a few dozen tokens
struct AnswerProbe {
    std::string name;
    nlohmann::json request;
    // "" when the answer is right, else what was wrong with it
    std::function<std::string(const nlohmann::json& response)> verdict;
};
std::vector<AnswerProbe> answer_probes();

// One Check per probe: detail has the seconds the answer took, fix says what was wrong. `seconds` reads a clock
// (tests pass a fixed one); `limit_s` turns a slower answer into a failed check.
std::vector<Check> run_answer_checks(const ChatCall& chat, const std::function<double()>& seconds, double limit_s);

// The call of a server at `base_url` (key empty: none), with `timeout_s` for the whole answer
ChatCall http_chat_call(const std::string& base_url, const std::string& api_key, double timeout_s);

}  // namespace tona::client
