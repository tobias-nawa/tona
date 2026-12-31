// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// One call to /tona/v1/memory/* on the local server (#1642): used by `tona memory` and by the agent launcher. Plain
// HTTP on 127.0.0.1, the API key as a bearer token.
#pragma once

#include <string>

#include "third_party/nlohmann/json.hpp"

namespace tona::client {

struct MemoryAnswer {
    bool reached = false;  // false: no server answered
    int status = 0;
    nlohmann::json body;
    bool silent = false;  // true: listener accepted or full queue did not answer in time
};

MemoryAnswer memory_call(int port, const std::string& api_key, const std::string& method, const std::string& path,
                         const nlohmann::json& body = nlohmann::json(), int timeout_s = 3);

// %XX for every byte that is not a letter, a digit or one of "-._~/": a path travels in a header this way
std::string percent_encode(const std::string& text);

// Fields of an answer that may have another shape than expected: a missing or foreign-typed one gives the fallback
std::string text_field(const nlohmann::json& j, const char* key);
bool flag_field(const nlohmann::json& j, const char* key);
nlohmann::json array_field(const nlohmann::json& j, const char* key);

}  // namespace tona::client
