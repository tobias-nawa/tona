// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Replay I/O and cached OpenAI-compatible HTTP client for tona-compact-replay (#74).
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "context/text.h"

namespace tona::replay {

using context::json;
using context::Message;

std::vector<Message> load_messages(const std::string& path);
json to_json(const std::vector<Message>& msgs);
context::TokenCounter estimator(double chars_per_token);

class ModelClient {
public:
    explicit ModelClient(std::string host_port, std::string cache_dir = "", bool use_json_schema = false);

    // Calls /v1/chat/completions with temperature=0 and optional response_format: json_schema.
    std::string chat(const std::vector<Message>& msgs, int max_tokens, double& elapsed_s, const json& schema = json());
    int cache_hits() const { return cache_hits_; }

private:
    std::string host_;
    int port_ = 80;
    std::string cache_dir_;
    bool use_json_schema_ = false;
    int cache_hits_ = 0;
};

}  // namespace tona::replay
