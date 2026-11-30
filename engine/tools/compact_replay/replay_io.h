// Replay rig of the context module: message files and the model client (tools/compaction/README in the note
// research/79-engine-compaction.md). Not part of the server.
#pragma once

#include <chrono>
#include <string>
#include <vector>

#include "context/text.h"

namespace tona::replay {

using context::Message;
using server::json;

std::vector<Message> load_messages(const std::string& path);
json to_json(const Message& m);
json to_json(const std::vector<Message>& msgs);

// Chat completions of a running server (OpenAI format). The answer is the text of the first choice.
class ModelClient {
public:
    ModelClient(std::string host, int port) : host_(std::move(host)), port_(port) {}
    // Greedy; throws on a transport or HTTP error. seconds: wall time of the call (0 for a cache hit)
    std::string chat(const std::vector<Message>& msgs, int max_tokens, double& seconds) const;
    // Answers are greedy, so an identical request has an identical answer: with a directory they are kept as files
    // (one per request hash) and every variant and weight setting of a replay reuses them
    void set_cache(std::string dir) { cache_dir_ = std::move(dir); }
    std::string cache_path(const std::vector<Message>& msgs, int max_tokens) const;
    int cache_hits() const { return hits_; }

private:
    std::string host_;
    int port_;
    std::string cache_dir_;
    mutable int hits_ = 0;
};

// Estimated tokens of a text: characters / chars_per_token
context::TokenCounter estimator(double chars_per_token);

}  // namespace tona::replay
