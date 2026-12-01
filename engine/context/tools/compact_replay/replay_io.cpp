#include "context/tools/compact_replay/replay_io.h"

#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>

#include "base/io/httplib_include.h"

namespace tona::replay {

std::vector<Message> load_messages(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read " + path);
    const json j = json::parse(in);
    std::vector<Message> out;
    for (const auto& m : j) {
        Message x;
        x.role = m.value("role", ""), x.content = m.value("content", "");
        for (const auto& c : m.value("calls", json::array()))
            x.calls.push_back({c.value("id", ""), c.value("name", ""), c.value("args", json::object())});
        out.push_back(std::move(x));
    }
    return out;
}

json to_json(const Message& m) {
    json calls = json::array();
    for (const auto& c : m.calls) calls.push_back({{"id", c.id}, {"name", c.name}, {"args", c.args}});
    return {{"role", m.role}, {"content", m.content}, {"calls", calls}};
}

json to_json(const std::vector<Message>& msgs) {
    json a = json::array();
    for (const auto& m : msgs) a.push_back(to_json(m));
    return a;
}

std::string ModelClient::cache_path(const std::vector<Message>& msgs, int max_tokens) const {
    if (cache_dir_.empty()) return "";
    uint64_t h = context::hash64(std::to_string(max_tokens));
    for (const auto& m : msgs) h = context::hash64(m.role + "\n" + m.content, h);
    char name[32];
    std::snprintf(name, sizeof name, "/%016llx.txt", (unsigned long long)h);
    return cache_dir_ + name;
}

std::string ModelClient::chat(const std::vector<Message>& msgs, int max_tokens, double& seconds) const {
    const std::string cache = cache_path(msgs, max_tokens);
    if (!cache.empty()) {
        if (std::ifstream in(cache); in) {
            hits_++, seconds = 0;
            return {std::istreambuf_iterator<char>(in), {}};
        }
    }
    json body = {{"model", "tona"},
                 {"max_tokens", max_tokens},
                 {"temperature", 0},
                 {"stream", false},
                 {"messages", json::array()}};
    for (const auto& m : msgs) body["messages"].push_back({{"role", m.role}, {"content", m.content}});
    httplib::Client cli(host_, port_);
    cli.set_read_timeout(3600), cli.set_connection_timeout(30);
    const auto t0 = std::chrono::steady_clock::now();
    const auto res = cli.Post("/v1/chat/completions", body.dump(), "application/json");
    seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!res || res->status != 200)
        throw std::runtime_error("model call failed: " + (res ? std::to_string(res->status) : "no answer"));
    std::string answer = json::parse(res->body).at("choices").at(0).at("message").value("content", "");
    if (!cache.empty()) std::ofstream(cache) << answer;
    return answer;
}

context::TokenCounter estimator(double chars_per_token) {
    return [chars_per_token](const std::string& s) { return (size_t)((double)s.size() / chars_per_token) + 1; };
}

}  // namespace tona::replay
