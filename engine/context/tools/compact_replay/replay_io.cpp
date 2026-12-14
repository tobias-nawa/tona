// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/tools/compact_replay/replay_io.h"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "base/io/httplib_include.h"

namespace tona::replay {

namespace {

json messages_for_api(const std::vector<Message>& msgs) {
    json arr = json::array();
    for (const auto& m : msgs) {
        std::string content = m.content;
        for (const auto& c : m.calls) {
            if (!content.empty()) content += '\n';
            content += json({{"tool", c.name}, {"args", c.args}}).dump();
        }
        const std::string role = (m.role == "tool") ? "user" : m.role;
        arr.push_back({{"role", role}, {"content", content}});
    }
    return arr;
}

std::string hex64(uint64_t v) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return buf;
}

}  // namespace

std::vector<Message> load_messages(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open messages file: " + path);
    const json arr = json::parse(in);
    std::vector<Message> out;
    out.reserve(arr.size());
    for (const auto& el : arr) {
        Message m;
        m.role = el.value("role", "user");
        m.content = el.value("content", "");
        m.call_id = el.value("call_id", el.value("tool_id", ""));
        if (el.contains("calls") && el["calls"].is_array()) {
            for (const auto& c : el["calls"]) {
                context::ToolCall tc;
                tc.name = c.value("name", "");
                tc.args = c.contains("args") ? c["args"] : json::object();
                m.calls.push_back(std::move(tc));
            }
        }
        out.push_back(std::move(m));
    }
    return out;
}

json to_json(const std::vector<Message>& msgs) {
    json arr = json::array();
    for (const auto& m : msgs) {
        json calls = json::array();
        for (const auto& c : m.calls) calls.push_back({{"name", c.name}, {"args", c.args}});
        arr.push_back({{"role", m.role}, {"content", m.content}, {"calls", calls}});
    }
    return arr;
}

context::TokenCounter estimator(double chars_per_token) {
    const double cpt = std::max(0.5, chars_per_token);
    return [cpt](const std::string& text) {
        return text.empty() ? size_t{0} : static_cast<size_t>(std::ceil(static_cast<double>(text.size()) / cpt));
    };
}

ModelClient::ModelClient(std::string host_port, std::string cache_dir, bool use_json_schema)
    : cache_dir_(std::move(cache_dir)), use_json_schema_(use_json_schema) {
    const size_t colon = host_port.rfind(':');
    if (colon == std::string::npos) {
        host_ = std::move(host_port);
    } else {
        host_ = host_port.substr(0, colon);
        port_ = std::stoi(host_port.substr(colon + 1));
    }
    if (!cache_dir_.empty()) std::filesystem::create_directories(cache_dir_);
}

std::string ModelClient::chat(const std::vector<Message>& msgs, int max_tokens, double& elapsed_s, const json& schema) {
    json body = {
        {"model", "tona"}, {"temperature", 0}, {"max_tokens", max_tokens}, {"messages", messages_for_api(msgs)}};
    if (use_json_schema_ && schema.is_object() && !schema.empty()) {
        body["response_format"] = {
            {"type", "json_schema"},
            {"json_schema", {{"name", "lookback_ledger_diff"}, {"strict", true}, {"schema", schema}}}};
    }
    const std::string payload = body.dump();
    std::string cache_path;
    if (!cache_dir_.empty()) {
        cache_path = cache_dir_ + "/" + hex64(context::hash64(payload)) + ".txt";
        if (std::filesystem::exists(cache_path)) {
            std::ifstream in(cache_path);
            if (in) {
                std::string cached((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                elapsed_s = 0.0;
                cache_hits_++;
                return cached;
            }
        }
    }

    httplib::Client cli(host_, port_);
    cli.set_read_timeout(1800, 0);
    const auto t0 = std::chrono::steady_clock::now();
    const auto res = cli.Post("/v1/chat/completions", payload, "application/json");
    elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!res || res->status != 200) {
        throw std::runtime_error("model request failed: HTTP " + std::to_string(res ? res->status : 0));
    }
    const json resp = json::parse(res->body);
    std::string content = resp["choices"][0]["message"].value("content", "");
    if (!cache_path.empty()) std::ofstream(cache_path) << content;
    return content;
}

}  // namespace tona::replay
