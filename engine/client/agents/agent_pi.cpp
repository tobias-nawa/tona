// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <filesystem>
#include <fstream>
#include <sstream>

#include "base/json_safe.h"
#include "client/agents/agent.h"
#include "third_party/nlohmann/json.hpp"

namespace tona::client {

namespace {

namespace fs = std::filesystem;
using nlohmann::json;

json pi_model_entry(const std::string& id, const std::string& name, bool reasoning, int64_t n_ctx) {
    return {{"id", id},
            {"name", name.empty() ? id : name},
            {"reasoning", reasoning},
            {"contextWindow", n_ctx},
            {"maxTokens", 16384},
            {"cost", {{"input", 0}, {"output", 0}, {"cacheRead", 0}, {"cacheWrite", 0}}}};
}

json pi_provider(const AgentContext& c) {
    json models = json::array();
    if (c.models.empty()) {
        models.push_back(pi_model_entry(c.model_id, c.model_name, true, c.n_ctx));
    } else {
        for (const AgentModel& m : c.models)
            models.push_back(pi_model_entry(m.id, m.name, m.reasoning, m.n_ctx > 0 ? m.n_ctx : c.n_ctx));
    }
    return {{"name", "tona-server"},
            {"baseUrl", "http://127.0.0.1:" + std::to_string(c.port)},
            {"api", "anthropic-messages"},
            {"apiKey", "$TONA_API_KEY"},
            {"headers",
             {{"X-Tona-Project", "$TONA_PROJECT"},
              {"X-Tona-Project-Key", "$TONA_PROJECT_KEY"},
              {"X-Tona-Project-Path", "$TONA_PROJECT_PATH"}}},
            {"models", models}};
}

// The models file as it is, or {} when it is missing or empty. False when it is unreadable or not a JSON object: pi's
// other providers must not be lost, so a file that cannot be read is left alone.
bool read_models(const std::string& path, json& doc) {
    std::error_code ec;
    const bool exists = fs::exists(path, ec);
    if (ec) return false;
    if (!exists) return doc = json::object(), true;
    std::ifstream f(path);
    if (!f) return false;
    std::stringstream ss;
    ss << f.rdbuf();
    if (f.bad()) return false;
    const std::string text = ss.str();
    if (text.find_first_not_of(" \t\r\n") == std::string::npos) return doc = json::object(), true;
    doc = tona::safe_json_parse(text);
    return doc.is_object() && (!doc.contains("providers") || doc["providers"].is_object());
}

}  // namespace

// pi over the Anthropic API. pi reads custom providers only from <agent-dir>/models.json, so tona keeps its own
// provider "tona" in there (written per call with every registered model, port and context from the running server);
// every other entry of the file stays as it is.
std::string pi_command(const AgentContext& c, const std::vector<std::string>& user_args, AgentCommand& out) {
    const std::string file = c.settings.pi_dir + "/models.json";
    json doc;
    if (!read_models(file, doc)) return "could not update " + file;
    doc["providers"]["tona"] = pi_provider(c);
    if (!write_file_atomic(file, doc.dump(2) + "\n").empty()) return "could not update " + file;
    out.program = "pi";
    out.env.emplace_back("TONA_API_KEY", c.key);
    out.env.emplace_back("TONA_PROJECT", c.project);
    out.env.emplace_back("TONA_PROJECT_KEY", c.project_key);
    out.env.emplace_back("TONA_PROJECT_PATH", c.project_path);
    out.args = {"--model", "tona/" + c.model_id, "--append-system-prompt", c.hint_text};
    if (!has_arg_with_prefix(user_args, "--thinking"))
        out.args.insert(out.args.end(), {"--thinking", c.settings.effort.empty() ? "medium" : c.settings.effort});
    out.args.insert(out.args.end(), user_args.begin(), user_args.end());
    return {};
}

}  // namespace tona::client
