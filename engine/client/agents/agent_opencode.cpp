// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/agents/agent.h"
#include "third_party/nlohmann/json.hpp"

namespace tona::client {

namespace {

using nlohmann::json;

json opencode_model_entry(const std::string& name, int64_t n_ctx, bool vision) {
    json model = {{"name", name},
                  {"tool_call", true},
                  {"reasoning", true},
                  {"interleaved", {{"field", "reasoning_content"}}},
                  {"limit", {{"context", n_ctx}, {"output", 8192}}}};
    if (vision) {  // without it OpenCode does not offer image attachments for the model
        model["attachment"] = true;
        model["modalities"] = {{"input", json::array({"text", "image"})}, {"output", json::array({"text"})}};
    }
    return model;
}

// The provider as inline config; OpenCode merges it last, over the user's own config. The key and the project header
// come from the environment of the agent, so neither stands in the config text.
json opencode_config(const AgentContext& c) {
    // A long prefill sends no chunk for minutes and OpenCode aborts after 5 minutes by default: timeouts off
    const json options = {{"baseURL", "http://127.0.0.1:" + std::to_string(c.port) + "/v1"},
                          {"apiKey", "{env:TONA_API_KEY}"},
                          {"headers",
                           {{"X-Tona-Project", "{env:TONA_PROJECT}"},
                            {"X-Tona-Project-Key", "{env:TONA_PROJECT_KEY}"},
                            {"X-Tona-Project-Path", "{env:TONA_PROJECT_PATH}"}}},
                          {"timeout", false},
                          {"headerTimeout", false},
                          {"chunkTimeout", false}};
    json models = json::object();
    if (c.models.empty()) {
        models[c.model_id] = opencode_model_entry(c.model_name, c.n_ctx, c.vision);
    } else {
        for (const AgentModel& m : c.models)
            models[m.id] =
                opencode_model_entry(m.name.empty() ? m.id : m.name, m.n_ctx > 0 ? m.n_ctx : c.n_ctx, m.vision);
    }
    const json provider = {
        {"npm", "@ai-sdk/openai-compatible"}, {"name", "tona-server"}, {"options", options}, {"models", models}};
    return {{"$schema", "https://opencode.ai/config.json"},
            {"instructions", json::array({c.hint_file})},
            {"provider", {{"tona", provider}}},
            {"model", "tona/" + c.model_id},
            {"small_model", "tona/" + c.model_id},
            // The title request runs before the first answer and costs time (research/07-harnesses.md)
            {"agent", {{"title", {{"disable", true}}}}}};
}

}  // namespace

// OpenCode over Chat Completions
std::string opencode_command(const AgentContext& c, const std::vector<std::string>& user_args, AgentCommand& out) {
    out.program = "opencode";
    out.env.emplace_back("TONA_API_KEY", c.key);
    out.env.emplace_back("TONA_PROJECT", c.project);
    out.env.emplace_back("TONA_PROJECT_KEY", c.project_key);
    out.env.emplace_back("TONA_PROJECT_PATH", c.project_path);
    // The lean profile skips the scan of ~/.claude and ~/.agents for skills (about 4.2K tokens)
    if (c.settings.tools == "lean") {
        out.env.emplace_back("OPENCODE_DISABLE_EXTERNAL_SKILLS", "1");
        out.env.emplace_back("OPENCODE_DISABLE_CLAUDE_CODE_SKILLS", "1");
    }
    out.env.emplace_back("OPENCODE_CONFIG_CONTENT", opencode_config(c).dump());
    out.args = user_args;
    return {};
}

}  // namespace tona::client
