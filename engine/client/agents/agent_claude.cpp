// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <string>
#include <vector>

#include "client/agents/agent.h"
#include "third_party/nlohmann/json.hpp"

namespace tona::client {

namespace {

// Six tools without MCP: about 4.8K instead of about 20K tokens up front (research/07-harnesses.md)
constexpr const char* kLeanTools = "Bash,Read,Edit,Write,Glob,Grep";

// From a context of 128K on Claude Code compacts at TONA_COMPACT; below it the window would exceed the context
constexpr int64_t kCompactMinContext = 131072;

// "128k" or "200000" as tokens; 0 when the text is not a size. The k and m suffixes are decimal.
int64_t window_tokens(const std::string& text) {
    if (text.empty() || text.size() > 12) return 0;
    int64_t n = 0;
    size_t i = 0;
    for (; i < text.size() && text[i] >= '0' && text[i] <= '9'; i++) n = n * 10 + (text[i] - '0');
    const std::string rest = text.substr(i);
    if (i == 0 || (!rest.empty() && rest != "k" && rest != "K" && rest != "m" && rest != "M")) return 0;
    return rest.empty() ? n : n * (rest[0] == 'k' || rest[0] == 'K' ? 1000 : 1000000);
}

// Active model first, followed by all other installed chat models (deduplicated, excluding side models).
std::vector<std::string> available_chat_models(const AgentContext& c) {
    std::vector<std::string> ids;
    const auto push = [&](const std::string& id) {
        if (!is_chat_model_id(id)) return;
        if (std::find(ids.begin(), ids.end(), id) == ids.end()) ids.push_back(id);
    };
    push(c.model_id);
    for (const AgentModel& m : c.models)
        if (m.active) push(m.id);
    for (const AgentModel& m : c.models) push(m.id);
    return ids;
}

}  // namespace

// Claude Code over the Anthropic API. Everything the agent has (tools, MCP servers, skills) stays; only the title and
// suggestion side requests and the terminal title are off, because every extra request costs the one local server.
std::string claude_command(const AgentContext& c, const std::vector<std::string>& user_args, AgentCommand& out) {
    const AgentSettings& s = c.settings;
    out.program = "claude";
    auto set = [&out](const char* k, const std::string& v) { out.env.emplace_back(k, v); };
    if (c.n_ctx >= kCompactMinContext) set("CLAUDE_CODE_AUTO_COMPACT_WINDOW", s.compact);
    set("ANTHROPIC_BASE_URL", "http://127.0.0.1:" + std::to_string(c.port));
    set("ANTHROPIC_AUTH_TOKEN", c.key);
    set("ANTHROPIC_MODEL", c.model_id);
    // Map every tier and register the local id as a custom option so subagents and /model stay on the local server;
    // the id stays non-claude-* so CLAUDE_CODE_MAX_CONTEXT_TOKENS applies (research/07-harnesses.md).
    set("ANTHROPIC_DEFAULT_HAIKU_MODEL", c.model_id);
    set("ANTHROPIC_DEFAULT_SONNET_MODEL", c.model_id);
    set("ANTHROPIC_DEFAULT_OPUS_MODEL", c.model_id);
    set("ANTHROPIC_CUSTOM_MODEL_OPTION", c.model_id);
    if (!c.model_name.empty()) set("ANTHROPIC_CUSTOM_MODEL_OPTION_NAME", c.model_name);
    set("CLAUDE_CODE_MAX_CONTEXT_TOKENS", std::to_string(c.n_ctx));
    set("CLAUDE_CODE_MAX_OUTPUT_TOKENS", "8192");
    set("CLAUDE_STREAM_IDLE_TIMEOUT_MS", "1800000");  // a long prefill sends nothing for minutes
    set("CLAUDE_CODE_ATTRIBUTION_HEADER", "0");
    set("CLAUDE_CODE_DISABLE_TERMINAL_TITLE", "1");
    set("CLAUDE_CODE_ENABLE_PROMPT_SUGGESTION", "false");
    set("CLAUDE_CODE_ENABLE_AWAY_SUMMARY", "0");
    set("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1");
    set("CLAUDE_CODE_GATEWAY_HINT_HEADERS", "1");
    // The server learns where this client compacts by itself (Lookback keeps its own limit below it)
    std::string headers = "X-Tona-Project: " + c.project;
    if (!c.project_key.empty())
        headers += "\nX-Tona-Project-Key: " + c.project_key + "\nX-Tona-Project-Path: " + c.project_path;
    if (c.n_ctx >= kCompactMinContext && window_tokens(s.compact) > 0)
        headers += "\nX-Tona-Compact: " + std::to_string(window_tokens(s.compact));
    set("ANTHROPIC_CUSTOM_HEADERS", headers);

    out.args = {"--permission-mode", s.mode, "--append-system-prompt", c.hint_text};
    if (!has_arg_with_prefix(user_args, "--settings")) {
        if (const std::vector<std::string> avail = available_chat_models(c); !avail.empty()) {
            const std::string body = nlohmann::json({{"availableModels", avail}}).dump();
            if (!c.state_dir.empty()) {
                const std::string file = c.state_dir + "/claude-settings.json";
                if (const std::string err = write_file_atomic(file, body + "\n"); !err.empty()) return err;
                out.args.insert(out.args.end(), {"--settings", file});
            } else {
                out.args.insert(out.args.end(), {"--settings", body});
            }
        }
    }
    // Thinking level medium unless the call names one: 21/23 in 8 min against high 20/23 in 38 min
    // (research/measurements/2026-10-26-effort.md); /effort switches it inside the session
    if (!has_arg_with_prefix(user_args, "--effort")) out.args.insert(out.args.end(), {"--effort", s.effort});
    if (!s.tools.empty())
        out.args.insert(out.args.end(), {"--strict-mcp-config", "--tools", s.tools == "lean" ? kLeanTools : s.tools});
    out.args.insert(out.args.end(), user_args.begin(), user_args.end());
    return {};
}

}  // namespace tona::client
