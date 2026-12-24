// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Anthropic /v1/messages request -> Request
#include "server/api.h"
#include "server/api_internal.h"

namespace tona::server {

namespace {

// Adds one content block to cur; tool results become their own "tool" messages
void add_block(Request& q, Message& cur, const json& b, bool& after_image) {
    const std::string t = b.value("type", "");
    if (t == "tool_result") {
        ImageSink sink{&q.images};
        std::string s = b.contains("content") ? text_of(b["content"], &sink) : "";
        if (b.value("is_error", false)) s = "Error: " + s;
        q.msgs.push_back({"tool", s, "", {}, b.value("tool_use_id", "")});
    } else if (t == "text") {
        // No line break after an image mark: the chat template joins an image and the text after it directly
        if (!cur.content.empty() && !after_image) cur.content += '\n';
        cur.content += escape_image_marks(b.value("text", ""));
        after_image = false;
    } else if (t == "thinking") {
        cur.reasoning += b.value("thinking", "");
    } else if (t == "tool_use") {
        cur.calls.push_back({b.value("id", ""), b.value("name", ""), b.value("input", json::object())});
    } else if (t == "image") {
        ImageSink sink{&q.images};
        cur.content += add_image(sink, b);
        after_image = true;
    } else if (t == "document") {
        cur.content += (cur.content.empty() ? "" : "\n") + std::string("[attachment omitted]");
        after_image = false;
    }
}

void add_blocks(Request& q, const std::string& role, const json& c) {
    Message cur{role, "", "", {}};
    bool after_image = false;
    for (const auto& b : c) add_block(q, cur, b, after_image);
    if ((!cur.content.empty() || !cur.reasoning.empty() || !cur.calls.empty() || role == "assistant") &&
        (!(role == "user" && cur.content.empty())))
        q.msgs.push_back(std::move(cur));
}

// Claude Code prepends a text block whose cch= value changes every request; left in, the prompt differs from the first
// token on and the prefix cache never hits. Only this exact header prefix is dropped.
bool is_billing_header(const json& b) {
    return b.is_object() && b.value("type", "") == "text" && b.contains("text") && b["text"].is_string() &&
           b["text"].get<std::string>().starts_with("x-anthropic-billing-header:");
}

void read_system(Request& q, const json& r) {
    if (!r.contains("system")) return;
    const json& sys = r["system"];
    if (!sys.is_array()) {
        q.msgs.push_back({"system", escape_image_marks(text_of(sys)), "", {}});
        return;
    }
    json kept = json::array();
    for (const auto& b : sys)
        if (!is_billing_header(b)) kept.push_back(b);
    if (kept.empty() && !sys.empty()) return;  // only the header: same as no system prompt
    q.msgs.push_back({"system", escape_image_marks(text_of(kept)), "", {}});
}

void read_messages(Request& q, const json& r) {
    read_system(q, r);
    for (const auto& m : r.at("messages")) {
        std::string role = m.at("role");
        validate_role(role);
        const json& c = m.at("content");
        // The template has no system messages in the middle of the history (Claude Code sends them)
        if (role == "system") {
            add_system_message(q.msgs, escape_image_marks(text_of(c)));
            continue;
        }
        if (c.is_string())
            q.msgs.push_back({role, escape_image_marks(c.get<std::string>()), "", {}});
        else
            add_blocks(q, role, c);
    }
    merge_users(q.msgs);
}

void read_tools(Request& q, const json& r) {
    if (!r.contains("tools") || r["tools"].is_null()) return;
    if (!r["tools"].is_array()) throw std::invalid_argument("tools: expected an array");
    for (const auto& t : r["tools"]) {
        if (!t.is_object()) throw std::invalid_argument("tools: expected each entry to be an object");
        if (!t.contains("input_schema")) continue;  // skip server tools (web_search ...) without a schema
        if (!t["input_schema"].is_object()) throw std::invalid_argument("tools[].input_schema: expected an object");
        if (t.contains("name") && !t["name"].is_string())
            throw std::invalid_argument("tools[].name: expected a string");
        if (t.contains("description") && !t["description"].is_string())
            throw std::invalid_argument("tools[].description: expected a string");
        q.tools.push_back({{"type", "function"},
                           {"function",
                            {{"name", t.value("name", "")},
                             {"description", t.value("description", "")},
                             {"parameters", t["input_schema"]}}}});
    }
}

void read_thinking(Request& q, const json& r, bool think_default) {
    q.thinking = think_default;
    if (r.contains("thinking") && r["thinking"].is_object()) {
        const std::string ty = r["thinking"].value("type", "");
        q.thinking = ty == "enabled" || ty == "adaptive";
        if (ty == "enabled" && r["thinking"].contains("budget_tokens")) {
            q.think_budget = std::max(1, opt(r["thinking"], "budget_tokens", 32000));
            q.effort = q.think_budget < 4000 ? "low" : q.think_budget < 16000 ? "medium" : "high";
        }
    }
    if (r.contains("output_config") && r["output_config"].contains("effort") &&
        r["output_config"]["effort"].is_string())
        q.effort = effort_level(r["output_config"]["effort"]);
}

}  // namespace

Request from_anthropic(const json& r, bool think_default) {
    Request q;
    reject_unsupported_fields(r, false);
    if (r.contains("model") && r["model"].is_string()) q.model = r["model"].get<std::string>();
    read_messages(q, r);
    read_tools(q, r);
    read_thinking(q, r, think_default);
    q.max_tokens = opt(r, "max_tokens", 4096);
    read_sampling(q, r);
    read_output_format(q, r);
    if (r.contains("stop_sequences")) add_stops(q, r["stop_sequences"], "stop_sequences");
    std::string choice = "auto", name;
    if (r.contains("tool_choice") && r["tool_choice"].is_object())
        choice = r["tool_choice"].value("type", "auto"), name = r["tool_choice"].value("name", "");
    finish_request(q, choice, name);
    check_response_format_compat(q);
    check_max_tokens(q);
    return q;
}

}  // namespace tona::server
