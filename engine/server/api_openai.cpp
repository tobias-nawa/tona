// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// OpenAI /v1/chat/completions request -> Request
#include "base/json_safe.h"
#include "server/api.h"
#include "server/api_internal.h"
#include "server/schema/json_schema.h"

namespace tona::server {

namespace {

// Tool call arguments arrive as a JSON string; unparsable or over-nested ones become an empty object
ToolCall read_call(const json& t) {
    const json& f = t.at("function");
    json args = f.contains("arguments") ? f["arguments"] : json::object();
    if (args.is_string()) {
        const json parsed = tona::safe_json_parse<json>(args.get<std::string>());
        args = parsed.is_discarded() ? json::object() : parsed;
    }
    return {t.value("id", ""), f.value("name", ""), args};
}

Message read_message(const json& m, std::vector<ImagePart>& images) {
    Message x;
    x.role = m.at("role");
    if (x.role == "developer") x.role = "system";
    validate_role(x.role);
    ImageSink sink{&images};
    if (m.contains("content") && !m["content"].is_null()) x.content = text_of(m["content"], &sink);
    if (m.contains("reasoning_content") && m["reasoning_content"].is_string())
        x.reasoning = escape_image_marks(m["reasoning_content"].get<std::string>());
    else if (m.contains("reasoning") && m["reasoning"].is_string())
        x.reasoning = escape_image_marks(m["reasoning"].get<std::string>());
    if (m.contains("tool_calls") && m["tool_calls"].is_array())
        for (const auto& t : m["tool_calls"]) x.calls.push_back(read_call(t));
    if (x.role == "tool" && m.contains("tool_call_id") && m["tool_call_id"].is_string()) x.call_id = m["tool_call_id"];
    return x;
}

void read_thinking(Request& q, const json& r, bool think_default) {
    q.thinking = think_default;
    if (r.contains("reasoning_effort") && r["reasoning_effort"].is_string()) {
        const std::string e = r["reasoning_effort"];
        q.thinking = e != "none" && e != "minimal";
        q.effort = effort_level(e);
    }
    if (r.contains("chat_template_kwargs") && r["chat_template_kwargs"].contains("enable_thinking"))
        q.thinking = r["chat_template_kwargs"]["enable_thinking"].get<bool>();
}

void read_stops(Request& q, const json& r) {
    if (!r.contains("stop")) return;
    if (r["stop"].is_string())
        q.stops.push_back(r["stop"]);
    else if (r["stop"].is_array())
        for (const auto& s : r["stop"]) q.stops.push_back(s);
}

void read_json_schema_format(Request& q, const json& rf) {
    if (!rf.contains("json_schema") || !rf["json_schema"].is_object())
        throw std::invalid_argument("response_format.json_schema: expected an object");
    const json& js = rf["json_schema"];
    if (!js.contains("name") || !js["name"].is_string() || js["name"].get<std::string>().empty())
        throw std::invalid_argument("response_format.json_schema.name: expected a non-empty string");
    if (js.contains("strict") && !js["strict"].is_null()) {
        if (!js["strict"].is_boolean())
            throw std::invalid_argument("response_format.json_schema.strict: expected a boolean");
        q.response_schema_strict = js["strict"].get<bool>();
    }
    if (!js.contains("schema") || !js["schema"].is_object())
        throw std::invalid_argument("response_format.json_schema.schema: expected an object");
    q.response_format = ResponseFormatKind::json_schema;
    q.response_schema_name = js["name"].get<std::string>();
    q.response_schema = schema::compile_json_schema(js["schema"]);
}

void read_response_format(Request& q, const json& r) {
    if (!r.contains("response_format") || r["response_format"].is_null()) return;
    const json& rf = r["response_format"];
    if (!rf.is_object()) throw std::invalid_argument("response_format: expected an object");
    if (!rf.contains("type") || !rf["type"].is_string())
        throw std::invalid_argument("response_format.type: expected a string");
    const std::string type = rf["type"].get<std::string>();
    if (type == "text") {
        q.response_format = ResponseFormatKind::text;
    } else if (type == "json_object") {
        q.response_format = ResponseFormatKind::json_object;
        q.response_schema = schema::compile_json_object();
    } else if (type == "json_schema") {
        read_json_schema_format(q, rf);
    } else {
        throw std::invalid_argument("response_format.type: unsupported type '" + type + "'");
    }
}

void check_response_format_compat(const Request& q) {
    if (!q.response_schema) return;
    if (q.force_tool) throw std::invalid_argument("response_format: cannot combine with forced tool_choice");
    if (!q.prefill.empty() && !schema::JsonSchemaConstrainer(q.response_schema).can_accept(q.prefill))
        throw std::invalid_argument("response_format: assistant prefill does not match schema");
}

void read_tools(Request& q, const json& r) {
    if (!r.contains("tools") || r["tools"].is_null()) return;
    if (!r["tools"].is_array()) throw std::invalid_argument("tools: expected an array");
    for (const auto& t : r["tools"]) {
        if (!t.is_object()) throw std::invalid_argument("tools: expected each entry to be an object");
        const auto fn_it = t.find("function");
        const json* target = &t;
        if (fn_it != t.end()) {
            if (!fn_it->is_object()) throw std::invalid_argument("tools[].function: expected an object");
            target = &(*fn_it);
        }
        const auto name_it = target->find("name");
        if (name_it != target->end() && !name_it->is_string())
            throw std::invalid_argument("tools[].function.name: expected a string");
        const auto params_it = target->find("parameters");
        if (params_it != target->end() && !params_it->is_null() && !params_it->is_object())
            throw std::invalid_argument("tools[].function.parameters: expected an object");
    }
    q.tools = r["tools"];
}

}  // namespace

Request from_openai(const json& r, bool think_default) {
    Request q;
    if (r.contains("model") && r["model"].is_string()) q.model = r["model"].get<std::string>();
    for (const auto& m : r.at("messages")) {
        Message x = read_message(m, q.images);
        if (x.role == "system")
            add_system_message(q.msgs, std::move(x.content));
        else
            q.msgs.push_back(std::move(x));
    }
    merge_users(q.msgs);
    read_tools(q, r);
    read_thinking(q, r, think_default);
    // Without a limit, up to the end of the context as with OpenAI (the server caps it to the free space)
    q.max_tokens = opt(r, "max_completion_tokens", opt(r, "max_tokens", std::numeric_limits<int>::max()));
    read_sampling(q, r);
    read_stops(q, r);
    read_response_format(q, r);
    std::string choice = "auto", name;
    if (r.contains("tool_choice")) {
        const json& c = r["tool_choice"];
        if (c.is_string())
            choice = c.get<std::string>();
        else if (c.is_object() && c.contains("function") && c["function"].is_object())
            choice = "function", name = c["function"].value("name", "");
    }
    finish_request(q, choice, name);
    check_response_format_compat(q);
    check_max_tokens(q);
    return q;
}

}  // namespace tona::server
