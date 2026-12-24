// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/commands/doctor_probe.h"

#include <cctype>
#include <stdexcept>

#include "base/io/httplib_include.h"
#include "base/json_safe.h"

namespace tona::client {

using json = nlohmann::json;

namespace {

json base_request(const std::string& user) {
    return {{"model", "default"},
            {"temperature", 0},
            {"max_tokens", 400},
            {"reasoning_effort", "none"},
            {"messages", json::array({{{"role", "user"}, {"content", user}}})}};
}

// The member `key` of an object, or null; never throws on an answer of another shape
const json* member(const json& j, const char* key) {
    if (!j.is_object()) return nullptr;
    const auto it = j.find(key);
    return it == j.end() ? nullptr : &*it;
}

std::string string_of(const json& j, const char* key) {
    const json* m = member(j, key);
    return m && m->is_string() ? m->get<std::string>() : std::string();
}

// choices[0].message of the answer, or null
const json* message_of(const json& r) {
    const json* c = member(r, "choices");
    if (!c || !c->is_array() || c->empty()) return nullptr;
    return member((*c)[0], "message");
}

std::string content_of(const json& r) {
    const json* m = message_of(r);
    return m ? string_of(*m, "content") : std::string();
}

bool has_word(const std::string& text, const std::string& word) {
    for (size_t at = text.find(word); at != std::string::npos; at = text.find(word, at + 1)) {
        const bool left = at == 0 || !std::isalnum(static_cast<unsigned char>(text[at - 1]));
        const size_t end = at + word.size();
        const bool right = end >= text.size() || !std::isalnum(static_cast<unsigned char>(text[end]));
        if (left && right) return true;
    }
    return false;
}

std::string tool_verdict(const json& r) {
    const json* m = message_of(r);
    if (!m) return "no answer";
    const json* calls = member(*m, "tool_calls");
    if (!calls || !calls->is_array() || calls->empty()) return "no tool call, the answer was text";
    const json* fn = member((*calls)[0], "function");
    if (!fn) return "the tool call has no function";
    const std::string name = string_of(*fn, "name");
    if (name != "get_weather") return "called '" + name + "' instead of get_weather";
    const json args = tona::safe_json_parse(string_of(*fn, "arguments"));
    if (args.is_discarded() || !args.is_object()) return "the arguments are not JSON";
    const std::string city = string_of(args, "city");
    return city.find("Paris") != std::string::npos ? "" : "the argument city is '" + city + "', not Paris";
}

std::string schema_verdict(const json& r) {
    const json v = tona::safe_json_parse(content_of(r));
    if (v.is_discarded()) return "the answer is not JSON";
    const json* name = member(v, "name");
    const json* age = member(v, "age");
    if (!v.is_object() || v.size() != 2 || !name || !name->is_string() || !age || !age->is_number_integer())
        return "the JSON does not follow the schema";
    return name->get<std::string>().find("Ada") != std::string::npos && age->get<int64_t>() == 36
               ? ""
               : "the JSON follows the schema but has the wrong values";
}

std::string number_verdict(const json& r) {
    return has_word(content_of(r), "391") ? ""
                                          : "17 times 23 is 391, the answer is '" + content_of(r).substr(0, 60) + "'";
}

std::string fact_verdict(const json& r) {
    return has_word(content_of(r), "4821")
               ? ""
               : "the code in the text is 4821, the answer is '" + content_of(r).substr(0, 60) + "'";
}

std::string form_verdict(const json& r) {
    std::string t = content_of(r);
    while (!t.empty() && std::isspace(static_cast<unsigned char>(t.back()))) t.pop_back();
    while (!t.empty() && std::isspace(static_cast<unsigned char>(t.front()))) t.erase(t.begin());
    return t == "pong" || t == "Pong" ? "" : "asked for the single word pong, the answer is '" + t.substr(0, 60) + "'";
}

}  // namespace

std::vector<AnswerProbe> answer_probes() {
    std::vector<AnswerProbe> out;
    json tool = base_request("What is the weather in Paris right now?");
    tool["tools"] = json::array({{{"type", "function"},
                                  {"function",
                                   {{"name", "get_weather"},
                                    {"description", "Current weather of a city"},
                                    {"parameters",
                                     {{"type", "object"},
                                      {"properties", {{"city", {{"type", "string"}}}}},
                                      {"required", json::array({"city"})}}}}}}});
    out.push_back({"tool call", tool, tool_verdict});
    json schema = base_request("Ada Lovelace is 36 years old. Give her name and age.");
    schema["response_format"] = {{"type", "json_schema"},
                                 {"json_schema",
                                  {{"name", "person"},
                                   {"strict", true},
                                   {"schema",
                                    {{"type", "object"},
                                     {"properties", {{"name", {{"type", "string"}}}, {"age", {{"type", "integer"}}}}},
                                     {"required", json::array({"name", "age"})},
                                     {"additionalProperties", false}}}}}};
    out.push_back({"json schema", schema, schema_verdict});
    out.push_back(
        {"computed answer", base_request("What is 17 times 23? Answer with the number only."), number_verdict});
    out.push_back({"fact from a text",
                   base_request("Read the note and answer with the code only.\n\nNote: The meeting moved to Tuesday. "
                                "The access code of the vault is 4821. Bring the blue folder.\n\nWhat is the access "
                                "code of the vault?"),
                   fact_verdict});
    out.push_back({"form", base_request("Reply with the single word pong and nothing else."), form_verdict});
    return out;
}

std::vector<Check> run_answer_checks(const ChatCall& chat, const std::function<double()>& seconds, double limit_s) {
    std::vector<Check> out;
    for (const AnswerProbe& p : answer_probes()) {
        const double t0 = seconds();
        std::string wrong;
        try {
            wrong = p.verdict(chat(p.request));
        } catch (const std::exception& e) {
            wrong = std::string("no answer: ") + e.what();
            // The server is not there at all: one line says it, not five
            if (out.empty())
                return {{"answers", false, wrong, "Start the server with 'tona start', then run this again."}};
        }
        const double took = seconds() - t0;
        if (wrong.empty() && took > limit_s)
            wrong = "right, but slower than " + std::to_string(static_cast<int>(limit_s)) + " s";
        Check c;
        c.name = "answer: " + p.name;
        c.ok = wrong.empty();
        c.detail =
            (c.ok ? "right, " : "wrong, ") + std::to_string(took).substr(0, std::to_string(took).find('.') + 2) + " s";
        if (!c.ok)
            c.fix = wrong + ". Run 'tona restart'; if it stays, 'tona log' and the model file or setting named there.";
        out.push_back(std::move(c));
    }
    return out;
}

ChatCall http_chat_call(const std::string& base_url, const std::string& api_key, double timeout_s) {
    return [=](const json& request) {
        httplib::Client cli(base_url);
        const auto sec = static_cast<time_t>(timeout_s);
        cli.set_read_timeout(sec, 0), cli.set_connection_timeout(5, 0), cli.set_write_timeout(10, 0);
        httplib::Headers h;
        if (!api_key.empty()) h.emplace("Authorization", "Bearer " + api_key);
        const auto res = cli.Post("/v1/chat/completions", h, request.dump(), "application/json");
        if (!res) throw std::runtime_error("the server did not answer (" + httplib::to_string(res.error()) + ")");
        if (res->status != 200)
            throw std::runtime_error("the server answered with status " + std::to_string(res->status));
        json answer = tona::safe_json_parse(res->body);
        if (answer.is_discarded()) throw std::runtime_error("the answer of the server is not JSON");
        return answer;
    };
}

}  // namespace tona::client
