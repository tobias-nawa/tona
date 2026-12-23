// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/api.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <format>
#include <set>
#include <stdexcept>

#include "server/api_internal.h"
#include "server/schema/json_schema.h"

namespace tona::server {

std::string escape_image_marks(std::string_view s) {
    if (!s.contains('\x1f')) return std::string(s);
    std::string out;
    out.reserve(s.size() + 8);
    for (const char ch : s) {
        out += ch;
        if (ch == '\x1f') out += '\x1f';
    }
    return out;
}

std::string unescape_image_marks(std::string_view s) {
    if (!s.contains('\x1f')) return std::string(s);
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        out += s[i];
        if (s[i] == '\x1f' && i + 1 < s.size() && s[i + 1] == '\x1f')
            i += 2;
        else
            i += 1;
    }
    return out;
}

namespace {

void append_content_block(std::string& s, const json& b, ImageSink* sink, bool& after_image) {
    const std::string t = b.value("type", "");
    const bool is_image = t == "image" || t == "image_url";
    if (t != "text" && !is_image) return;
    // As the Qwen chat template: an image directly joins its neighbours, text parts are separated by a line break
    const bool glue = sink && (is_image || after_image);
    if (!s.empty() && !glue) s += '\n';
    if (is_image) {
        s += sink ? add_image(*sink, b) : std::string("[image omitted]");
    } else {
        const std::string txt = b.value("text", "");
        s += sink ? escape_image_marks(txt) : txt;
    }
    after_image = is_image && sink;
}

}  // namespace

std::string text_of(const json& c, ImageSink* sink) {
    if (c.is_string()) {
        const std::string raw = c.get<std::string>();
        return sink ? escape_image_marks(raw) : raw;
    }
    std::string s;
    bool after_image = false;
    if (c.is_array()) {
        for (const auto& b : c) append_content_block(s, b, sink, after_image);
    }
    return s;
}

void validate_role(std::string_view role) {
    if (role == "system" || role == "user" || role == "assistant" || role == "tool") return;
    throw std::invalid_argument("messages[].role: unsupported role '" + std::string(role) + "'");
}

// What a client adds to the conversation on its own (date, git status, hook output) is not the user's: inside a user
// turn it carries the mark that every client already uses for its own notes, so that project memory and Lookback cut it
static std::string as_client_note(const std::string& text) {
    if (text.contains("<system-reminder>")) return text;
    return "<system-reminder>\n" + text + "\n</system-reminder>";
}

// A system message after the start of the history (Claude Code sends "output style" and similar reminders after every
// tool result) is appended to the user or tool message before it, not turned into a user turn of its own: the prompt
// "user: <tool_response> / user: reminder / assistant" is not the format the model was trained on, and with it the
// probability of <|im_end|> at the places where a turn could stop was 4 to 7 times higher than with the reminder inside
// the tool response (research/measurements/2026-11-10-fp8-stop.md, Result 8). Appending keeps the content, and the
// prompt of request N is still a prefix of request N + 1, which the prompt cache needs. Before the first
// non-system message it is one more system message (the template joins them); after an assistant message it stays a
// user turn.
void add_system_message(std::vector<Message>& msgs, std::string text) {
    if (text.empty()) return;
    const bool leading = std::all_of(msgs.begin(), msgs.end(), [](const Message& m) { return m.role == "system"; });
    if (leading) {
        msgs.push_back({"system", std::move(text), "", {}});
    } else if (msgs.back().role == "tool") {
        msgs.back().content += (msgs.back().content.empty() ? "" : "\n\n") + text;
    } else if (msgs.back().role == "user") {
        msgs.back().content += (msgs.back().content.empty() ? "" : "\n\n") + as_client_note(text);
    } else {
        msgs.push_back({"user", as_client_note(text), "", {}});
    }
}

// The template would turn each of them into its own turn
void merge_users(std::vector<Message>& msgs) {
    std::vector<Message> out;
    for (auto& m : msgs) {
        if (m.role == "user" && !out.empty() && out.back().role == "user" && out.back().calls.empty())
            out.back().content += "\n\n" + m.content;
        else
            out.push_back(std::move(m));
    }
    msgs = std::move(out);
}

namespace {

// The mark at text[i] (U+001F, digits, U+001F): its image index and the position after it; false if there is none
bool read_mark(std::string_view text, size_t i, size_t n_images, size_t& idx, size_t& next) {
    if (text[i] != '\x1f') return false;
    size_t j = i + 1;
    idx = 0;
    while (j < text.size() && j - i <= 4 && std::isdigit((unsigned char)text[j]))
        idx = idx * 10 + size_t(text[j++] - '0');
    if (j == i + 1 || j >= text.size() || text[j] != '\x1f' || idx >= n_images) return false;
    next = j + 1;
    return true;
}

void split_content_piece(const std::string& raw, std::vector<bool>& used, std::vector<ChatPiece>& out) {
    std::string text;
    for (size_t i = 0, idx = 0, next = 0; i < raw.size();) {
        if (raw[i] == '\x1f' && i + 1 < raw.size() && raw[i + 1] == '\x1f') {
            text += '\x1f';
            i += 2;
            continue;
        }
        if (read_mark(raw, i, used.size(), idx, next) && !used[idx]) {
            used[idx] = true;
            if (!text.empty()) out.push_back({std::move(text), true, -1, true}), text.clear();
            out.push_back({"", true, int(idx), true});
            i = next;
            continue;
        }
        text += raw[i++];
    }
    if (!text.empty()) out.push_back({std::move(text), true, -1, true});
}

// Splits Message::content pieces at image marks into text and image pieces, unescaping literal "\x1f\x1f" back to
// "\x1f". Non-content pieces (scaffold, tools, tool calls, reasoning) have allow_images == false and stay verbatim.
// Each image index 0..min(n_images, kMaxRequestImages)-1 can emit at most one image piece; extra or out-of-range
// marks stay plain text.
std::vector<ChatPiece> split_image_marks(std::vector<ChatPiece> in, size_t n_images) {
    std::vector<bool> used(std::min(n_images, kMaxRequestImages), false);
    std::vector<ChatPiece> out;
    for (ChatPiece& p : in) {
        if (!p.allow_images || !p.content || !p.text.contains('\x1f')) {
            out.push_back(std::move(p));
            continue;
        }
        split_content_piece(p.text, used, out);
    }
    return out;
}

}  // namespace

std::string strip_image_marks(std::string_view raw, std::vector<bool>& used, std::string_view replacement) {
    if (!raw.contains('\x1f')) return std::string(raw);
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0, idx = 0, next = 0; i < raw.size();) {
        if (raw[i] == '\x1f' && i + 1 < raw.size() && raw[i + 1] == '\x1f') {
            out += '\x1f';
            i += 2;
            continue;
        }
        if (read_mark(raw, i, used.size(), idx, next) && !used[idx]) {
            used[idx] = true;
            out += replacement;
            i = next;
            continue;
        }
        out += raw[i++];
    }
    return out;
}

std::vector<ChatPiece> request_pieces(const ChatFormat& fmt, const Request& q) {
    auto pieces = fmt.render_pieces(q.msgs, q.tools, q.thinking, q.effort);
    if (!q.images.empty()) pieces = split_image_marks(std::move(pieces), q.images.size());
    if (q.force_tool) {
        for (ChatPiece& p : fmt.forced_call_pieces(q.force_name)) pieces.push_back(std::move(p));
    } else if (!q.forced.empty()) {
        pieces.push_back({q.forced, false});
    }
    if (!q.prefill.empty()) pieces.push_back({q.prefill, true});
    return pieces;
}

std::string forced_text(const ChatFormat* fmt, const Request& q) {
    return fmt && q.force_tool ? fmt->forced_call(q.force_name) : q.forced;
}

void prime(OutputParser& p, const Request& q, const ChatFormat* fmt) {
    if (q.force_tool || !q.forced.empty() || !q.prefill.empty()) (void)p.feed(forced_text(fmt, q) + q.prefill);
}

namespace {

// A last assistant message without tool calls becomes the prefill
void take_prefill(Request& q) {
    if (q.msgs.empty() || q.msgs.back().role != "assistant" || !q.msgs.back().calls.empty()) return;
    std::string s = unescape_image_marks(q.msgs.back().content);
    while (!s.empty() && std::isspace((unsigned char)s.back())) s.pop_back();  // Anthropic: no trailing whitespace
    q.msgs.pop_back();
    q.prefill = s, q.thinking = false;
}

void unescape_messages(std::vector<Message>& msgs) {
    for (Message& m : msgs) {
        if (m.content.contains('\x1f')) m.content = unescape_image_marks(m.content);
    }
}

bool has_tool(const json& tools, const std::string& name) {
    for (const auto& t : tools)
        if (t.contains("function") && t["function"].value("name", "") == name) return true;
    return false;
}

}  // namespace

// A last assistant message without tool calls becomes the start of the answer (Anthropic prefill; OpenAI as in
// llama.cpp). tool_choice none drops the tools; a required tool makes the answer start with the tool call. Both
// disable thinking: the template closes <think> before the answer, and Anthropic allows neither with thinking.
void finish_request(Request& q, const std::string& choice, const std::string& name) {
    take_prefill(q);
    if (q.images.empty()) unescape_messages(q.msgs);
    if (choice == "none") q.tools = json::array();
    if (q.tools.empty() || q.tools.is_null()) return;
    if (choice == "any" || choice == "required") q.forced = "<tool_call>\n<function=", q.force_tool = true;
    if (choice == "tool" || choice == "function") {
        if (!has_tool(q.tools, name)) throw std::invalid_argument("tool_choice: unknown tool " + name);
        q.forced = "<tool_call>\n<function=" + name + ">\n", q.force_tool = true, q.force_name = name;
    }
    if (!q.forced.empty()) q.thinking = false, q.prefill.clear();
}

void check_max_tokens(Request& q) {
    if (q.max_tokens < 0) throw std::invalid_argument("max_tokens: must not be negative");
    if (q.max_tokens > 0) return;
    if (q.stream) throw std::invalid_argument("max_tokens 0 (warm-up) does not support stream: true");
    if (!q.forced.empty() || !q.prefill.empty())
        throw std::invalid_argument(
            "max_tokens 0 (warm-up) does not support a forced tool_choice or a last assistant message");
    q.warm = true;
}

void add_stops(Request& q, const json& value, const char* field) {
    // Bounds well above the OpenAI limit of 4 sequences; they only keep per-token matching cheap.
    constexpr size_t kMaxStops = 16, kMaxStopBytes = 256;
    const std::string name(field);
    if (value.is_string()) {
        if (value.get_ref<const std::string&>().size() > kMaxStopBytes)
            throw std::invalid_argument(name + ": a stop sequence must not exceed 256 bytes");
        q.stops.push_back(value.get<std::string>());
        if (q.stops.size() > kMaxStops) throw std::invalid_argument(name + ": at most 16 stop sequences");
        return;
    }
    if (!value.is_array()) return;
    if (value.size() > kMaxStops) throw std::invalid_argument(name + ": at most 16 stop sequences");
    for (const auto& s : value) {
        if (!s.is_string()) throw std::invalid_argument(name + ": expected strings");
        add_stops(q, s, field);
    }
}

namespace {

// A number field in [lo, hi]; missing or null gives def. Non-numbers and values out of range name the field.
float ranged(const json& r, const char* key, float lo, float hi, float def, bool lo_open = false) {
    const auto it = r.find(key);
    if (it == r.end() || it->is_null()) return def;
    const bool ok = it->is_number() && std::isfinite(it->get<double>()) && it->get<double>() <= hi &&
                    (lo_open ? it->get<double>() > lo : it->get<double>() >= lo);
    if (!ok)
        throw std::invalid_argument(
            std::format("{}: expected a number {} {:g} to {:g}", key, lo_open ? "above" : "from", lo, hi));
    return it->get<float>();
}

constexpr size_t kMaxLogitBias = 1024;  // every entry costs one add per generated token

void read_logit_bias(Request& q, const json& r) {
    const auto it = r.find("logit_bias");
    if (it == r.end() || it->is_null()) return;
    if (!it->is_object()) throw std::invalid_argument("logit_bias: expected an object of token id to bias");
    if (it->size() > kMaxLogitBias) throw std::invalid_argument("logit_bias: at most 1024 entries");
    for (const auto& [key, v] : it->items()) {
        const bool digits = !key.empty() && key.size() <= 9 && std::all_of(key.begin(), key.end(), [](char c) {
            return std::isdigit(static_cast<unsigned char>(c));
        });
        if (!digits) throw std::invalid_argument("logit_bias: the key '" + key + "' is not a token id");
        if (!v.is_number() || !(v.get<double>() >= -100 && v.get<double>() <= 100))
            throw std::invalid_argument("logit_bias[" + key + "]: expected a number from -100 to 100");
        q.logit_bias.emplace_back(static_cast<int32_t>(std::stoi(key)), v.get<float>());
    }
}

}  // namespace

// Ranges and names as the OpenAI API (presence_penalty, frequency_penalty: -2 to 2; logit_bias: -100 to 100) and vLLM
// (repetition_penalty: above 0 up to 2; min_p: 0 to 1); llama.cpp and Ollama call the repetition penalty
// repeat_penalty.
void read_sampling(Request& q, const json& r) {
    q.temperature = opt(r, "temperature", -1.0f), q.top_p = opt(r, "top_p", 1.0f), q.top_k = opt(r, "top_k", 0);
    q.seed = opt(r, "seed", (uint64_t)0);  // not in the Anthropic API, but useful for reproducible runs
    q.stream = opt(r, "stream", false);
    q.presence_penalty = ranged(r, "presence_penalty", -2, 2, 0);
    q.frequency_penalty = ranged(r, "frequency_penalty", -2, 2, 0);
    q.min_p = ranged(r, "min_p", 0, 1, 0);
    q.repetition_penalty = ranged(r, "repetition_penalty", 0, 2, 1, true);
    if (r.contains("repeat_penalty") && !r["repeat_penalty"].is_null()) {
        if (r.contains("repetition_penalty") && !r["repetition_penalty"].is_null())
            throw std::invalid_argument("repeat_penalty: the same as repetition_penalty, send one of them");
        q.repetition_penalty = ranged(r, "repeat_penalty", 0, 2, 1, true);
    }
    read_logit_bias(q, r);
}

void set_response_schema(Request& q, const json& schema, const std::string& name) {
    q.response_format = ResponseFormatKind::json_schema;
    q.response_schema_name = name;
    q.response_schema = schema::compile_json_schema(schema);
}

void check_response_format_compat(const Request& q) {
    if (!q.response_schema) return;
    if (q.force_tool) throw std::invalid_argument("response format: cannot combine with a forced tool_choice");
    if (!q.prefill.empty() && !schema::JsonSchemaConstrainer(q.response_schema).can_accept(q.prefill))
        throw std::invalid_argument("response format: the assistant prefill does not match the schema");
}

void read_output_format(Request& q, const json& r) {
    const json* f = nullptr;
    std::string where = "output_config.format";
    if (const auto oc = r.find("output_config"); oc != r.end() && oc->is_object() && oc->contains("format"))
        f = &(*oc)["format"];
    if (!f || f->is_null()) {
        const auto old = r.find("output_format");  // the beta name of the same field
        if (old == r.end() || old->is_null()) return;
        f = &*old, where = "output_format";
    }
    if (!f->is_object() || !f->contains("type") || !(*f)["type"].is_string())
        throw std::invalid_argument(where + ": expected an object with a type");
    const std::string type = (*f)["type"].get<std::string>();
    if (type != "json_schema")
        throw std::invalid_argument(where + ".type: unsupported type '" + type + "', only json_schema is supported");
    if (!f->contains("schema") || !(*f)["schema"].is_object())
        throw std::invalid_argument(where + ".schema: expected an object");
    set_response_schema(q, (*f)["schema"], "output");
    q.response_schema_strict = true;  // the Anthropic API always follows the schema
}

void check_logit_bias(const Request& q, int32_t n_vocab) {
    for (const auto& [id, bias] : q.logit_bias)
        if (id >= n_vocab)
            throw std::invalid_argument("logit_bias: token id " + std::to_string(id) + " is outside the vocabulary (" +
                                        std::to_string(n_vocab) + " tokens)");
}

namespace {

// Present, not null, and not the value that means "off" or "one"
bool is_number_other_than(const json& r, const char* key, double v) {
    const auto it = r.find(key);
    return it != r.end() && !it->is_null() && !(it->is_number() && it->get<double>() == v);
}

void reject_openai(const json& r) {
    // One answer per request: n above 1 and best_of would return several. Logprobs are not computed (the token
    // log-probabilities do not reach the response), so a client that asks for them gets an error instead of an answer
    // it would misread.
    if (is_number_other_than(r, "n", 1)) throw std::invalid_argument("n: only 1 is supported");
    if (is_number_other_than(r, "best_of", 1)) throw std::invalid_argument("best_of: only 1 is supported");
    if (const auto it = r.find("logprobs"); it != r.end() && !it->is_null() && *it != false && *it != 0)
        throw std::invalid_argument("logprobs: not supported");
    if (is_number_other_than(r, "top_logprobs", 0)) throw std::invalid_argument("top_logprobs: not supported");
    // The legacy form of tools: the request would lose its tools without a word
    if (r.contains("functions") && r["functions"].is_array() && !r["functions"].empty())
        throw std::invalid_argument("functions: not supported, send tools");
}

void reject_anthropic(const json& r) {
    if (r.contains("mcp_servers") && r["mcp_servers"].is_array() && !r["mcp_servers"].empty())
        throw std::invalid_argument("mcp_servers: not supported");
}

}  // namespace

void reject_unsupported_fields(const json& r, bool openai) {
    if (!r.is_object()) return;
    openai ? reject_openai(r) : reject_anthropic(r);
}

const std::set<std::string>& read_fields(bool openai) {
    // What the request parsers and the routes read (api_openai.cpp, api_anthropic.cpp, context_hook.cpp session scope,
    // job.cpp tona_store); test_request_fields fails when a source file reads a body field that is missing here
    static const std::set<std::string> kOpenai = {"messages",
                                                  "model",
                                                  "max_tokens",
                                                  "max_completion_tokens",
                                                  "temperature",
                                                  "top_p",
                                                  "top_k",
                                                  "seed",
                                                  "stream",
                                                  "stream_options",
                                                  "stop",
                                                  "tools",
                                                  "tool_choice",
                                                  "response_format",
                                                  "reasoning_effort",
                                                  "chat_template_kwargs",
                                                  "presence_penalty",
                                                  "frequency_penalty",
                                                  "repetition_penalty",
                                                  "repeat_penalty",
                                                  "min_p",
                                                  "logit_bias",
                                                  "n",
                                                  "best_of",
                                                  "logprobs",
                                                  "top_logprobs",
                                                  "functions",
                                                  "user",
                                                  "metadata",
                                                  "prompt_cache_key",
                                                  "tona_store"};
    static const std::set<std::string> kAnthropic = {"messages",
                                                     "model",
                                                     "system",
                                                     "max_tokens",
                                                     "temperature",
                                                     "top_p",
                                                     "top_k",
                                                     "seed",
                                                     "stream",
                                                     "stop_sequences",
                                                     "tools",
                                                     "tool_choice",
                                                     "thinking",
                                                     "output_config",
                                                     "output_format",
                                                     "metadata",
                                                     "min_p",
                                                     "presence_penalty",
                                                     "frequency_penalty",
                                                     "repetition_penalty",
                                                     "repeat_penalty",
                                                     "logit_bias",
                                                     "mcp_servers",
                                                     "tona_store"};
    return openai ? kOpenai : kAnthropic;
}

std::vector<std::string> ignored_fields_of(const json& r, bool openai) {
    std::vector<std::string> out;
    if (!r.is_object()) return out;
    const auto& known = read_fields(openai);
    for (const auto& [key, v] : r.items())
        if (!known.contains(key) && !v.is_null()) out.push_back(key);
    if (openai && r.contains("chat_template_kwargs") && r["chat_template_kwargs"].is_object())
        for (const auto& [key, v] : r["chat_template_kwargs"].items())
            if (key != "enable_thinking") out.push_back("chat_template_kwargs." + key);
    return out;
}

// Unknown levels (also "auto") give high, the default of Claude Code
std::string effort_level(const std::string& e) {
    for (const char* k : {"low", "medium", "high", "xhigh", "max"})
        if (e == k) return e;
    return "high";
}

}  // namespace tona::server
