// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/api.h"

#include <algorithm>
#include <cctype>
#include <stdexcept>

#include "server/api_internal.h"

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
    if (text.find("<system-reminder>") != std::string::npos) return text;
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

void read_sampling(Request& q, const json& r) {
    q.temperature = opt(r, "temperature", -1.0f), q.top_p = opt(r, "top_p", 1.0f), q.top_k = opt(r, "top_k", 0);
    q.seed = opt(r, "seed", (uint64_t)0);  // not in the Anthropic API, but useful for reproducible runs
    q.stream = opt(r, "stream", false);
}

// Unknown levels (also "auto") give high, the default of Claude Code
std::string effort_level(const std::string& e) {
    for (const char* k : {"low", "medium", "high", "xhigh", "max"})
        if (e == k) return e;
    return "high";
}

}  // namespace tona::server
