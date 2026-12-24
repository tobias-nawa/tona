// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Qwen3CoderParser: splits the model output into thinking, text and tool calls while it streams
#include <cctype>
#include <string_view>
#include <utility>

#include "base/json_safe.h"
#include "models/chat/chat_qwen3.h"
#include "models/chat/chat_util.h"

namespace tona::server {

namespace {

const json* tool_props_for(const json& t, const std::string& name) {
    if (!t.is_object()) return nullptr;
    const auto fn_it = t.find("function");
    const json& fn = fn_it != t.end() ? *fn_it : t;
    if (!fn.is_object()) return nullptr;
    const auto name_it = fn.find("name");
    if (name_it == fn.end() || !name_it->is_string() || name_it->get_ref<const std::string&>() != name) return nullptr;
    const auto params_it = fn.find("parameters");
    if (params_it == fn.end() || !params_it->is_object()) return nullptr;
    const auto props_it = params_it->find("properties");
    return props_it != params_it->end() && props_it->is_object() ? &(*props_it) : nullptr;
}

// Properties of the named tool's parameter schema, or null
const json* find_props(const json& tools, const std::string& name) {
    const json* props = nullptr;
    if (!tools.is_array()) return props;
    for (const auto& t : tools)
        if (const json* p = tool_props_for(t, name)) props = p;
    return props;
}

std::string param_type(const json* props, const std::string& name) {
    if (!props || !props->contains(name)) return "string";
    const json& p = (*props)[name];
    if (!p.is_object() || !p.contains("type")) return "any";
    const json& t = p["type"];
    if (t.is_string()) return t.get<std::string>();
    return t.is_array() && !t.empty() && t[0].is_string() ? t[0].get<std::string>() : "string";
}

// Older Qwen form: {"name": ..., "arguments": {...}}
ToolCall parse_json_call(const std::string& b) {
    ToolCall c;
    try {
        const json j = tona::safe_json_parse_or_throw<json>(b);
        c.name = j.value("name", "");
        if (j.contains("arguments"))
            c.args = j["arguments"].is_string()
                         ? tona::safe_json_parse_or_throw<json>(j["arguments"].get<std::string>())
                         : j["arguments"];
        if (!c.args.is_object()) c.args = json::object();  // both APIs carry arguments as an object
    } catch (const std::exception&) {
        c.args = json::object();  // unparsable arguments stay empty
    }
    return c;
}

// Value of the parameter whose tag ends at pe; ve is where the value ends, closed tells if </parameter> was seen
std::string param_value(const std::string& b, size_t pe, size_t& ve, bool& closed) {
    ve = b.find("</parameter>", pe);
    closed = ve != std::string::npos;
    if (!closed) {
        ve = b.find("<parameter=", pe);
        if (ve == std::string::npos) ve = b.find("</function>", pe);
        if (ve == std::string::npos) ve = b.size();
    }
    std::string v = b.substr(pe + 1, ve - pe - 1);
    if (starts_with(v, "\n")) v.erase(0, 1);
    if (ends_with(v, "\n")) v.pop_back();
    return v;
}

bool word_char(char ch) { return std::isalnum(static_cast<unsigned char>(ch)) || ch == '_'; }

// Length of the Python literal True, False or None that starts at i as a whole word, with its JSON spelling
size_t py_literal_at(const std::string& v, size_t i, const char*& js) {
    static const std::pair<std::string_view, const char*> kWords[] = {
        {"True", "true"}, {"False", "false"}, {"None", "null"}};
    if (i > 0 && word_char(v[i - 1])) return 0;
    for (const auto& [py, j] : kWords) {
        const size_t n = py.size();
        if (v.compare(i, n, py) == 0 && (i + n == v.size() || !word_char(v[i + n]))) {
            js = j;
            return n;
        }
    }
    return 0;
}

// v with True, False and None outside double-quoted strings replaced by their JSON spelling
std::string py_literals_to_json(const std::string& v) {
    std::string out;
    bool in_str = false;
    for (size_t i = 0; i < v.size(); i++) {
        const char ch = v[i];
        const char* js = nullptr;
        const size_t n = in_str ? 0 : py_literal_at(v, i, js);
        if (n) {
            out += js;
            i += n - 1;
            continue;
        }
        out += ch;
        if (in_str && ch == '\\' && i + 1 < v.size()) {
            out += v[++i];
        } else if (ch == '"') {
            in_str = !in_str;
        }
    }
    return out;
}

// The Coder writes Python literals (True, False, None) in non-string parameters, also inside arrays and objects
// (256 "unlock": "False" in the BFCL run, research/measurements/2026-11-15-pc-bfcl-tool-path.md); JSON parsing alone
// would leave "False" a truthy string. vLLM's tool parsers fall back the same way (json.loads, then
// safe_literal_eval, vllm/tool_parsers/hy_v3_tool_parser.py).
json parse_value(const std::string& v) {
    try {
        return tona::safe_json_parse_or_throw<json>(v);
    } catch (const std::exception&) {
        try {
            return tona::safe_json_parse_or_throw<json>(py_literals_to_json(trim(v)));
        } catch (const std::exception&) {
            return v;
        }
    }
}

void parse_params(const std::string& b, size_t pos, const json* props, ToolCall& c) {
    while (true) {
        const size_t ps = b.find("<parameter=", pos);
        if (ps == std::string::npos) break;
        const size_t pe = b.find('>', ps);
        if (pe == std::string::npos) break;
        const std::string name = trim(b.substr(ps + 11, pe - ps - 11));
        size_t ve = 0;
        bool closed = false;
        const std::string v = param_value(b, pe, ve, closed);
        if (param_type(props, name) == "string") {
            c.args[name] = v;
        } else {
            c.args[name] = parse_value(v);
        }
        pos = closed ? ve + 12 : ve;
    }
}

// Quantized Qwen3.8 models can emit <|im_start|> where the '<' of <function= belongs inside <tool_call>
// (vllm-project/vllm#69190). Accept that slip inside an already-open <tool_call> block.
size_t find_function_start(const std::string& b, size_t& prefix_len) {
    if (const size_t f = b.find("<function="); f != std::string::npos) {
        prefix_len = 10;
        return f;
    }
    if (const size_t f = b.find("<|im_start|>function="); f != std::string::npos) {
        prefix_len = 21;
        return f;
    }
    return std::string::npos;
}

}  // namespace

// Without offered tools (none given, or tool_choice none emptied them) a <tool_call> block is plain text: a client
// that turned tools off must never receive a structured call, which its agent loop could run.
Qwen3CoderParser::Qwen3CoderParser(bool thinking, const json& tools)
    : st_(thinking ? think : text), tools_(tools), tools_offered_(tools.is_array() && !tools.empty()) {}

// The tag that ends the current text section; empty when nothing ends it
std::string Qwen3CoderParser::section_tag() const {
    if (st_ == think) return "</think>";
    return tools_offered_ ? "<tool_call>" : "";
}

namespace {
constexpr std::string_view kCallOpen = "<tool_call>", kCallClose = "</tool_call>", kThinkEnd = "</think>";
}  // namespace

// Length of the tail of buf_ that may still grow into the tag that ends the section. While thinking with tools offered,
// <tool_call> may start a call too.
size_t Qwen3CoderParser::partial_tag_len() const {
    std::vector<std::string> tags{section_tag()};
    if (st_ == think && tools_offered_) tags.emplace_back(kCallOpen);
    size_t keep = 0;
    for (const std::string& tag : tags)
        for (size_t k = tag.empty() ? 0 : std::min(tag.size() - 1, buf_.size()); k > keep; k--)
            if (ends_with(buf_, tag.substr(0, k))) {
                keep = k;
                break;
            }
    return keep;
}

// Emits text up to the end but holds back trailing whitespace and a possible start of the closing tag
void Qwen3CoderParser::flush_text(std::vector<Event>& ev, bool all) {
    if (at_start_) {
        size_t a = 0;
        while (a < buf_.size() && is_ws(buf_[a])) a++;
        buf_.erase(0, a);
        if (buf_.empty()) return;
        at_start_ = false;
    }
    size_t keep = 0;
    if (!all) {
        keep = partial_tag_len();
        size_t e = buf_.size() - keep;
        while (e > 0 && is_ws(buf_[e - 1])) e--;
        keep = buf_.size() - e;
    } else {
        size_t e = buf_.size();
        while (e > 0 && is_ws(buf_[e - 1])) e--;
        buf_.resize(e);
    }
    const size_t n = buf_.size() - keep;
    if (n == 0) return;
    ev.push_back({st_ == think ? Event::thinking : Event::text, buf_.substr(0, n), {}});
    buf_.erase(0, n);
}

bool Qwen3CoderParser::offers(const std::string& name) const {
    for (const auto& t : tools_) {
        const auto fn_it = t.find("function");
        const json& fn = fn_it != t.end() ? *fn_it : t;
        if (fn.is_object() && fn.contains("name") && fn["name"].is_string() && fn["name"] == name) return true;
    }
    return false;
}

// One step in the thinking state; false: wait for more output
bool Qwen3CoderParser::step_think(std::vector<Event>& ev) {
    const size_t end = buf_.find(kThinkEnd);
    const size_t open = tools_offered_ ? buf_.find(kCallOpen) : std::string::npos;
    if (open < end) {
        // Whitespace before the tag stays with the held text, so thinking that only mentions the tag is unchanged
        size_t q = open;
        while (q > 0 && is_ws(buf_[q - 1])) q--;
        std::string held = buf_.substr(q);
        buf_.resize(q);
        flush_text(ev, true);
        buf_ = std::move(held);
        st_ = think_call;
        return true;
    }
    if (end == std::string::npos) {
        flush_text(ev, false);
        return false;
    }
    std::string rest = buf_.substr(end + kThinkEnd.size());
    buf_.resize(end);
    flush_text(ev, true);
    buf_ = rest;
    st_ = text;
    at_start_ = true;
    return true;
}

namespace {

size_t count_of(const std::string& s, std::string_view needle) {
    size_t n = 0;
    for (size_t p = 0; (p = s.find(needle, p)) != std::string::npos; p++) n++;
    return n;
}

// Can rest still become the start of a call: the XML form, the JSON form, or the <|im_start|> slip
bool call_form_fits(const std::string& rest) {
    for (const std::string_view form : {"<function=", "{", "<|im_start|>function="})
        if (rest.starts_with(form) || (rest.size() < form.size() && form.starts_with(rest))) return true;
    return false;
}

}  // namespace

// Splits the held text at its <tool_call> into the call body and what follows it. Returns a verdict when the held text
// already decides the case.
std::optional<Qwen3CoderParser::Verdict> Qwen3CoderParser::split_think_call(bool final, std::string& body,
                                                                            std::string& after) const {
    const size_t at = buf_.find(kCallOpen), from = at + kCallOpen.size();
    const std::string rest = trim(buf_.substr(from));
    if (rest.empty()) return final ? Verdict::thinking : Verdict::need_more;
    if (!call_form_fits(rest)) return Verdict::thinking;
    if (const size_t close = buf_.find(kCallClose, at); close != std::string::npos) {
        body = buf_.substr(from, close - from);
        after = trim(buf_.substr(close + kCallClose.size()));
        return std::nullopt;
    }
    // Like a call at the end of the text state: complete </function> and every parameter closed
    const size_t fe = buf_.find("</function>", at);
    if (fe == std::string::npos)
        return final || buf_.find(kThinkEnd, at) != std::string::npos ? Verdict::thinking : Verdict::need_more;
    body = buf_.substr(from, fe + 11 - from);
    if (count_of(body, "<parameter=") != count_of(body, "</parameter>")) return Verdict::thinking;
    after = trim(buf_.substr(fe + 11));
    if (!final && kCallClose.starts_with(after)) return Verdict::need_more;  // </tool_call> still arriving
    return std::nullopt;
}

// A <tool_call> inside thinking is a call only when it is complete, names an offered tool and nothing but whitespace
// (and the closing </think>) follows to the end of the output. Anything else is thinking that mentions the tag. A
// call is judged only when the output ended (final); before that, need_more holds the text back.
Qwen3CoderParser::Verdict Qwen3CoderParser::judge_think_call(bool final, ToolCall& call) const {
    std::string body, after;
    if (const auto v = split_think_call(final, body, after)) return *v;
    if (after.starts_with(kThinkEnd)) after = trim(after.substr(kThinkEnd.size()));
    if (!after.empty()) return kThinkEnd.starts_with(after) && !final ? Verdict::need_more : Verdict::thinking;
    if (!final) return Verdict::need_more;
    call = parse_call(body);
    return !call.name.empty() && offers(call.name) ? Verdict::call : Verdict::thinking;
}

bool Qwen3CoderParser::step_think_call(std::vector<Event>& ev, bool final) {
    ToolCall c;
    switch (judge_think_call(final, c)) {
        case Verdict::need_more:
            return false;
        case Verdict::call:
            ev.push_back({Event::tool_call, {}, std::move(c)});
            buf_.clear();
            st_ = text;
            at_start_ = true;
            return false;
        case Verdict::thinking: {
            // The tag was only text of the thinking: give it back (with the whitespace before it) and go on after it
            const size_t cut = buf_.find(kCallOpen) + kCallOpen.size();
            std::string head = buf_.substr(0, cut);
            buf_.erase(0, cut);
            std::string rest = std::move(buf_);
            buf_ = std::move(head);
            if (at_start_) buf_ = trim(buf_), at_start_ = buf_.empty();
            if (!buf_.empty()) ev.push_back({Event::thinking, buf_, {}}), at_start_ = false;
            buf_ = std::move(rest);
            st_ = think;
            return true;
        }
    }
    return false;
}

void Qwen3CoderParser::pump(std::vector<Event>& ev, bool final) {
    while (true) {
        if (st_ == think) {
            if (!step_think(ev)) return;
        } else if (st_ == think_call) {
            if (!step_think_call(ev, final)) return;
        } else if (st_ == text) {
            const std::string tag = section_tag();
            const size_t p = tag.empty() ? std::string::npos : buf_.find(tag);
            if (p == std::string::npos) {
                flush_text(ev, false);
                return;
            }
            std::string rest = buf_.substr(p + tag.size());
            buf_.resize(p);
            flush_text(ev, true);
            buf_ = rest;
            st_ = call;
            at_start_ = true;
        } else {
            const size_t p = buf_.find("</tool_call>");
            if (p == std::string::npos) return;
            ToolCall c = parse_call(buf_.substr(0, p));
            if (c.name.empty()) {
                // As in finish(): a block without a name is no call; keep what the model wrote
                ev.push_back({Event::text, "<tool_call>" + buf_.substr(0, p) + "</tool_call>", {}});
            } else {
                ev.push_back({Event::tool_call, {}, std::move(c)});
            }
            buf_.erase(0, p + 12);
            st_ = text;
            at_start_ = true;
        }
    }
}

std::vector<OutputParser::Event> Qwen3CoderParser::feed(const std::string& piece) {
    std::vector<Event> ev;
    buf_ += piece;
    pump(ev, false);
    return ev;
}

std::vector<OutputParser::Event> Qwen3CoderParser::finish() {
    std::vector<Event> ev;
    if (st_ == think || st_ == think_call) pump(ev, true);
    if (st_ == call) {
        // Only a complete call counts at the end without </tool_call> (</function> seen, every parameter closed).
        // A truncated one (max_tokens, context full) would be written as a half file or half executed.
        const size_t fe = buf_.find("</function>");
        const std::string body = fe == std::string::npos ? std::string() : buf_.substr(0, fe);
        size_t open = 0, closed = 0;
        for (size_t p = 0; (p = body.find("<parameter=", p)) != std::string::npos; p++) open++;
        for (size_t p = 0; (p = body.find("</parameter>", p)) != std::string::npos; p++) closed++;
        ToolCall c = fe == std::string::npos || open != closed ? ToolCall{} : parse_call(body + "</function>");
        if (!c.name.empty())
            ev.push_back({Event::tool_call, {}, c});
        else
            truncated_ = true;
        buf_.clear();
    } else {
        flush_text(ev, true);
    }
    return ev;
}

ToolCall Qwen3CoderParser::parse_call(const std::string& body) const {
    const std::string b = trim(body);
    if (starts_with(b, "{")) return parse_json_call(b);
    ToolCall c;
    size_t prefix_len = 0;
    const size_t f = find_function_start(b, prefix_len);
    if (f == std::string::npos) return c;
    const size_t fe = b.find('>', f + prefix_len);
    if (fe == std::string::npos) return c;
    c.name = trim(b.substr(f + prefix_len, fe - f - prefix_len));
    parse_params(b, fe + 1, find_props(tools_, c.name), c);
    return c;
}

}  // namespace tona::server
