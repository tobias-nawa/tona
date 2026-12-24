// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Parser of the Inkling output: blocks of  <|message_model|> [NAME] <|content_...|> body <|end_message|>  with the
// content kinds thinking, text (also tool error and text call) and invoke_tool_json, then
// <|content_model_end_sampling|>. Block bodies are not trimmed (the model card's response template says strip: false).
#include <algorithm>
#include <array>
#include <string_view>

#include "base/json_safe.h"
#include "models/inkling/chat/chat_inkling.h"

namespace tona::server {

namespace {

constexpr std::string_view kHeader = "<|message_model|>", kEnd = "<|end_message|>",
                           kStop = "<|content_model_end_sampling|>";

enum class Kind { thinking, text, call };

struct ContentTag {
    std::string_view tag;
    Kind kind;
};
constexpr std::array<ContentTag, 5> kContent = {{{"<|content_thinking|>", Kind::thinking},
                                                 {"<|content_text|>", Kind::text},
                                                 {"<|content_tool_error|>", Kind::text},
                                                 {"<|content_invoke_tool_text|>", Kind::text},
                                                 {"<|content_invoke_tool_json|>", Kind::call}}};

// Length of the longest tail of s that is the start of one of the tags (it may still become one)
size_t partial_tag(const std::string& s) {
    size_t keep = 0;
    auto test = [&](std::string_view tag) {
        for (size_t k = std::min(tag.size() - 1, s.size()); k > keep; k--)
            if (std::string_view(s).substr(s.size() - k) == tag.substr(0, k)) {
                keep = k;
                break;
            }
    };
    test(kHeader), test(kEnd), test(kStop);
    for (const ContentTag& c : kContent) test(c.tag);
    return keep;
}

class InklingParser final : public OutputParser {
public:
    std::vector<Event> feed(const std::string& piece) override {
        std::vector<Event> ev;
        buf_ += piece;
        while (step(ev)) {
        }
        return ev;
    }

    std::vector<Event> finish() override {
        std::vector<Event> ev;
        while (step(ev)) {
        }
        if (st_ == State::body && kind_ == Kind::call) {
            // A call counts without <|end_message|> only when its JSON is complete
            if (!emit_call(ev)) truncated_ = true;
        } else if (st_ == State::body || st_ == State::outside) {
            emit_text(ev, buf_.size());
        }
        buf_.clear();
        return ev;
    }

    bool truncated() const override { return truncated_; }

private:
    enum class State { outside, header, body } st_ = State::outside;
    Kind kind_ = Kind::text;
    std::string buf_, name_;
    bool truncated_ = false;

    void emit_text(std::vector<Event>& ev, size_t n) {
        if (n == 0) return;
        const bool think = st_ == State::body && kind_ == Kind::thinking;
        ev.push_back({think ? Event::thinking : Event::text, buf_.substr(0, n), {}});
        buf_.erase(0, n);
    }

    bool step(std::vector<Event>& ev) {
        switch (st_) {
            case State::outside:
                return outside(ev);
            case State::header:
                return header();
            case State::body:
                return body(ev);
        }
        return false;
    }

    // Between blocks: only the header starts one; text before it (a model without header) is text
    bool outside(std::vector<Event>& ev) {
        const size_t h = buf_.find(kHeader), s = buf_.find(kStop);
        if (h == std::string::npos && s == std::string::npos) {
            emit_text(ev, buf_.size() - partial_tag(buf_));
            return false;
        }
        const bool is_header = h < s;
        const size_t at = is_header ? h : s;
        emit_text(ev, at);
        buf_.erase(0, (is_header ? kHeader : kStop).size());
        if (is_header) st_ = State::header, name_.clear();
        return true;
    }

    // After the header: an optional name, then the content tag that says what the block is
    bool header() {
        size_t at = std::string::npos;
        const ContentTag* tag = nullptr;
        for (const ContentTag& c : kContent)
            if (const size_t p = buf_.find(c.tag); p < at) at = p, tag = &c;
        if (!tag) return false;
        name_ = buf_.substr(0, at);
        buf_.erase(0, at + tag->tag.size());
        st_ = State::body, kind_ = tag->kind;
        return true;
    }

    bool body(std::vector<Event>& ev) {
        const size_t e = buf_.find(kEnd), s = buf_.find(kStop);
        const size_t at = std::min(e, s);
        // A new block header inside an unclosed thinking block ends it: the model went on with a block of its own (a
        // tool call, after thinking) without closing the first one. The block that follows parses as usual.
        if (kind_ == Kind::thinking) {
            const size_t h = buf_.find(kHeader);
            if (h < at) {
                emit_text(ev, h);
                st_ = State::outside;
                return true;
            }
        }
        if (kind_ == Kind::call) {
            if (at == std::string::npos) return false;
            if (!emit_call_up_to(ev, at)) truncated_ = true;
            buf_.erase(0, at + (e < s ? kEnd : kStop).size());
            st_ = State::outside;
            return true;
        }
        if (at == std::string::npos) {
            emit_text(ev, buf_.size() - partial_tag(buf_));
            return false;
        }
        emit_text(ev, at);
        buf_.erase(0, (e < s ? kEnd : kStop).size());
        st_ = State::outside;
        return true;
    }

    bool emit_call(std::vector<Event>& ev) { return emit_call_up_to(ev, buf_.size()); }

    // {"name": ..., "args": {...}}; the name in the JSON wins over the one in the header
    bool emit_call_up_to(std::vector<Event>& ev, size_t n) {
        const json j = tona::safe_json_parse<json>(std::string_view(buf_).substr(0, n));
        if (!j.is_object()) return false;
        ToolCall c;
        c.name = j.contains("name") && j["name"].is_string() ? j["name"].get<std::string>() : name_;
        if (c.name.empty()) return false;
        if (j.contains("args")) {
            const json& a = j["args"];
            c.args = a.is_string() ? tona::safe_json_parse<json>(a.get<std::string>()) : a;
            if (!c.args.is_object()) c.args = json::object();
        }
        ev.push_back({Event::tool_call, {}, std::move(c)});
        return true;
    }
};

}  // namespace

std::unique_ptr<OutputParser> make_inkling_parser() { return std::make_unique<InklingParser>(); }

}  // namespace tona::server
