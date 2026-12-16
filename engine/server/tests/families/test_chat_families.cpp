// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Properties every registered chat family must hold: a streaming parser never splits a UTF-8 sequence and loses no
// text, and every leading system message reaches the rendered prompt.
#include <cstdio>
#include <string>
#include <vector>

#include "models/chat/chat.h"
#include "models/chat/chat_format.h"
#include "testing/test_support.h"

using tona::server::ChatFormat;
using tona::server::json;
using tona::server::Message;
using tona::server::OutputParser;

namespace {

const std::vector<tona::ChatFamily> kFamilies = {
    tona::ChatFamily::Qwen3Coder, tona::ChatFamily::Qwen35,         tona::ChatFamily::Qwen4,
    tona::ChatFamily::Nemotron,   tona::ChatFamily::Inkling,        tona::ChatFamily::Kolibri,
    tona::ChatFamily::Mistral3,   tona::ChatFamily::GraniteDocling,
};

// Byte offsets of the code points in s
std::vector<size_t> code_points(const std::string& s) {
    std::vector<size_t> out;
    for (size_t i = 0; i < s.size(); ++i)
        if ((static_cast<unsigned char>(s[i]) & 0xC0) != 0x80) out.push_back(i);
    out.push_back(s.size());
    return out;
}

bool valid_utf8(const std::string& s) {
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        const size_t n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (n == 0 || i + n > s.size()) return false;
        for (size_t k = 1; k < n; ++k)
            if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) return false;
        i += n;
    }
    return true;
}

// Streams text in pieces of `step` code points; returns false and names the problem on a bad delta or lost text.
bool stream_ok(const ChatFormat& fmt, const std::string& text, bool thinking, size_t step, const json& tools) {
    const auto parser = fmt.make_parser(thinking, tools);
    const std::vector<size_t> cps = code_points(text);
    std::string all;
    bool ok = true;
    auto take = [&](const std::vector<OutputParser::Event>& events) {
        for (const auto& e : events) {
            if (e.kind == OutputParser::Event::tool_call) continue;
            if (!valid_utf8(e.delta)) ok = false;
            all += e.delta;
        }
    };
    for (size_t i = 0; i + 1 < cps.size(); i += step)
        take(parser->feed(text.substr(cps[i], cps[std::min(i + step, cps.size() - 1)] - cps[i])));
    take(parser->finish());
    return ok && all == text;
}

void test_parsers_keep_utf8_whole() {
    const std::vector<std::string> samples = {
        "Hello, world. [not a tag] done",
        "Gr\xC3\xBC\xC3\x9F"
        "e aus K\xC3\xB6ln, \xC3\xA7"
        "a va [bien]",
        "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E\xE3\x81\xAE\xE3\x83\x86\xE3\x82\xB9\xE3\x83\x88 [TOOL x "
        "\xE4\xB8\xAD\xE6\x96\x87",
        "\xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82 \xD0\xBC\xD0\xB8\xD1\x80 \xF0\x9F\x99\x82 emoji [TOOL_CALL] "
        "\xF0\x9F\x8E\x89",
    };
    const json no_tools = json::array();
    for (const tona::ChatFamily fam : kFamilies) {
        const ChatFormat& fmt = tona::server::chat_format(fam);
        for (const std::string& s : samples)
            for (const bool thinking : {false, true})
                for (size_t step = 1; step <= 7; ++step) {
                    if (!stream_ok(fmt, s, thinking, step, no_tools))
                        std::printf("family %d thinking %d step %zu: %s\n", static_cast<int>(fam), thinking, step,
                                    s.c_str());
                    EXPECT(stream_ok(fmt, s, thinking, step, no_tools));
                }
    }
}

void test_every_leading_system_message_is_rendered() {
    const std::vector<Message> msgs = {{"system", "FIRST-RULE-\xC3\xA9", "", {}, ""},
                                       {"system", "SECOND-RULE", "", {}, ""},
                                       {"user", "hello", "", {}, ""}};
    for (const tona::ChatFamily fam : kFamilies) {
        const ChatFormat& fmt = tona::server::chat_format(fam);
        for (const bool thinking : {false, true}) {
            const std::string out = tona::server::render_chat(fmt, msgs, json::array(), thinking);
            if (!out.contains("FIRST-RULE-\xC3\xA9") || !out.contains("SECOND-RULE"))
                std::printf("family %d drops a leading system message\n", static_cast<int>(fam));
            EXPECT(out.contains("FIRST-RULE-\xC3\xA9") && out.contains("SECOND-RULE"));
        }
    }
}

// Tool arguments reach both APIs as objects: whatever a parser produced for an array, number, null or string
// argument, ToolCall::object_args yields an object, and an object passes through unchanged
void test_tool_arguments_are_objects() {
    const std::vector<std::string> bad = {"[1, 2]", "7", "null", "\"text\"", "true", "{\"a\": 1}"};
    for (const tona::ChatFamily fam : kFamilies) {
        const ChatFormat& fmt = tona::server::chat_format(fam);
        for (const std::string& a : bad) {
            const std::string text = "<tool_call>{\"name\": \"f\", \"arguments\": " + a + "}</tool_call>";
            const auto parser = fmt.make_parser(false, json::array());
            std::vector<OutputParser::Event> events = parser->feed(text);
            for (auto& e : parser->finish()) events.push_back(std::move(e));
            for (const auto& e : events) {
                if (e.kind != OutputParser::Event::tool_call) continue;
                EXPECT(e.call.object_args().is_object());
                if (!e.call.args.is_object())
                    std::printf("family %d keeps non-object arguments %s\n", static_cast<int>(fam), a.c_str());
                EXPECT(e.call.args.is_object());
            }
        }
    }
    for (const json& v : {json::array({1}), json(7), json(nullptr), json("s")}) {
        tona::server::ToolCall c;
        c.args = v;
        EXPECT(c.object_args() == json::object());
    }
    tona::server::ToolCall c;
    c.args = {{"k", 1}};
    EXPECT(c.object_args() == c.args);
}

}  // namespace

int main() {
    return tona::test::run("test_chat_families", [] {
        test_parsers_keep_utf8_whole();
        test_every_leading_system_message_is_rendered();
        test_tool_arguments_are_objects();
    });
}
