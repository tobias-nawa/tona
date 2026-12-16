// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Every chat format: when the request offered no tools (none given, or tool_choice none emptied them), the model's
// tool-call syntax must stay plain text and never reach the client as a structured call. Also: a block without a name
// is no call.
#include <cstdio>
#include <string>
#include <vector>

#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/api.h"
#include "testing/test_support.h"

using tona::server::json;
using tona::server::OutputParser;

namespace {

struct Out {
    std::string text;
    size_t calls = 0;
};

Out run(const tona::server::ChatFormat& f, const std::string& s, const json& tools, size_t step) {
    const auto p = f.make_parser(false, tools);
    Out o;
    auto take = [&](const std::vector<OutputParser::Event>& ev) {
        for (const auto& e : ev) {
            if (e.kind == OutputParser::Event::tool_call) ++o.calls;
            if (e.kind == OutputParser::Event::text) o.text += e.delta;
        }
    };
    for (size_t i = 0; i < s.size(); i += step) take(p->feed(s.substr(i, step)));
    take(p->finish());
    return o;
}

const char* kCall = "go\n<tool_call>\n<function=rm>\n<parameter=path>\n/\n</parameter>\n</function>\n</tool_call>";

void test_qwen_family_without_tools() {
    for (const auto fam : {tona::ChatFamily::Qwen3Coder, tona::ChatFamily::Nemotron}) {
        const auto& f = tona::server::chat_format(fam);
        for (const size_t step : {size_t{1}, size_t{1000}}) {
            for (const json& none : std::vector<json>{json::array(), json(nullptr)}) {
                const Out o = run(f, kCall, none, step);
                EXPECT(o.calls == 0);
                EXPECT(o.text.find("<tool_call>") != std::string::npos && o.text.find("rm") != std::string::npos);
            }
            const json tools = json::parse(R"([{"type":"function","function":{"name":"rm"}}])");
            EXPECT(run(f, kCall, tools, step).calls == 1);
            // A block without a name is no call, with tools offered either: the raw text stays
            const Out empty = run(f, "<tool_call>\n</tool_call>", tools, step);
            EXPECT(empty.calls == 0 && empty.text.find("<tool_call>") != std::string::npos);
        }
    }
}

// Formats whose parser has no tools state are wrapped; their call must come out as text. Mistral3 and Inkling write a
// call as the model's own special tokens, so a call is produced from the Mistral wire form here.
void test_wrapped_formats_without_tools() {
    const auto& f = tona::server::chat_format(tona::ChatFamily::Mistral3);
    const std::string call = "[TOOL_CALLS]rm[ARGS]{\"path\":\"/\"}";
    const json tools = json::parse(R"([{"type":"function","function":{"name":"rm"}}])");
    for (const size_t step : {size_t{1}, size_t{1000}}) {
        EXPECT(run(f, call, tools, step).calls == 1);
        const Out o = run(f, call, json::array(), step);
        EXPECT(o.calls == 0 && o.text.find("rm") != std::string::npos);
    }
}

}  // namespace

int main() {
    return tona::test::run("test_chat_no_tools", [] {
        test_qwen_family_without_tools();
        test_wrapped_formats_without_tools();
    });
}
