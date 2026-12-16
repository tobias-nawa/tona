// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Kolibri chat format: the system block, the generation prompt, history without thinking, and the parser (the model's
// own <think>, JSON tool calls) fed in one piece and character by character. The byte-equal check against the GGUF's
// template is tests/chat_vs_jinja.py.
#include <cstdio>
#include <string>

#include "models/chat/chat.h"
#include "models/chat/chat_format.h"

using tona::server::json;
using tona::server::Message;
using tona::server::OutputParser;

static int g_fail = 0;

static void expect(const char* what, bool ok) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        g_fail++;
    }
}

static const tona::server::ChatFormat& fmt() { return tona::server::chat_format(tona::ChatFamily::Kolibri); }

static std::string render(const std::vector<Message>& m, bool thinking, const std::string& effort = "high") {
    return tona::server::render_chat(fmt(), m, json::array(), thinking, effort);
}

static void test_render() {
    const std::string on = render({{"user", "Hallo", "", {}}}, true);
    expect("thinking on: the prompt ends after assistant", on.ends_with("<|im_start|>assistant\n"));
    expect("system block starts the prompt",
           on.starts_with("<|im_start|>system\n# Reasoning effort\n\nReasoning effort is set to high."));
    const std::string off = render({{"user", "Hallo", "", {}}}, false);
    expect("thinking off closes an empty block", off.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    expect("thinking off says so", off.contains("Reasoning is disabled."));
    const std::string_view suf = fmt().ephemeral_suffix();
    expect("ephemeral suffix matches empty think block", suf == "<think>\n\n</think>\n\n");
    const std::string turn2_off =
        render({{"user", "Hallo", "", {}}, {"assistant", "OK", "", {}}, {"user", "Next", "", {}}}, false);
    expect("turn 1 minus ephemeral suffix is exact prefix of turn 2",
           turn2_off.starts_with(off.substr(0, off.size() - suf.size())));
    expect("low effort", render({{"user", "x", "", {}}}, true, "low").contains("effort is set to low."));
    const std::string hist =
        render({{"user", "a", "", {}}, {"assistant", "\n\nB", "denken", {}}, {"user", "c", "", {}}}, true);
    expect("history answers before the last query keep no thinking",
           hist.contains("<|im_start|>assistant\nB<|im_end|>"));
    const std::string last =
        render({{"user", "a", "", {}}, {"assistant", "B", "denken", {{"", "f", json::object({{"x", 1}})}}}}, true);
    expect("an answer after the last query keeps it",
           last.contains("<|im_start|>assistant\n<think>\ndenken\n</think>\n\nB\n<tool_call>\n{\"name\": \"f\", "
                         "\"arguments\": {\"x\": 1}}\n</tool_call><|im_end|>\n"));
}

struct Result {
    std::string thinking, text;
    std::vector<tona::server::ToolCall> calls;
};

static Result run(const std::string& out, bool thinking, size_t step) {
    const json tools = json::parse(R"([{"type":"function","function":{"name":"x"}}])");
    const auto parser = fmt().make_parser(thinking, tools);
    Result r;
    auto take = [&](const std::vector<OutputParser::Event>& ev) {
        for (const auto& e : ev) {
            if (e.kind == OutputParser::Event::thinking)
                r.thinking += e.delta;
            else if (e.kind == OutputParser::Event::text)
                r.text += e.delta;
            else
                r.calls.push_back(e.call);
        }
    };
    for (size_t i = 0; i < out.size(); i += step) take(parser->feed(out.substr(i, step)));
    take(parser->finish());
    return r;
}

static void test_parser() {
    const std::string out =
        "<think>\nPlan\n</think>\n\nIch rufe auf.\n<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": "
        "1}}\n</tool_call>";
    for (size_t step : {size_t(1), size_t(3), out.size()}) {
        const Result r = run(out, true, step);
        expect("thinking text", r.thinking == "Plan");
        expect("answer text", r.text == "Ich rufe auf.");
        expect("one JSON call", r.calls.size() == 1 && r.calls[0].name == "f" && r.calls[0].args["a"] == 1);
    }
    const Result plain = run("\n\nNur Text.", false, 2);
    expect("thinking off: text only", plain.thinking.empty() && plain.text == "Nur Text.");
    const Result no_open = run("Antwort ohne Denkblock", true, 4);
    expect("no <think> from the model: not dropped", no_open.thinking + no_open.text == "Antwort ohne Denkblock");
}

static void test_forced_call() {
    expect("forced call is JSON", fmt().forced_call("f") == "<tool_call>\n{\"name\": \"f\", \"arguments\": ");
    expect("any call opens the name", fmt().forced_call("") == "<tool_call>\n{\"name\": \"");
    // The server feeds the forced prefix to the parser before the model's continuation
    const Result named = run(fmt().forced_call("f") + "{\"a\": 1}}\n</tool_call>", false, 3);
    expect("forced named call keeps its arguments",
           named.calls.size() == 1 && named.calls[0].name == "f" && named.calls[0].args["a"] == 1);
    const Result any = run(fmt().forced_call("") + "g\", \"arguments\": {\"b\": 2}}\n</tool_call>", false, 1);
    expect("forced any call", any.calls.size() == 1 && any.calls[0].name == "g" && any.calls[0].args["b"] == 2);
}

int main() {
    try {
        test_render();
        test_parser();
        test_forced_call();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: exception: %s\n", e.what());
        return 1;
    }
    if (g_fail) return 1;
    std::printf("kolibri chat: all cases equal\n");
    return 0;
}
