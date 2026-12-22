// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A tool call the model writes before it closes its thinking block, per chat format: a complete call to an offered
// tool that ends the output reaches the client as a call; text that only mentions a tag, a call that something follows,
// an unknown tool, a truncated call and a request without tools stay thinking or text. Streaming in pieces of any size
// gives the same result as one piece.
#include <array>
#include <string>
#include <vector>

#include "models/chat/chat.h"
#include "models/chat/chat_format.h"
#include "testing/test_support.h"

using tona::server::json;
using tona::server::OutputParser;

namespace {

struct Result {
    std::string thinking, text;
    std::vector<tona::server::ToolCall> calls;
};

json tools_of(const char* name) {
    return json::array({{{"type", "function"}, {"function", {{"name", name}, {"parameters", json::object()}}}}});
}

Result run(tona::ChatFamily family, bool thinking, const json& tools, const std::string& out, size_t step) {
    const auto parser = tona::server::chat_format(family).make_parser(thinking, tools);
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

constexpr std::array kSteps = {size_t{1}, size_t{3}, size_t{7}, size_t{4096}};

// The Qwen parser serves these families; Kolibri wraps it and writes its calls as JSON
struct Qwenish {
    tona::ChatFamily family;
    std::string open;  // what the model writes before its thinking (Kolibri opens the block itself)
    std::string call;  // a complete call to f with the argument a = "1"
};

std::vector<Qwenish> qwenish() {
    const std::string xml = "<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>";
    const std::string js = "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": \"1\"}}\n</tool_call>";
    return {{tona::ChatFamily::Qwen3Coder, "", xml},
            {tona::ChatFamily::Qwen35, "", xml},
            {tona::ChatFamily::Qwen4, "", xml},
            {tona::ChatFamily::Nemotron, "", xml},
            {tona::ChatFamily::Kolibri, "<think>\n", js}};
}

void test_call_at_the_end_of_thinking() {
    for (const Qwenish& f : qwenish())
        for (const size_t step : kSteps) {
            for (const std::string tail : {"", "\n", "\n</think>", "\n</think>\n\n"}) {
                const Result r = run(f.family, true, tools_of("f"), f.open + "plan\n" + f.call + tail, step);
                EXPECT(r.calls.size() == 1 && r.calls[0].name == "f" && r.calls[0].args["a"] == "1");
                EXPECT(r.thinking == "plan" && r.text.empty());
            }
            // A call without </tool_call> that is complete up to </function> counts at the end, as in the text state
            const Result open =
                run(f.family, true, tools_of("f"), f.open + "plan\n<tool_call>\n<function=f>\n</function>\n", step);
            if (f.family != tona::ChatFamily::Kolibri) EXPECT(open.calls.size() == 1 && open.thinking == "plan");
        }
}

void test_text_that_only_mentions_a_tag_stays_thinking() {
    for (const Qwenish& f : qwenish())
        for (const size_t step : kSteps) {
            const Result mention =
                run(f.family, true, tools_of("f"), f.open + "use <tool_call> later\n</think>\nanswer", step);
            EXPECT(mention.calls.empty() && mention.thinking == "use <tool_call> later" && mention.text == "answer");
            const Result at_end = run(f.family, true, tools_of("f"), f.open + "use <tool_call>", step);
            EXPECT(at_end.calls.empty() && at_end.thinking == "use <tool_call>");
            const Result spaced =
                run(f.family, true, tools_of("f"), f.open + "use  \n <tool_call> x </think>\nok", step);
            EXPECT(spaced.calls.empty() && spaced.thinking == "use  \n <tool_call> x" && spaced.text == "ok");
            const Result more =
                run(f.family, true, tools_of("f"), f.open + "plan\n" + f.call + " but wait\n</think>\nok", step);
            EXPECT(more.calls.empty() && more.thinking == "plan\n" + f.call + " but wait" && more.text == "ok");
            const Result answer =
                run(f.family, true, tools_of("f"), f.open + "plan\n" + f.call + "\n</think>\n\ndone", step);
            EXPECT(answer.calls.empty() && answer.thinking == "plan\n" + f.call && answer.text == "done");
        }
}

void test_no_call_for_an_unknown_tool_a_truncated_call_or_no_tools() {
    for (const Qwenish& f : qwenish())
        for (const size_t step : kSteps) {
            const std::string out = f.open + "plan\n" + f.call;
            const Result other = run(f.family, true, tools_of("g"), out, step);
            EXPECT(other.calls.empty() && other.thinking == "plan\n" + f.call);
            const Result none = run(f.family, true, json::array(), out, step);
            EXPECT(none.calls.empty() && none.thinking == "plan\n" + f.call);
            const std::string cut = f.open + "plan\n" + f.call.substr(0, f.call.size() - 20);
            const Result trunc = run(f.family, true, tools_of("f"), cut, step);
            EXPECT(trunc.calls.empty() && trunc.thinking == "plan\n" + f.call.substr(0, f.call.size() - 20));
        }
}

void test_inkling_block_header_ends_unclosed_thinking() {
    const std::string call =
        R"(<|message_model|>f<|content_invoke_tool_json|>{"name": "f", "args": {"a": "1"}}<|end_message|>)";
    for (const size_t step : kSteps) {
        const Result r =
            run(tona::ChatFamily::Inkling, true, tools_of("f"),
                "<|message_model|><|content_thinking|>plan\n" + call + "<|content_model_end_sampling|>", step);
        EXPECT(r.calls.size() == 1 && r.calls[0].name == "f" && r.thinking == "plan\n" && r.text.empty());
        // The tag of a call block inside the thinking text is only text
        const Result m = run(tona::ChatFamily::Inkling, true, tools_of("f"),
                             "<|message_model|><|content_thinking|>use <|content_invoke_tool_json|> x<|end_message|>"
                             "<|message_model|><|content_text|>ok<|end_message|>",
                             step);
        EXPECT(m.calls.empty() && m.thinking == "use <|content_invoke_tool_json|> x" && m.text == "ok");
        const Result off = run(tona::ChatFamily::Inkling, true, json::array(),
                               "<|message_model|><|content_thinking|>plan\n" + call, step);
        EXPECT(off.calls.empty());
        const Result cut = run(tona::ChatFamily::Inkling, true, tools_of("f"),
                               "<|message_model|><|content_thinking|>plan\n<|message_model|>f<|content_invoke_tool_"
                               "json|>{\"name\": \"f\", \"ar",
                               step);
        EXPECT(cut.calls.empty() && cut.thinking == "plan\n");
    }
}

// [THINK]...[/THINK] is reasoning, as <think> is for the other families (tags dropped), in every chunking
void test_ministral_think_block_is_reasoning() {
    for (const size_t step : kSteps) {
        const auto m = tona::ChatFamily::Mistral3;
        const Result plain = run(m, true, tools_of("f"), "[THINK]plan[/THINK]answer", step);
        EXPECT(plain.thinking == "plan" && plain.text == "answer" && plain.calls.empty());
        const Result none = run(m, true, tools_of("f"), "answer only", step);
        EXPECT(none.thinking.empty() && none.text == "answer only");
        const Result brackets = run(m, true, tools_of("f"), "[THINK]a [x] [/y][/THINK]b [z]", step);
        EXPECT(brackets.thinking == "a [x] [/y]" && brackets.text == "b [z]");
        const Result unclosed = run(m, true, tools_of("f"), "[THINK]plan [", step);
        EXPECT(unclosed.thinking == "plan [" && unclosed.text.empty());
    }
}

void test_ministral_call_inside_an_open_think_block() {
    const std::string call = "[TOOL_CALLS]f[ARGS]{\"a\": \"1\"}";
    for (const size_t step : kSteps) {
        const auto m = tona::ChatFamily::Mistral3;
        const Result end = run(m, true, tools_of("f"), "[THINK]plan " + call, step);
        EXPECT(end.calls.size() == 1 && end.calls[0].args["a"] == "1" && end.thinking == "plan " && end.text.empty());
        const Result mention = run(m, true, tools_of("f"), "[THINK]maybe [TOOL_CALLS] later[/THINK]answer", step);
        EXPECT(mention.calls.empty() && mention.thinking == "maybe [TOOL_CALLS] later" && mention.text == "answer");
        const Result closed = run(m, true, tools_of("f"), "[THINK]plan[/THINK]" + call, step);
        EXPECT(closed.calls.size() == 1 && closed.thinking == "plan" && closed.text.empty());
        const Result unknown = run(m, true, tools_of("g"), "[THINK]plan " + call, step);
        EXPECT(unknown.calls.empty() && unknown.thinking == "plan " + call && unknown.text.empty());
        const Result off = run(m, true, json::array(), "[THINK]plan " + call, step);
        EXPECT(off.calls.empty());
        const Result cut = run(m, true, tools_of("f"), "[THINK]plan [TOOL_CALLS]f[ARGS]{\"a\": ", step);
        EXPECT(cut.calls.empty() && cut.thinking == "plan [TOOL_CALLS]f[ARGS]{\"a\": " && cut.text.empty());
    }
}

}  // namespace

int main() {
    return tona::test::run("test_chat_think_call", [] {
        test_call_at_the_end_of_thinking();
        test_text_that_only_mentions_a_tag_stays_thinking();
        test_no_call_for_an_unknown_tool_a_truncated_call_or_no_tools();
        test_inkling_block_header_ends_unclosed_thinking();
        test_ministral_think_block_is_reasoning();
        test_ministral_call_inside_an_open_think_block();
    });
}
