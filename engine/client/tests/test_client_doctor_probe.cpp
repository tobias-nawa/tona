// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// tona doctor --answers: a model that answers right passes all five checks, wrong or missing answers fail the one they
// concern with the reason, a slow answer fails, and a server that is not there gives one line.
#include <map>
#include <stdexcept>
#include <string>

#include "client/commands/doctor_probe.h"
#include "testing/test_support.h"

using namespace tona::client;
using json = nlohmann::json;

namespace {

json text(const std::string& s) { return {{"choices", {{{"message", {{"role", "assistant"}, {"content", s}}}}}}}; }

json call(const std::string& name, const std::string& args) {
    return {{"choices",
             {{{"message",
                {{"role", "assistant"},
                 {"content", nullptr},
                 {"tool_calls", {{{"function", {{"name", name}, {"arguments", args}}}}}}}}}}}};
}

// The answers of a model that does it all right, by the name of the probe
std::map<std::string, json> good() {
    return {{"tool call", call("get_weather", R"({"city":"Paris"})")},
            {"json schema", text(R"({"name":"Ada Lovelace","age":36})")},
            {"computed answer", text("391")},
            {"fact from a text", text("4821")},
            {"form", text("pong\n")}};
}

std::vector<Check> run(const std::map<std::string, json>& answers, double step_s = 1.0, double limit_s = 60) {
    const std::vector<AnswerProbe> probes = answer_probes();
    size_t next = 0;
    double now = 0;
    const ChatCall chat = [&](const json&) {
        const auto it = answers.find(probes[next++].name);
        if (it == answers.end()) throw std::runtime_error("status 500");
        now += step_s;
        return it->second;
    };
    next = 0;
    return run_answer_checks(chat, [&] { return now; }, limit_s);
}

size_t failed(const std::vector<Check>& cs) {
    size_t n = 0;
    for (const Check& c : cs) n += !c.ok;
    return n;
}

}  // namespace

int main() {
    return tona::test::run("test_client_doctor_probe", [] {
        EXPECT(answer_probes().size() == 5);
        const auto ok = run(good());
        EXPECT(ok.size() == 5 && failed(ok) == 0);
        // Each wrong answer fails its own check and no other, with the reason
        const std::map<std::string, json> broken = {{"tool call", text("It is sunny in Paris.")},
                                                    {"json schema", text(R"({"name":"Ada","age":"36"})")},
                                                    {"computed answer", text("It is 401.")},
                                                    {"fact from a text", text("The code is 1234.")},
                                                    {"form", text("Sure! pong")}};
        for (const auto& [name, bad] : broken) {
            auto answers = good();
            answers[name] = bad;
            const auto cs = run(answers);
            EXPECT(failed(cs) == 1);
            for (const Check& c : cs) EXPECT(c.ok == (c.name != "answer: " + name) && (c.ok || !c.fix.empty()));
        }
        auto wrong_arg = good();
        wrong_arg["tool call"] = call("get_weather", R"({"city":"Berlin"})");
        EXPECT(failed(run(wrong_arg)) == 1);
        // 2 digits of 391 inside another number are not the answer
        auto inside = good();
        inside["computed answer"] = text("3910");
        EXPECT(failed(run(inside)) == 1);
        // A right answer after the limit is a failed check; the same answer within it passes
        EXPECT(failed(run(good(), 61, 60)) == 5 && failed(run(good(), 59, 60)) == 0);
        // The server is missing: one line, not five
        const auto none = run({});
        EXPECT(none.size() == 1 && !none[0].ok);
    });
}
