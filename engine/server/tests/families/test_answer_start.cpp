// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Where the answer of a model starts (ChatFormat::answer_start), for every chat format that ships: the prompt rendered
// with thinking off, plus the start, plus a one-letter answer must read like the format renders a finished
// conversation with that letter as the assistant's reply, up to the letter. A format that cannot say it (nullopt)
// is listed, and the judge stays off there instead of reading at a wrong place.
#include <cstdio>
#include <string>

#include "models/arch.h"
#include "models/chat/chat_format.h"

namespace {

using tona::ChatFamily;
using namespace tona::server;

int g_fail = 0;

void check(bool ok, const char* what, int family, const std::string& detail = {}) {
    if (ok) return;
    g_fail++;
    std::fprintf(stderr, "FAIL family %d: %s\n%s\n", family, what, detail.c_str());
}

void one_family(ChatFamily family) {
    const int f = static_cast<int>(family);
    const ChatFormat* fmt = nullptr;
    try {
        fmt = &chat_format(family);
    } catch (const std::exception&) {
        std::printf("family %d: no format in this build, skipped\n", f);
        return;
    }
    const std::optional<std::string> start = fmt->answer_start();
    if (!start) {
        std::printf("family %d: no answer start, the judge stays off\n", f);
        return;
    }
    const Message user{"user", "Sentence to sort", "", {}, ""};
    const Message reply{"assistant", "A", "", {}, ""};
    const json no_tools = json::array();
    const std::string prompt = render_chat(*fmt, {user}, no_tools, false) + *start;
    const std::string finished = render_chat(*fmt, {user, reply}, no_tools, false);
    const bool same = finished.compare(0, prompt.size(), prompt) == 0 && finished.size() > prompt.size() &&
                      finished[prompt.size()] == 'A';
    check(same, "the prompt with the answer start is not the start of a finished conversation", f,
          "prompt:   " + prompt + "\nfinished: " + finished);
}

}  // namespace

int main() {
    for (const ChatFamily family :
         {ChatFamily::Qwen3Coder, ChatFamily::Qwen35, ChatFamily::Qwen4, ChatFamily::Nemotron, ChatFamily::Inkling,
          ChatFamily::Kolibri, ChatFamily::Mistral3, ChatFamily::GraniteDocling})
        one_family(family);
    if (g_fail) return 1;
    std::printf("answer start tests passed\n");
    return 0;
}
