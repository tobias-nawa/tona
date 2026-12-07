// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The 'inkling2' tokenizer on the real vocabulary against token ids from the model's own tokenizer.json (Hugging Face
// `tokenizers`, written by tests/tokenizer_vs_hf.py --write-golden): code, German, emoji, contractions, digit groups,
// the chat tokens. Usage: test_inkling_tokens MODEL.gguf GOLDEN.json
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "gguf/gguf.h"
#include "gguf/tokenizer.h"
#include "testing/test_support.h"
#include "third_party/nlohmann/json.hpp"

namespace {

void check_golden(const tona::Tokenizer& tok, const nlohmann::json& golden) {
    int bad = 0;
    for (const auto& c : golden) {
        const std::string text = c["text"];
        const std::vector<int32_t> want = c["ids"].get<std::vector<int32_t>>();
        if (tok.encode(text) != want) {
            std::fprintf(stderr, "ids differ for %.60s\n", text.c_str());
            bad++;
        }
        // Everything but the control tokens in the text decodes back to the text
        if (!text.contains("<|") && tok.decode(want) != text) {
            std::fprintf(stderr, "round trip differs for %.60s\n", text.c_str());
            bad++;
        }
    }
    EXPECT(bad == 0);
    EXPECT(golden.size() > 50);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "Usage: test_inkling_tokens MODEL.gguf GOLDEN.json\n");
        return 2;
    }
    return tona::test::run("test_inkling_tokens", [&] {
        const tona::Gguf g(argv[1]);
        const tona::Tokenizer tok(g);
        std::ifstream f(argv[2]);
        check_golden(tok, nlohmann::json::parse(f));
        EXPECT(tok.find("<|message_user|>") == 200000);
        EXPECT(tok.eos() == 200006);
    });
}
