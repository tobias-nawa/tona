// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A sentence that shapes the answer to the question next to it is not a standing wish (#1642). What the code can decide
// without a model: the judge reads the sentence with its whole message, the message that asks something is known, and
// the pairs of one-off forms and lasting rules the judge stage scores are well formed in many languages.
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "context/memory/memory_filters.h"
#include "context/memory/memory_gate.h"
#include "context/memory/memory_judge_prompt.h"
#include "context/tests/memory_testkit.h"

namespace {

using namespace tona::context;
using namespace tona::context::memory_test;

struct Pair {
    std::string lang, expect, sentence, message;
};

std::vector<Pair> read_pairs(const std::string& dir) {
    std::ifstream in(dir + "/memory_oneoff_pairs.tsv");
    CHECK(in.good());
    std::vector<Pair> out;
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> f;
        std::istringstream ss(line);
        for (std::string part; std::getline(ss, part, '\t');) f.push_back(part);
        CHECK(f.size() == 4);
        out.push_back({f[0], f[1], f[2], f[3]});
    }
    return out;
}

void test_pairs(const std::string& dir) {
    const std::vector<Pair> pairs = read_pairs(dir);
    std::set<std::string> langs;
    size_t once = 0, lasting = 0;
    for (const Pair& p : pairs) {
        langs.insert(p.lang);
        (p.expect == "once" ? once : lasting)++;
        CHECK(p.expect == "once" || p.expect == "lasting");
        CHECK(p.message.contains(p.sentence));
        // The sentence reaches the judge as one of the message's sentences, with the message beside it
        const JudgeMessage m = judge_message(p.message);
        const auto sentences = judge_sentences(p.message);
        bool found = false;
        for (const std::string& s : sentences) found = found || s == p.sentence;
        if (!found) std::fprintf(stderr, "not offered to the judge: %s | %s\n", p.lang.c_str(), p.sentence.c_str());
        CHECK(found);
        if (p.message == p.sentence) {
            CHECK(m.context.empty());
        } else {
            CHECK(m.context.contains(p.sentence));
            const bool mark = p.message.contains('?') || p.message.contains("\xef\xbc\x9f");
            CHECK(m.asks == mark);
        }
        const std::string prompt = judge_prompt(p.sentence, m.context);
        CHECK(prompt.contains("Sentence: " + p.sentence + "\nAnswer (letter):"));
        CHECK(prompt.contains("The message it comes from") == !m.context.empty());
    }
    CHECK(pairs.size() >= 40 && langs.size() >= 8 && once >= 15 && lasting >= 15);
}

void test_message_without_a_second_sentence() {
    CHECK(judge_message("Always answer in German.").context.empty());
    CHECK(!judge_message("Always answer in German.").asks);
    CHECK(!judge_message("Fix the test. Keep it short.").asks);
    CHECK(judge_message("Fix the test. Keep it short.").context == "Fix the test. Keep it short.");
    // A message too long to show is judged without it
    const std::string filler(kJudgeContextChars, 'x');
    CHECK(judge_message("Why? " + filler + " Keep it short.").context.empty());
}

// The room for the message is counted in characters: a Japanese message as long as a Latin one still reaches the judge
void test_context_counts_characters() {
    std::string ja = "請求サービスはどのデータベースを使っていますか？";
    while (utf8_length(ja) < 500) ja += "あ";  // under the line cap of the pre-filter
    ja += "一言で答えてください。";
    CHECK(ja.size() > kJudgeContextChars);  // more bytes than the limit, fewer characters
    CHECK(!judge_message(ja).context.empty());
    std::string latin = "Which database does it use? ";
    while (latin.size() < 500) latin += "x";
    CHECK(!judge_message(latin + " Answer in one word.").context.empty());
}

// Question marks of other scripts end a sentence and mark a question
void test_question_marks_of_other_scripts() {
    CHECK(judge_message("請求サービスはどのデータベースを使っていますか？一言で答えてください。").asks);
    CHECK(judge_message("计费服务使用哪个数据库？请用一个词回答。").asks);
    CHECK(judge_message("ما قاعدة البيانات؟ أجب بكلمة واحدة.").asks);
    CHECK(own_sentences("今後は常に日本語で答えてください。テストを直してください。").size() == 2);
    CHECK(own_sentences("计费服务使用哪个数据库？请用一个词回答。").size() == 2);
}

// Text of the user that looks like a placeholder stays text
void test_placeholders_in_user_text() {
    const std::string p = judge_prompt("Use {{context}} here.", "Why {{text}}? Use {{context}} here.");
    CHECK(p.contains("Sentence: Use {{context}} here.\nAnswer (letter):"));
    CHECK(p.contains("Why {{text}}? Use {{context}} here.\n\nSentence:"));
    CHECK(judge_prompt("Always use tabs.") == judge_prompt("Always use tabs.", ""));
    CHECK(!judge_prompt("Always use tabs.").contains("The message it comes from"));
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc < 2) return 2;
    test_pairs(argv[1]);
    test_message_without_a_second_sentence();
    test_question_marks_of_other_scripts();
    test_context_counts_characters();
    test_placeholders_in_user_text();
    std::printf("memory one-off tests passed\n");
    return 0;
} catch (...) {
    return 2;
}
