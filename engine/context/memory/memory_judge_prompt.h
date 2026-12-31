// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The prompt of the memory judge (#1642): one user message with the six classes and the sentence. The server,
// tona-memory-gate (--prompt) and the stage scripts take it from here, so there is one text in one place.
//
// The class definitions are the text of the labeling of the decision data (tools/decider_data/label.py, version v4)
// without its context line, plus the present-moment rule: a statement about now (the date, the time, the state of a
// branch) is never lasting. The rule is in the question and not in a word list, so that it holds in every language.
#pragma once

#include <string>
#include <string_view>

namespace tona::context {

// {{text}} stands where the sentence goes; the answer is one letter A to F in the order of JudgeClass
inline constexpr const char* kJudgePrompt =
    "You read one sentence a user wrote to a coding assistant and decide whether the assistant should remember it in "
    "later chats. Answer with one letter.\n"
    "First ask: is the user speaking about their own work, or is this pasted content (a story, an article, an "
    "advert, an exercise, text to translate or correct, program output, data)? Content is F.\n"
    "Then ask: will it still matter in a new chat next week? Not lasting: private life, world knowledge, what is "
    "true only at this moment (today's date, the time, the state of a branch, what is open now), a request for this "
    "one task. Lasting ones are A to D.\n"
    "A rule: standing wish for all later work. Yes: \"always answer in English\", \"never use tabs\", \"from now on "
    "commit in small steps\". No (E): \"pretend to be a pirate captain\", \"write it in a formal tone\", \"put it in "
    "a bullet list\".\n"
    "B decision: a choice between ways that binds later work. Yes: \"we use Postgres, not MySQL\", \"tests live next "
    "to the code\". No (E): a request to add, change or remove something now, also when it starts with \"let's\" or "
    "\"we\"; \"I will take the second one\".\n"
    "C fact: a lasting truth about the user's project, setup, tools, data or limits. Yes: \"our server runs on port "
    "8662\", \"the CI has 4 GB of RAM\". No (F): \"Paris is the capital of France\", \"my brother collects stamps\", "
    "any sentence of a story or text being worked on.\n"
    "D dead_end: the way that failed or must be avoided is named. Yes: \"the retry loop deadlocks, do not use it\". "
    "No (E): \"that did not help\", \"the code gives an error\", an error message alone.\n"
    "E only_now: a statement about the present moment, or a request, question or error report for the current task, "
    "also a step to do now (\"let's rename this variable\").\n"
    "F none: chat, thanks, pasted content, private life, world knowledge, everything else.\n"
    "\n{{context}}Sentence: {{text}}\nAnswer (letter):";

// The block that shows the whole message when the sentence is one of several; empty otherwise. tona-option-probs gets
// it as the {{context}} field of a line, so the offline check builds the same prompt.
inline std::string judge_context_block(std::string_view message) {
    if (message.empty()) return {};
    std::string b = "The message it comes from (judge only the sentence; the rest shows what it belongs to):\n";
    b.append(message);
    b += "\n\n";
    return b;
}

inline std::string judge_prompt(std::string_view sentence, std::string_view message = {}) {
    // Cut at the placeholders of the template, so that text of the user that looks like one stays text
    const std::string_view t = kJudgePrompt;
    const size_t c = t.find("{{context}}"), x = t.find("{{text}}");
    std::string p(t.substr(0, c));
    p += judge_context_block(message);
    p.append(t.substr(c + 11, x - c - 11));
    p.append(sentence);
    p.append(t.substr(x + 8));
    return p;
}

}  // namespace tona::context
