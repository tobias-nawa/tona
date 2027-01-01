// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The words of the trust gate, as data per language (#1642): what says "this lasts" (always, never, from now on), what
// ties a sentence to the chat that runs (now, this file, today), how a request to remember something starts, and how a
// decision is announced. All tables are checked at once, with no language detection, because people mix languages in
// one sentence ("merk dir: we always squash-merge"). A language without a table adds nothing from sentences; the app,
// `tona memory add` and the model's proposals still work for it.
//
// A table is added for a language by writing its lists; the gate code does not change. `explicit_active` says whether a
// sentence that asks to remember something in this language starts as sure (true only after 95% precision on a first
// unseen run) or as noted.
#pragma once

#include <span>
#include <string_view>
#include <vector>

namespace tona::context {

struct RememberCue {
    std::string_view text;  // lower case, with the blank or colon that ends it
    bool task;              // "remember to ...": a reminder for the task in hand unless it names a lasting habit
};

struct PhraseTable {
    const char* language;  // ISO 639-1
    bool explicit_active;
    std::span<const std::string_view> lasting;   // always, never, every time, from now on, in this project
    std::span<const std::string_view> one_time;  // now, today, this file, this time
    std::span<const std::string_view>
        question;  // words that open a question (a question mark counts in every language)
    std::span<const std::string_view> hypothetical;  // what if, maybe
    std::span<const std::string_view> reported;      // the docs say, according to, never mind
    std::span<const std::string_view> narrative;     // I, my, he, she at the start: a story, not a rule
    std::span<const std::string_view> wish;          // "I want you to": a first person start that is a request
    std::span<const std::string_view> directive;     // modals and imperative verbs
    std::span<const std::string_view> decision;      // we decided, we chose
    std::span<const std::string_view> task;          // translate, describe, write a: a request for a text
    std::span<const std::string_view> polite;        // please, also (stripped from the start)
    std::span<const std::string_view> dead_end;      // did not work, failed
    std::span<const std::string_view> tag_question;  // ", ok?" at the end (is no question about the content)
    std::span<const std::string_view> convention_subject;
    std::span<const std::string_view> convention_verb;
    std::span<const std::string_view> convention_contrast;
    std::span<const std::string_view> lasting_now;  // "from now on": the "now" that lasts
    std::span<const RememberCue> remember;
    std::span<const std::string_view> forget;         // "forget that": what follows names the entry, if anything does
    std::span<const std::string_view> forget_suffix;  // "... no longer applies": what comes before names it
};

// The tables of the languages, defined in memory_phrases.cpp, memory_phrases_more.cpp, memory_phrases_extra.cpp and
// memory_phrases_extra2.cpp.
extern const PhraseTable kDe, kFr, kEs, kIt, kPt, kNl, kPl, kRu, kSv, kDa, kNo, kTr, kJa, kZh, kKo;

// All 16 language tables checked by the gate.
const std::vector<const PhraseTable*>& phrase_tables();

}  // namespace tona::context
