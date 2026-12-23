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

#include <initializer_list>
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
    std::initializer_list<std::string_view> lasting;   // always, never, every time, from now on, in this project
    std::initializer_list<std::string_view> one_time;  // now, today, this file, this time
    std::initializer_list<std::string_view>
        question;  // words that open a question (a question mark counts in every language)
    std::initializer_list<std::string_view> hypothetical;  // what if, maybe
    std::initializer_list<std::string_view> reported;      // the docs say, according to, never mind
    std::initializer_list<std::string_view> narrative;     // I, my, he, she at the start: a story, not a rule
    std::initializer_list<std::string_view> wish;          // "I want you to": a first person start that is a request
    std::initializer_list<std::string_view> directive;     // modals and imperative verbs
    std::initializer_list<std::string_view> decision;      // we decided, we chose
    std::initializer_list<std::string_view> task;          // translate, describe, write a: a request for a text
    std::initializer_list<std::string_view> polite;        // please, also (stripped from the start)
    std::initializer_list<std::string_view> dead_end;      // did not work, failed
    std::initializer_list<std::string_view> tag_question;  // ", ok?" at the end (is no question about the content)
    std::initializer_list<std::string_view> convention_subject;
    std::initializer_list<std::string_view> convention_verb;
    std::initializer_list<std::string_view> convention_contrast;
    std::initializer_list<std::string_view> lasting_now;  // "from now on": the "now" that lasts
    std::initializer_list<RememberCue> remember;
    std::initializer_list<std::string_view> forget;  // "forget that": what follows names the entry, if anything does
    std::initializer_list<std::string_view> forget_suffix;  // "... no longer applies": what comes before names it
};

// German, English, French, Spanish and Italian.
const std::vector<const PhraseTable*>& phrase_tables();

}  // namespace tona::context
