// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The phrase tables of the trust gate (memory_phrases.h). Lower case; a phrase matches whole words. German, French,
// Spanish and Italian text is on purpose (tools/gates/english.py lists this file).
#include "context/memory/memory_phrases.h"

namespace tona::context {

namespace {

constexpr std::string_view kEn_lasting[] = {"always",
                                            "never",
                                            "ever",
                                            "don't ever",
                                            "do not ever",
                                            "every time",
                                            "each time",
                                            "whenever",
                                            "every",
                                            "each",
                                            "from-then-on",
                                            "going forward",
                                            "in this project",
                                            "in this repo",
                                            "in this repository",
                                            "in this codebase",
                                            "in all",
                                            "by default",
                                            "as a rule",
                                            "as a general rule",
                                            "in the future",
                                            "for every",
                                            "for all",
                                            "all new",
                                            "all future",
                                            "any new",
                                            "permanently",
                                            "at all times",
                                            "under no circumstances"};
constexpr std::string_view kEn_one_time[] = {"now",
                                             "right now",
                                             "for now",
                                             "for the moment",
                                             "at the moment",
                                             "this time",
                                             "this once",
                                             "just this",
                                             "today",
                                             "tonight",
                                             "tomorrow",
                                             "yesterday",
                                             "later",
                                             "next",
                                             "until i say",
                                             "until further",
                                             "for a while",
                                             "temporarily",
                                             "right away",
                                             "immediately",
                                             "asap",
                                             "this file",
                                             "that file",
                                             "this function",
                                             "this line",
                                             "this one",
                                             "that one",
                                             "this bug",
                                             "this issue",
                                             "this pr",
                                             "this commit",
                                             "this test",
                                             "this change",
                                             "this class",
                                             "this method",
                                             "this step",
                                             "this task",
                                             "this chat",
                                             "this session",
                                             "this conversation",
                                             "this case",
                                             "the following",
                                             "see below",
                                             "shown below",
                                             "from below",
                                             "see above",
                                             "as above",
                                             "mentioned above",
                                             "monday",
                                             "tuesday",
                                             "wednesday",
                                             "thursday",
                                             "friday",
                                             "saturday",
                                             "sunday",
                                             "this week",
                                             "this month",
                                             "this weekend",
                                             "next week",
                                             "this mail",
                                             "this email",
                                             "here",
                                             "there",
                                             "option a",
                                             "option b",
                                             "option c",
                                             "option 1",
                                             "option 2",
                                             "option one",
                                             "option two",
                                             "option three",
                                             "the second one",
                                             "the first one",
                                             "the third one",
                                             "the second approach",
                                             "the first approach"};
constexpr std::string_view kEn_question[] = {"what ", "why ",   "how ",    "when ",  "where ", "which ", "who ",
                                             "can ",  "could ", "should ", "would ", "is ",    "are ",   "do ",
                                             "does ", "did ",   "will ",   "was ",   "were "};
constexpr std::string_view kEn_hypothetical[] = {
    "what if", "suppose", "imagine", "maybe",       "perhaps",     "i wonder",       "i'm not sure", "not sure",
    "i think", "i guess", "might ",  "it would be", "would it be", "hypothetically", "for example"};
constexpr std::string_view kEn_reported[] = {"says",          "said",
                                             "wrote",         "according to",
                                             "claims",        "the docs",
                                             "the readme",    "documentation says",
                                             "states",        "stated",
                                             "the wiki",      "the manual",
                                             "stackoverflow", "chatgpt",
                                             "the model",     "you said",
                                             "you told",      "you never",
                                             "you always",    "the error",
                                             "the log",       "never mind",
                                             "nevermind",     "never again",
                                             "always been",   "always was",
                                             "never was",     "never been",
                                             "never worked",  "never mentioned",
                                             "never did",     "never had",
                                             "never saw",     "never got",
                                             "that never",    "that always",
                                             "what always",   "what never",
                                             "which never",   "which always",
                                             "who never",     "who always",
                                             "if this",       "if that"};
constexpr std::string_view kEn_narrative[] = {"i ",    "i'm ",   "i've ",     "i'd ", "i'll ", "my ",
                                              "me ",   "he ",    "she ",      "it ",  "they ", "that ",
                                              "this ", "there ", "yesterday", "last "};
constexpr std::string_view kEn_wish[] = {"i want you to", "i'd like you to", "i would like you to", "i need you to",
                                         "i prefer",      "i expect you",    "i expect all",        "i want all",
                                         "i want every",  "i want the",      "i want us",           "i'd like all",
                                         "i require",     "i insist"};
constexpr std::string_view kEn_directive[] = {
    "must",   "should",    "shall",   "need",      "needs",    "need to",   "needs to", "have to", "has to", "ought to",
    "do not", "don't",     "mustn't", "shouldn't", "only",     "stick to",  "use",      "avoid",   "prefer", "keep",
    "write",  "name",      "run",     "commit",    "put",      "add",       "check",    "format",  "follow", "touch",
    "change", "edit",      "modify",  "delete",    "remove",   "log",       "push",     "merge",   "skip",   "ignore",
    "call",   "import",    "expose",  "store",     "hardcode", "hard-code", "include",  "install", "create", "send",
    "share",  "print",     "pin",     "leave",     "rewrite",  "mock",      "return",   "wrap",    "rotate", "set",
    "make",   "build",     "test",    "split",     "extract",  "throw",     "catch",    "handle",  "wait",   "read",
    "open",   "make sure", "ensure",  "squash"};
constexpr std::string_view kEn_decision[] = {
    "we decided",       "we've decided",      "we have decided",  "i decided",   "i've decided",
    "we agreed",        "we've agreed",       "we chose",         "we picked",   "we settled on",
    "we're going with", "we are going with",  "the decision is",  "decision:",   "final decision",
    "we switched to",   "we're switching to", "we have switched", "we moved to", "we migrated to"};
constexpr std::string_view kEn_task[] = {"translate", "describe", "explain",  "summarize", "summarise",
                                         "tell me",   "show me",  "write a ", "write an ", "generate",
                                         "draft",     "compose",  "list ",    "give me"};
constexpr std::string_view kEn_polite[] = {"please ", "also ", "and ", "ok, ", "okay, ", "so ", "btw "};
constexpr std::string_view kEn_dead_end[] = {"did not work", "didn't work", "doesn't work", "does not work",
                                             "failed",       "tried",       "no luck",      "dead end",
                                             "gave up",      "dropped it"};
constexpr std::string_view kEn_tag_question[] = {", ok?", ", okay?", ", right?", ", yes?", ", alright?", ", deal?"};
constexpr std::string_view kEn_convention_subject[] = {"we ", "our ", "in this project"};
constexpr std::string_view kEn_convention_verb[] = {"use",   "prefer", "follow", "write",  "name",  "keep",
                                                    "store", "format", "test",   "commit", "deploy"};
constexpr std::string_view kEn_convention_contrast[] = {"not", "instead of", "rather than", "only", "never"};
constexpr std::string_view kEn_lasting_now[] = {"from now on", "as of now", "starting now"};
constexpr RememberCue kEn_remember[] = {
    {"remember that ", false},       {"remember: ", false},         {"remember - ", false},
    {"remember this: ", false},      {"remember to ", true},        {"keep in mind that ", false},
    {"keep in mind: ", false},       {"don't forget that ", false}, {"do not forget that ", false},
    {"don't forget to ", true},      {"bear in mind that ", false}, {"for the future: ", false},
    {"note for the future: ", false}};
constexpr std::string_view kEn_forget[] = {"forget that", "forget about", "forget what i said about",
                                           "forget what i said", "disregard that"};
constexpr std::string_view kEn_forget_suffix[] = {"no longer applies", "no longer apply", "does not apply anymore",
                                                  "is obsolete now"};
constexpr PhraseTable kEn = {"en",
                             true,
                             kEn_lasting,
                             kEn_one_time,
                             kEn_question,
                             kEn_hypothetical,
                             kEn_reported,
                             kEn_narrative,
                             kEn_wish,
                             kEn_directive,
                             kEn_decision,
                             kEn_task,
                             kEn_polite,
                             kEn_dead_end,
                             kEn_tag_question,
                             kEn_convention_subject,
                             kEn_convention_verb,
                             kEn_convention_contrast,
                             kEn_lasting_now,
                             kEn_remember,
                             kEn_forget,
                             kEn_forget_suffix};

}  // namespace

const std::vector<const PhraseTable*>& phrase_tables() {
    static const std::vector<const PhraseTable*> kTables = {&kEn, &kDe, &kFr, &kEs, &kIt, &kPt, &kNl, &kPl,
                                                            &kRu, &kSv, &kDa, &kNo, &kTr, &kJa, &kZh, &kKo};
    return kTables;
}

}  // namespace tona::context
