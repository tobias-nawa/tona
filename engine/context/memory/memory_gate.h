// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The trust gate of project memory (#1642): what may become an entry. Only the user's own words count. Tool output,
// file contents, web text, client reminders, code, quotes, tagged blocks and long pasted messages never do. Of the
// user's sentences only those that state a lasting rule or decision (or ask to remember something) pass; questions and
// one-time instructions for the current chat ("do not touch this file now") do not. Precision comes before recall: a
// missed rule is said again, a wrong one is read in every later chat.
#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "context/memory/memory_types.h"

namespace tona::context {

struct GateCandidate {
    MemoryKind kind = MemoryKind::Rule;
    std::string text;
    // The user asked to remember it ("remember that ..."): active at once. Otherwise the sentence was found by its
    // wording alone, and starts as active only while the measured precision allows it (kExtractedStartsActive).
    bool explicit_request = false;
    bool forget = false;   // "forget that": `text` holds the words that name the entry (maybe none), kind is unused
    std::string language;  // the table of the "remember" cue (empty for a sentence found by its wording)
    bool start_active = false;  // starts as sure: explicit, in a language that reached 95% (memory_phrases.h)
};

// Precision of the implicit extraction on the labeled set (engine/context/tests/data, measured by test_memory_gate):
// below 95% the found sentences are only noted (used when they match, worded as something the user said). Set from the
// measurement, not by hand.
inline constexpr bool kExtractedStartsActive = false;

// The sentences of a user message that are the user's own words: reminders, tagged blocks, code, quotes and pasted
// text are cut out. Empty for a long pasted message.
std::vector<std::string> own_sentences(std::string_view content);

// The words of a user message for matching notes to a request: as own_sentences, but a long message is clipped
// instead of dropped.
std::string user_words_for_query(std::string_view content, size_t max_bytes);

// The sentences of a user message that the judge looks at: the user's own sentences that could state something lasting
// (no question, long enough, no secret, no hidden characters, nothing that addresses the system), at most
// `kJudgeMaxPerMessage`. The text is the user's sentence as it stands, so that the stored text is checked against it.
std::vector<std::string> judge_sentences(std::string_view content);
// Judge calls per message are bounded so that one long message cannot hold the idle slot. Protective: a message that
// states more than six standing things is a list, and a list is a paste.
inline constexpr size_t kJudgeMaxPerMessage = 6;

// What the judge needs to read a sentence in its place: the user's own text of the whole message (empty when the
// sentence is all there is, or the message is too long to show), and whether the message asks something. A sentence
// that comes with a question or a request shapes that answer; it is not a standing wish. Language-free: no words are
// matched here beyond the question marks the gate already knows.
struct JudgeMessage {
    std::string context;
    bool asks = false;
};
JudgeMessage judge_message(std::string_view content);
// Counted in characters, not bytes: Japanese gets the room Latin text gets (a token is about four Latin characters, but
// about one of Japanese: the tokenizer is not at hand in this layer, so the limit is the one for the wider script).
// Protective: the longest labeled message is 109 characters; 700 shows a message of several sentences whole and keeps
// the judge prompt short.
inline constexpr size_t kJudgeContextChars = 700;

// Candidates of one user message, in order, at most `kGateMaxPerMessage`.
std::vector<GateCandidate> gate_user_message(std::string_view content);
// Sentences the gate keeps from one message. Protective: more than three candidates in one message is a list.
inline constexpr size_t kGateMaxPerMessage = 3;

}  // namespace tona::context
