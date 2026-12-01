// What the model is asked in an idle pause, how its answer is read, and the parts the engine writes itself: the
// trail of touched files, commands and errors comes from the tool calls, not from the model, so it stays exact.
#pragma once

#include <string>
#include <vector>

#include "context/text.h"

namespace tona::context {

// System and user message that ask the model to summarize `section` and to edit the evergreen list
// The summary starts with the scope of the section and the thread it continues, so that it can be read without the
// others; `previous` is the opening of the summary of the section before it
std::vector<Message> summary_request(const std::vector<Message>& section, const std::string& evergreen_listing,
                                     size_t transcript_chars, const std::string& previous = "");

struct ParsedSummary {
    std::string text, edits, scope;
    int rating = 0;   // 1-5 from the IMPORTANCE line, 0 if missing
    bool ok = false;  // a SUMMARY block with text was found
};
ParsedSummary parse_summary(const std::string& output);

// One step of the rolling overview: the model merges the summary of a new section into the overview, newer values
// replace older ones, at most max_words long
std::vector<Message> digest_request(const std::string& overview, const std::string& section_summary, size_t max_words);

// The stored form of a model answer: the summary with the engine's trail appended, or the digest if the answer has
// no usable SUMMARY block
struct SummaryResult {
    std::string text, edits, scope;
    int rating = 0;
    bool model = false;
};
SummaryResult finish_summary(const std::string& output, const std::vector<Message>& section);

// The review at compaction ("draft and verify"): the model sees the whole old history, as the engine's draft of the
// compacted context, and writes a short overview of the session plus edit lines against the draft (not a rewrite)
std::vector<Message> review_request(const std::string& history, const std::string& draft, size_t max_words);
struct ParsedReview {
    std::string overview, edits;
    bool ok = false;
};
ParsedReview parse_review(const std::string& output);

// The scope path of a section: the "Scope:" line of the summary if there is one, else the folder of the first edited
// (then read) file, at most two levels, else empty
std::string scope_of(const std::string& summary, const std::vector<Message>& section);

// Files edited and read, commands and error lines of a section, from its tool calls and results
std::string artifact_trail(const std::vector<Message>& section);

// Extractive summary without the model: the request, the end of the last assistant message and the trail
std::string digest(const std::vector<Message>& section);

}  // namespace tona::context
