// Session store: the engine recognises a conversation by the start of its history (system prompt and first
// messages), keeps its messages, sections, section summaries and the evergreen list in RAM. Nothing is written to
// disk or to a log; a session goes when the store is full (least recently seen first) or on clear().
#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

#include "context/evergreen.h"
#include "context/section.h"

namespace tona::context {

struct SectionSummary {
    std::string text;
    size_t tokens = 0;
    int rating = 0;      // 1-5 as the model rated it, 0 if not
    bool model = false;  // written by the model (false: extractive digest of the engine)
    std::string scope;   // flat scope path of the section ("website > start page", "tools/tests"), empty if unknown
};

// The rewritten head of the last compaction. The same text goes into every later request of the session while the
// history it replaces is unchanged, so the prefix cache keeps hitting.
struct Frozen {
    size_t cut = 0;              // original messages [0, cut) are replaced by `head`
    uint64_t prefix = 0;         // hash of the replaced messages: the head is valid only while it matches
    std::vector<Message> head;   // system messages, then the context message (and an acknowledgement)
    std::vector<uint64_t> keys;  // sections that went in (hysteresis at the next compaction)
    size_t head_tokens = 0;      // tokens of the replaced messages
    bool valid() const { return cut > 0; }
};

// Sections brought back into the prompt because the conversation returned to their topic: the block that sits between
// the frozen head and the verbatim tail. It only grows until the next compaction, so the tail is prefilled again only
// when a new section comes in.
struct Recalled {
    std::vector<uint64_t> keys;
    std::string text;
    size_t tokens = 0;
};

// A section the harness dropped from its history: the original messages stay here, so a later return to the topic can
// still bring them back. Size-capped; the lowest score goes first.
struct ArchiveEntry {
    uint64_t key = 0;
    std::vector<Message> msgs;
    std::string summary;  // empty if the section never got one
    double score = 0;     // raised when the section is recalled
    size_t chars = 0;
};

// Distinct terms of every closed section's original text (sorted), for the relevance of a recall
using TermIndex = std::unordered_map<uint64_t, std::vector<std::string>>;

// What a compaction needs from a session, copied under the lock
struct Snapshot {
    uint64_t id = 0;
    std::vector<uint64_t> hashes;
    std::vector<size_t> tokens;
    std::vector<Section> sections;
    std::unordered_map<uint64_t, SectionSummary> summaries;
    Evergreen evergreen;
    std::string digest;  // rolling overview of all summarized sections (see DigestWork)
    std::string review;  // overview written at the last compaction, with the full history in view (see review_request)
    Frozen frozen;
    Recalled recalled;
    std::shared_ptr<const TermIndex> terms;
    std::shared_ptr<const std::vector<ArchiveEntry>> archive;
};

// One section waiting for a summary: the messages and the evergreen list the summarizer sees
struct SummaryWork {
    uint64_t session = 0, key = 0;
    std::vector<Message> msgs;
    std::string evergreen_listing;
    std::string previous;  // opening of the summary of the closed section before this one (contextual summaries)
    size_t tokens = 0;
};

// The next step of the rolling overview: the overview so far and the summary of the next closed section
struct DigestWork {
    uint64_t session = 0;
    std::string digest, section_summary;
    size_t sections = 0;  // closed sections folded in after this step
};

class SessionStore {
public:
    SessionStore(size_t max_sessions, size_t step_cap, size_t archive_chars = size_t{64} << 20)
        : max_(max_sessions), step_cap_(step_cap), archive_cap_(archive_chars) {}

    // Registers the history of a request (a new session or the one it continues) and returns its state
    Snapshot observe(const std::vector<Message>& msgs, const TokenCounter& count);
    // A new compaction: stores the head and clears the recalled block
    void set_frozen(uint64_t id, Frozen f);
    void set_recalled(uint64_t id, Recalled r);
    // The oldest closed section without a summary of the session seen last; empty if there is none
    std::optional<SummaryWork> next_work() const;
    // Stores a summary and applies the evergreen edits; false if the session or the section is gone
    bool store_summary(uint64_t id, uint64_t key, SectionSummary s, const std::string& evergreen_edits,
                       size_t evergreen_cap_chars);
    // The next closed section whose summary is not in the overview yet (sections are folded in order)
    std::optional<DigestWork> next_digest_work() const;
    bool store_digest(uint64_t id, std::string digest, size_t sections);
    // The review of a compaction: the overview text is kept, the edit lines go to the ledger. Returns the number of
    // edits that applied, -1 if the session is gone.
    int store_review(uint64_t id, std::string overview, const std::string& edits);
    void clear();
    size_t sessions() const;
    size_t pending_sections() const;  // closed sections without a summary, all sessions

private:
    struct Session {
        uint64_t id = 0, head_key = 0;
        std::vector<Message> msgs;
        std::vector<uint64_t> hashes;
        std::vector<size_t> tokens;
        std::vector<Section> sections;
        std::unordered_map<uint64_t, SectionSummary> summaries;
        Evergreen evergreen;
        std::string digest, review;
        size_t digest_sections = 0;
        Frozen frozen;
        Recalled recalled;
        std::shared_ptr<const TermIndex> terms = std::make_shared<TermIndex>();
        std::shared_ptr<const std::vector<ArchiveEntry>> archive = std::make_shared<std::vector<ArchiveEntry>>();
        std::chrono::steady_clock::time_point seen;
    };
    Session& locate(const std::vector<Message>& msgs, const std::vector<uint64_t>& hashes);
    void archive_dropped(Session& s, size_t keep) const;
    void index_terms(Session& s) const;
    void extend(Session& s, const std::vector<Message>& msgs, const std::vector<uint64_t>& hashes,
                const TokenCounter& count);

    mutable std::mutex mu_;
    std::vector<Session> sessions_;
    size_t max_, step_cap_, archive_cap_;
    uint64_t next_id_ = 1;
};

}  // namespace tona::context
