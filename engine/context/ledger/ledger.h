// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Typed, ID-addressable Evergreen Ledger for Lookback v2 (#74).
// Every item carries a stable kind-prefixed ID (G1, R1, D1, F1, T1, S1), bi-temporal validity (section_id, t_invalid),
// and verbatim anchors. Once superseded or resolved, an item is physically excluded from render() so stale rules and
// values cannot leak into the active prompt.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "context/ledger/ledger_dup.h"
#include "context/text.h"

namespace tona::context {

enum class LedgerKind { Goal, Rule, Decision, Fact, OpenTask, FileState };
enum class LedgerStatus { Active, Superseded, Resolved };

const char* ledger_kind_name(LedgerKind k);
const char* ledger_kind_prefix(LedgerKind k);
bool parse_ledger_kind(std::string_view name, LedgerKind& out);
const char* ledger_status_name(LedgerStatus s);

struct LedgerItem {
    std::string id;  // G1, R1, D1, F1, T1, S1
    LedgerKind kind = LedgerKind::Fact;
    std::string subject;  // normalized slot key for deterministic conflict superseding
    std::string text;     // concise statement preserving verbatim tokens
    std::vector<std::string> anchors;
    std::string scope;
    LedgerStatus status = LedgerStatus::Active;
    int section_id = 0;  // t_valid: section index where created
    int t_invalid = 0;   // section index where superseded or resolved (0 while active)
    std::string superseded_by;
    std::string reason;
    bool pinned = false;        // true for deterministic user goals and rules
    bool model_added = false;   // true when added by LLM JSON diff (evicted before verbatim extracted items)
    mutable WordSet dup_words;  // the words of `text` for the duplicate check, refreshed when the text changes
};

struct AddSpec {
    LedgerKind kind = LedgerKind::Fact;
    std::string subject;
    std::string text;
    std::vector<std::string> anchors;
    std::string scope;
    int section_id = 0;
    bool pinned = false;
    bool model_added = false;
};

// The search words of a section summary written in chunks: the words of every chunk's diff, no duplicates (case
// ignored), at most kMaxSummarySearchWords (two chunks' worth of one diff's 16). The merged list is checked for secrets
// once more as one text, because words from different chunks can form one together; if it trips, the list is dropped
// (the words only serve the search).
constexpr size_t kMaxSummarySearchWords = 32;
// The most search words one section may get from one words call (two lists, see below).
constexpr size_t kMaxDiffSearchWords = 16;
// The answer has two lists of words, in the language of the user and in English; each may hold half of them.
constexpr size_t kMaxDiffWordsPerList = kMaxDiffSearchWords / 2;
// The JSON keys of the two lists the words call writes: the user's language and English.
inline constexpr const char* kWordsUser = "words_user";
inline constexpr const char* kWordsEn = "words_en";
// Longest single search word in bytes; a longer one is no word and is dropped.
constexpr size_t kMaxSearchWordBytes = 48;
void merge_search_words(std::vector<std::string>& into, const std::vector<std::string>& more);

struct DiffResult {
    int added = 0;
    int superseded = 0;
    int resolved = 0;
    std::string section_summary;
    std::vector<std::string> search_words;  // optional "search_words" of the diff, secrets removed
    bool parsed_json = false;
};

// Strict JSON Schema for structured model diffs (compatible with OpenAI response_format: json_schema, #278).
json ledger_diff_json_schema();
// The answer of the words call (a second, short call after the summary): two required lists, kWordsEn and kWordsUser.
json words_json_schema();
// The answer of the summary retry: the section summary alone
json summary_only_json_schema();
// The summary answer with the two lists of the words answer added; the summary text is unchanged. A words answer that
// is no JSON object leaves the summary answer as it was.
std::string with_words(const std::string& summary_answer, const std::string& words_answer);

class Ledger {
public:
    // Adds a new item, deduplicating exact matches and deterministically superseding any active item with the same
    // non-empty (kind, scope, subject) key. Returns the assigned or existing item ID.
    std::string add_or_update(const AddSpec& spec);

    // Marks `old_id` superseded by `by_id` (or creates a replacement item when `replacement` is non-empty).
    bool supersede_by_id(const std::string& old_id, const std::string& by_id, const std::string& reason,
                         int section_id);
    std::string supersede_with_new(const std::string& old_id, const AddSpec& replacement, const std::string& reason);

    // Deterministically supersedes every active item whose text or anchors contain `old_anchor`.
    int supersede_by_anchor(const std::string& old_anchor, const std::string& by_id, const std::string& reason,
                            int section_id);

    // Deterministically supersedes active items matching subject tokens (e.g. paraphrased reversals in the same scope).
    int supersede_by_subject(LedgerKind kind, const std::string& scope, const std::string& subject,
                             const std::string& by_id, const std::string& reason, int section_id);

    // Marks an active open_task / item resolved so it is excluded from active prompts.
    bool resolve_by_id(const std::string& id, const std::string& note, int section_id);
    int resolve_by_anchor(const std::string& anchor, const std::string& note, int section_id);

    // Moves active items carrying `anchor` to `new_scope` and updates their text/anchors.
    bool reparent_by_anchor(const std::string& anchor, const std::string& new_scope, const std::string& extra_anchor,
                            int section_id);

    // Parses and applies a structured JSON diff: {"add": [...], "supersede": [...], "resolve": [...],
    // "section_summary"}. When `section_text` is non-empty, "resolve" entries require textual evidence in the section
    // so unrelated task completions cannot hallucinate-resolve active open tasks.
    DiffResult apply_json_diff(const std::string& raw, int section_id, const std::string& default_scope = "",
                               std::string_view section_text = "");

    // Compact ID-prefixed listing of active items for the model to address in supersede/resolve ops.
    std::string listing() const;
    static std::string listing_line(const LedgerItem& item);

    // Renders ONLY status == Active items for the compacted prompt (0% superseded/resolved leak).
    std::string render(size_t max_chars = 0) const;

    // Enforces character budget on active items (dropping open_task -> fact -> file_state -> decision -> rule -> goal).
    // Pinned items are never evicted.
    void enforce_budget(size_t max_chars);
    // The size in bytes that render(cap) needs to stay within max_tokens, measured on the ledger's own text (its bytes
    // per token), then checked with exact counts and tightened until it holds. 0: the whole ledger fits, no cap.
    size_t byte_cap_for(size_t max_tokens, const TokenCounter& count) const;

    // User-driven ledger control (#74): pins/unpins an active item against budget eviction, or forgets an item so it is
    // excluded from active prompts and cannot be resurrected.
    bool set_pinned(const std::string& id, bool pinned);
    // Forgetting erases the item (text, subject, anchors, reason); only a salted hash of the text stays so that the
    // history the client sends again cannot bring it back.
    bool forget_by_id(const std::string& id, const std::string& reason = "forgotten by user");
    bool is_forgotten(std::string_view text) const;
    // True when the text must not enter the ledger: a secret value, or a sentence the user forgot.
    bool refuses(std::string_view text) const;

    // Map of superseded verbatim anchor -> replacing ID (for scrubbing stale lines from historical section summaries).
    std::unordered_map<std::string, std::string> superseded_anchors() const;
    // Set of section_ids that introduced at least one now-superseded item.
    std::unordered_set<int> superseded_sections() const;

    const std::vector<LedgerItem>& items() const { return items_; }
    uint64_t mutations() const { return mutations_; }
    size_t active_count() const;
    bool empty() const { return active_count() == 0; }
    const LedgerItem* find(const std::string& id) const;

    // Serializes/restores full ledger state (active, superseded, resolved items, and counters) for 0600 disk cache.
    json to_json() const;
    static Ledger from_json(const json& doc);

private:
    // The items of the rendering that fit max_chars (see ledger_budget.cpp)
    std::vector<bool> fitting(size_t max_chars) const;
    LedgerItem* find_mut(const std::string& id);
    std::string next_id(LedgerKind k);
    void apply_json_adds(const json& doc, int section_id, const std::string& scope, DiffResult& out);
    void apply_json_supersedes(const json& doc, int section_id, const std::string& scope, DiffResult& out);
    void apply_json_resolves(const json& doc, int section_id, std::string_view section_text, DiffResult& out);
    void apply_fallback_line(const std::string& line, int section_id, const std::string& scope, DiffResult& out);
    void apply_fallback_lines(const std::string& raw, int section_id, const std::string& scope, DiffResult& out);

    std::vector<LedgerItem> items_;
    std::unordered_map<int, int> counters_;
    uint64_t mutations_ = 0;                     // bumped on every change for save_if_changed()
    uint64_t salt_ = 0;                          // per ledger, set at the first forget
    std::unordered_set<std::string> forgotten_;  // salted hashes of forgotten texts
};

}  // namespace tona::context
