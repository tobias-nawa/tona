// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/session/session.h"

#include <algorithm>
#include <limits>
#include <set>

#include "context/client_compact.h"
#include "context/extractor.h"
#include "context/session/persist.h"
#include "context/summary.h"

namespace tona::context {

namespace {

constexpr size_t kDefaultGlobalArchiveFactor = 4;

int64_t session_epoch_now_s() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch())
        .count();
}

size_t resolve_total_archive_cap(size_t archive_cap, size_t explicit_total) {
    if (explicit_total > 0) return explicit_total;
    constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
    if (archive_cap > kMaxSz / kDefaultGlobalArchiveFactor) return kMaxSz;
    return archive_cap * kDefaultGlobalArchiveFactor;
}

}  // namespace

SessionStore::SessionStore(size_t max_sessions, size_t step_cap, size_t archive_chars,
                           std::shared_ptr<PersistStore> persist, size_t total_archive_chars)
    : max_sessions_(std::max<size_t>(1, max_sessions)),
      step_cap_(step_cap),
      archive_cap_(archive_chars),
      total_archive_cap_(resolve_total_archive_cap(archive_chars, total_archive_chars)),
      persist_(std::move(persist)) {}

void SessionStore::extract_closed(Session& s) {
    for (size_t idx = 0; idx < s.sections.size(); idx++) {
        const Section& sec = s.sections[idx];
        if (!sec.closed || s.extracted.contains(sec.key)) continue;
        const std::vector<Message> part(s.msgs.begin() + static_cast<ptrdiff_t>(sec.first),
                                        s.msgs.begin() + static_cast<ptrdiff_t>(sec.last));
        extract_section(part, static_cast<int>(idx) + 1, s.ledger);
        s.extracted.insert(sec.key);
    }
}

namespace {

// A replaced history: the old one had real content, the new one is shorter and opens with a long user message (a
// summary), so a client summarized and dropped its early turns. Needs no marker text.
constexpr size_t kReplacedMinOldMessages = 4;
constexpr size_t kReplacedMinSummaryChars = 1000;

bool structurally_replaced(const std::vector<Message>& old_msgs, const std::vector<Message>& msgs, size_t keep) {
    const size_t old_body = body_start(old_msgs);
    const size_t new_body = body_start(msgs);
    if (keep > old_body || old_msgs.size() < old_body + kReplacedMinOldMessages) return false;
    if (new_body >= msgs.size() || msgs.size() - new_body >= old_msgs.size() - old_body) return false;
    return msgs[new_body].role == "user" && msgs[new_body].content.size() >= kReplacedMinSummaryChars;
}

}  // namespace

bool SessionStore::extend(Session& s, const std::vector<Message>& msgs, const std::vector<uint64_t>& hashes,
                          const TokenCounter& count) {
    const size_t keep = common_prefix(s.hashes, hashes);
    const bool replaced = keep < s.msgs.size() && (structurally_replaced(s.msgs, msgs, keep) ||
                                                   detect_client_compaction(msgs).kind == CompactionKind::Resume);
    if (keep < s.msgs.size()) {
        extract_open_dropped(s, keep);
        archive_dropped(s, keep);
    }
    s.msgs.resize(keep);
    s.hashes.resize(keep);
    s.tokens.resize(keep);
    for (size_t i = keep; i < msgs.size(); i++) {
        s.msgs.push_back(msgs[i]);
        s.hashes.push_back(hashes[i]);
        s.tokens.push_back(message_tokens(msgs[i], count));
    }
    if (s.frozen.valid() && s.frozen.prefix != prefix_hash(s.hashes, s.frozen.cut)) {
        s.frozen = Frozen{};
        s.recalled = Recalled{};
    }
    hydrate_if_ready(s, msgs, hashes);
    s.sections = split_sections(s.msgs, s.hashes, s.tokens, body_start(s.msgs), step_cap_);
    index_terms(s);
    extract_closed(s);
    return replaced;
}

// The ledger reaches the disk as soon as it changes, not only when an idle summary lands (#1637). Raw messages never
// do: PersistStore stores summaries and ledger items only.
void SessionStore::save_if_changed(Session& s) {
    if (!persist_ || !persist_->active() || s.fingerprint == 0 || s.ledger.items().empty()) return;
    const uint64_t stamp =
        hash64(std::to_string(s.ledger.mutations()) + ":" + std::to_string(s.ledger.items().size()) + ":" +
               std::to_string(s.ledger.active_count()) + ":" + std::to_string(s.summaries.size()));
    if (stamp == s.saved_stamp) return;
    s.updated_epoch_s = session_epoch_now_s();
    if (persist_->save(s.fingerprint, s.summaries, s.ledger, s.updated_epoch_s, s.tenant_hash, s.chat_tag)) {
        s.saved_stamp = stamp;
    }
}

Snapshot SessionStore::snapshot_of(const Session& s) {
    Snapshot snap;
    snap.id = s.id;
    snap.hashes = s.hashes;
    snap.tokens = s.tokens;
    snap.sections = s.sections;
    snap.summaries = s.summaries;
    snap.extracted = s.extracted;
    snap.ledger = s.ledger;
    snap.frozen = s.frozen;
    snap.recalled = s.recalled;
    snap.shape = s.shape;
    snap.terms = s.terms;
    snap.scans = s.scans;
    snap.archive = s.archive;
    return snap;
}

Snapshot SessionStore::observe(const std::vector<Message>& msgs, const TokenCounter& count, const SessionScope& scope) {
    std::vector<uint64_t> hashes;
    hashes.reserve(msgs.size());
    for (const auto& m : msgs) hashes.push_back(hash_message(m));
    std::lock_guard lk(mu_);
    const auto it = locate(msgs, hashes, scope);
    sessions_.splice(sessions_.end(), sessions_, it);
    Session& s = *it;
    if (scope.chat_tag != 0) s.chat_tag = scope.chat_tag;
    const bool replaced = extend(s, msgs, hashes, count);
    save_if_changed(s);
    s.seen = std::chrono::steady_clock::now();
    s.updated_epoch_s = session_epoch_now_s();

    Snapshot snap = snapshot_of(s);
    snap.history_replaced = replaced;
    snap.client_resume = detect_client_compaction(msgs).kind == CompactionKind::Resume;
    return snap;
}

std::optional<Snapshot> SessionStore::peek(const std::vector<Message>& msgs, const TokenCounter& count,
                                           const SessionScope& scope) {
    std::vector<uint64_t> hashes;
    hashes.reserve(msgs.size());
    for (const auto& m : msgs) hashes.push_back(hash_message(m));
    std::lock_guard lk(mu_);
    SessionList::iterator it = sessions_.end();
    if (!scope.session_key.empty()) {
        if (const auto k = keyed_.find(ScopedKey{scope.tenant_hash, scope.session_key}); k != keyed_.end())
            it = k->second;
    } else {
        it = locate_unscoped(msgs, hashes, scope);
    }
    if (it == sessions_.end()) return std::nullopt;
    const Session& s = *it;
    Snapshot snap = snapshot_of(s);
    const size_t keep = common_prefix(s.hashes, hashes);
    snap.history_replaced = keep < s.msgs.size() && (structurally_replaced(s.msgs, msgs, keep) ||
                                                     detect_client_compaction(msgs).kind == CompactionKind::Resume);
    snap.client_resume = detect_client_compaction(msgs).kind == CompactionKind::Resume;
    snap.hashes = hashes;
    snap.tokens.assign(s.tokens.begin(), s.tokens.begin() + static_cast<ptrdiff_t>(keep));
    for (size_t i = keep; i < msgs.size(); i++) snap.tokens.push_back(message_tokens(msgs[i], count));
    snap.sections = split_sections(msgs, snap.hashes, snap.tokens, body_start(msgs), step_cap_);
    snap.extracted.clear();
    for (const Section& sec : snap.sections) {
        if (s.extracted.contains(sec.key)) snap.extracted.insert(sec.key);
    }
    if (snap.frozen.valid() && snap.frozen.prefix != prefix_hash(snap.hashes, snap.frozen.cut)) {
        snap.frozen = Frozen{};
        snap.recalled = Recalled{};
    }
    return snap;
}

bool SessionStore::set_frozen(uint64_t id, Frozen f) {
    std::lock_guard lk(mu_);
    const auto it = by_id_.find(id);
    if (it == by_id_.end()) return false;
    Session& s = *it->second;
    if (f.cut == 0 || f.cut > s.hashes.size() || prefix_hash(s.hashes, f.cut) != f.prefix) return false;
    s.frozen = std::move(f);
    s.recalled = Recalled{};
    return true;
}

bool SessionStore::set_recalled(uint64_t id, Recalled r, size_t expected_len, uint64_t expected_prefix) {
    std::lock_guard lk(mu_);
    const auto it = by_id_.find(id);
    if (it == by_id_.end()) return false;
    Session& s = *it->second;
    if (expected_len == 0 || expected_len > s.hashes.size() || prefix_hash(s.hashes, expected_len) != expected_prefix)
        return false;
    auto arc = std::make_shared<std::vector<ArchiveEntry>>(*s.archive);
    for (auto& e : *arc) {
        if (std::find(r.keys.begin(), r.keys.end(), e.key) != r.keys.end()) e.score = 1.0;
    }
    s.archive = std::move(arc);
    s.recalled = std::move(r);
    return true;
}

bool SessionStore::set_shape(uint64_t id, ShapeState st) {
    std::lock_guard lk(mu_);
    const auto it = by_id_.find(id);
    if (it == by_id_.end()) return false;
    it->second->shape = std::move(st);
    return true;
}

std::optional<SummaryWork> SessionStore::next_work() const {
    std::lock_guard lk(mu_);
    if (sessions_.empty()) return std::nullopt;
    const Session* last = &sessions_.back();
    for (size_t idx = 0; idx < last->sections.size(); idx++) {
        const Section& sec = last->sections[idx];
        if (!sec.closed) continue;
        bool upgrade = false;
        if (const auto it = last->summaries.find(sec.key); it != last->summaries.end()) {
            if (it->second.model || last->upgrade_attempted.contains(sec.key)) {
                continue;
            }
            upgrade = true;
        }
        SummaryWork w;
        // Never built from an earlier summary: a summary of a summary loses what the first one dropped (#1637)
        w.session = last->id;
        w.key = sec.key;
        w.section_id = static_cast<int>(idx) + 1;
        w.tokens = sec.tokens;
        w.is_upgrade = upgrade;
        w.msgs.assign(last->msgs.begin() + static_cast<ptrdiff_t>(sec.first),
                      last->msgs.begin() + static_cast<ptrdiff_t>(sec.last));
        w.ledger = last->ledger;
        w.user_sample = user_language_sample(last->msgs);
        return w;
    }
    return archived_work(*last);
}

namespace {

// Section IDs of archived sections follow the live ones so ledger items keep a valid, distinct section number
constexpr int kArchivedSectionBase = 100000;

bool needs_model_summary(const std::unordered_map<uint64_t, SectionSummary>& summaries,
                         const std::unordered_set<uint64_t>& attempted, uint64_t key) {
    const auto it = summaries.find(key);
    return it == summaries.end() || (!it->second.model && !attempted.contains(key));
}

struct DiffTarget {
    int section_id = 0;
    std::string scope;
    std::string section_text;
};

// Applies every chunk's diff to the ledger; the first section summary seen becomes the text when there is none.
void apply_diffs(Ledger& ledger, const std::vector<std::string>& raw_diffs, const DiffTarget& t, SectionSummary& sm) {
    for (const auto& raw_diff : raw_diffs) {
        if (raw_diff.empty()) continue;
        const DiffResult diff = ledger.apply_json_diff(raw_diff, t.section_id, t.scope, t.section_text);
        if (!diff.section_summary.empty() && sm.text.empty()) sm.text = diff.section_summary;
        merge_search_words(sm.search_words, diff.search_words);
    }
}

}  // namespace

// Sections that left the live history keep their messages in the archive; the model still summarizes them (in idle
// time, oldest first) so the ledger gets their facts too.
std::optional<SummaryWork> SessionStore::archived_work(const Session& s) const {
    if (!s.archive) return std::nullopt;
    for (size_t i = 0; i < s.archive->size(); i++) {
        const ArchiveEntry& e = (*s.archive)[i];
        if (e.msgs.empty() || !needs_model_summary(s.summaries, s.upgrade_attempted, e.key)) continue;
        SummaryWork w;
        w.session = s.id;
        w.key = e.key;
        w.section_id = kArchivedSectionBase + static_cast<int>(i);
        w.archived = true;
        w.is_upgrade = s.summaries.contains(e.key);
        w.msgs = e.msgs;
        w.tokens = e.tokens;
        w.ledger = s.ledger;
        w.user_sample = user_language_sample(s.msgs);
        return w;
    }
    return std::nullopt;
}

// Stores the summary of an archived section: applies its ledger diff and keeps the text with the archive entry
bool SessionStore::store_archived_summary(Session& s, uint64_t key, SectionSummary& sm,
                                          const std::vector<std::string>& raw_diffs) {
    if (!s.archive) return false;
    const auto at =
        std::find_if(s.archive->begin(), s.archive->end(), [&](const ArchiveEntry& e) { return e.key == key; });
    if (at == s.archive->end()) return false;
    std::string section_text;
    for (const auto& m : at->msgs) section_text += transcript(m, 1500);
    const int section_id = kArchivedSectionBase + static_cast<int>(at - s.archive->begin());
    apply_diffs(s.ledger, raw_diffs, {section_id, sm.scope, section_text}, sm);
    auto copy = std::make_shared<std::vector<ArchiveEntry>>(*s.archive);
    const size_t idx = static_cast<size_t>(at - s.archive->begin());
    (*copy)[idx].summary = sm.text;
    (*copy)[idx].model = sm.model;
    s.archive = std::move(copy);
    return true;
}

bool SessionStore::store_summary(uint64_t id, uint64_t key, SectionSummary sm, const std::string& raw_diff) {
    return store_summary_parts(id, key, std::move(sm), {raw_diff});
}

bool SessionStore::store_summary_parts(uint64_t id, uint64_t key, SectionSummary sm,
                                       const std::vector<std::string>& raw_diffs) {
    std::lock_guard lk(mu_);
    const auto sit = by_id_.find(id);
    if (sit == by_id_.end()) return false;
    Session& s = *sit->second;
    const auto at = std::find_if(s.sections.begin(), s.sections.end(),
                                 [&](const Section& sec) { return sec.key == key && sec.closed; });
    if (at != s.sections.end()) {
        const int section_id = static_cast<int>(at - s.sections.begin()) + 1;
        const std::string scope = sm.scope;
        std::string section_text;
        for (size_t i = at->first; i < at->last && i < s.msgs.size(); i++) section_text += transcript(s.msgs[i], 1500);
        apply_diffs(s.ledger, raw_diffs, {section_id, scope, section_text}, sm);
    } else if (!store_archived_summary(s, key, sm, raw_diffs)) {
        return false;
    }
    if (sm.model) {
        s.upgrade_attempted.erase(key);
    } else {
        s.upgrade_attempted.insert(key);
    }
    s.partial.erase(key);
    s.summaries[key] = std::move(sm);
    add_summary_words(s, key);
    s.updated_epoch_s = session_epoch_now_s();
    if (persist_ && persist_->active() && s.fingerprint != 0) {
        (void)persist_->save(s.fingerprint, s.summaries, s.ledger, s.updated_epoch_s, s.tenant_hash, s.chat_tag);
    }
    return true;
}

// The search words of a stored summary join the section's terms (the index is shared, so it is copied)
void SessionStore::add_summary_words(Session& s, uint64_t key) {
    const auto& words = s.summaries[key].search_words;
    if (words.empty() || !s.terms || !s.terms->contains(key)) return;
    auto idx = std::make_shared<TermIndex>(*s.terms);
    add_search_terms((*idx)[key], words, term_options_);
    s.terms = std::move(idx);
}

namespace {

constexpr size_t kProbeChars = 40;
constexpr size_t kMinProbeChars = 20;

// How many of the session's user messages occur in a serialized conversation (the first one counts double)
int conversation_score(const std::vector<Message>& msgs, const std::string& hay) {
    int score = 0;
    bool first = true;
    for (size_t i = 0; i < msgs.size(); i++) {
        const Message& m = msgs[i];
        if (m.role != "user" || client_summary_span(msgs, i) > 0) continue;
        const std::string probe = to_lower(trim(m.content)).substr(0, kProbeChars);
        if (probe.size() >= kMinProbeChars && hay.contains(probe)) score += first ? 2 : 1;
        first = false;
    }
    return score;
}

}  // namespace

// Pi and OpenCode summarize in a conversation of their own: the history arrives as one serialized text. The session
// it belongs to is the one of the same tenant whose user messages occur in that text; ambiguity returns nothing.
std::optional<Ledger> SessionStore::ledger_for_conversation(const SessionScope& scope, std::string_view text) const {
    const std::string hay = to_lower(text);
    std::lock_guard lk(mu_);
    const Session* best = nullptr;
    int best_score = 0;
    bool tie = false;
    for (const auto& s : sessions_) {
        if (s.tenant_hash != scope.tenant_hash || s.ledger.items().empty()) continue;
        if (!scope.session_key.empty() && s.session_key != scope.session_key) continue;
        const int score = conversation_score(s.msgs, hay);
        if (score <= 0 || score < best_score) continue;
        tie = score == best_score;
        best = &s;
        best_score = score;
    }
    if (!best || tie) return std::nullopt;
    return best->ledger;
}

size_t SessionStore::forget_chat(std::optional<uint64_t> tenant_hash, uint64_t chat_tag) {
    std::lock_guard lk(mu_);
    std::set<uint64_t> sessions;
    for (auto it = sessions_.begin(); it != sessions_.end();) {
        const auto next = std::next(it);
        if ((!tenant_hash || it->tenant_hash == *tenant_hash) && (chat_tag == 0 || it->chat_tag == chat_tag)) {
            sessions.insert(it->fingerprint != 0 ? it->fingerprint : it->id);
            erase_session(it);
        }
        it = next;
    }
    if (persist_) {
        for (const uint64_t fp : persist_->erase_chat(tenant_hash, chat_tag)) sessions.insert(fp);
    }
    return sessions.size();
}

size_t SessionStore::forget_tenant(std::optional<uint64_t> tenant_hash) { return forget_chat(tenant_hash, 0); }

void SessionStore::clear() {
    std::lock_guard lk(mu_);
    keyed_.clear();
    by_id_.clear();
    sessions_.clear();
}

size_t SessionStore::sessions() const {
    std::lock_guard lk(mu_);
    return sessions_.size();
}

size_t SessionStore::pending_sections() const {
    std::lock_guard lk(mu_);
    size_t n = 0;
    for (const auto& s : sessions_) {
        for (const auto& sec : s.sections) {
            if (!sec.closed) continue;
            const auto it = s.summaries.find(sec.key);
            if (it == s.summaries.end() || (!it->second.model && !s.upgrade_attempted.contains(sec.key))) n++;
        }
        if (s.archive) {
            for (const auto& e : *s.archive) {
                if (!e.msgs.empty() && needs_model_summary(s.summaries, s.upgrade_attempted, e.key)) n++;
            }
        }
    }
    return n;
}

size_t SessionStore::total_archive_chars() const {
    std::lock_guard lk(mu_);
    size_t total = 0;
    for (const auto& s : sessions_) total += s.archive_chars;
    return total;
}

}  // namespace tona::context
