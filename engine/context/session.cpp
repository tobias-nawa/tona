// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/session.h"

#include <algorithm>
#include <charconv>
#include <limits>

#include "context/extractor.h"
#include "context/persist.h"

namespace tona::context {

namespace {

constexpr size_t kArchiveToolClipChars = 4096;
constexpr size_t kDefaultGlobalArchiveFactor = 4;

int64_t session_epoch_now_s() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch())
        .count();
}

size_t common_prefix(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) i++;
    return i;
}

bool unscoped_prefix_matches(const std::vector<uint64_t>& existing, const std::vector<uint64_t>& incoming, size_t body,
                             size_t cp) {
    if (cp < body + 1) return false;
    if (existing.size() <= body + 1) {
        // Existing session has only its initial prompt (no assistant turn yet); allow continuation of that turn.
        return cp == existing.size();
    }
    // Established session (> body + 1 messages): require at least the first assistant reply or second turn to match
    // so identical 1-message starter prompts ("Hi", "Review this repo") never hijack a live session (#767).
    const size_t need = std::max<size_t>(body + 2, std::min(existing.size(), incoming.size()) / 2);
    return cp >= need;
}

size_t section_chars(const std::vector<Message>& msgs) {
    size_t n = 0;
    for (const auto& m : msgs) {
        n += m.content.size();
        for (const auto& c : m.calls) n += c.name.size() + c.args.dump().size();
    }
    return n;
}

std::vector<std::string> sorted_terms(const std::vector<Message>& msgs, size_t first, size_t last) {
    std::string text;
    for (size_t i = first; i < last && i < msgs.size(); i++) {
        text += msgs[i].content + "\n";
        for (const auto& c : msgs[i].calls) text += c.args.dump() + "\n";
    }
    std::vector<std::string> out = terms(text);
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

size_t resolve_total_archive_cap(size_t archive_cap, size_t explicit_total) {
    if (explicit_total > 0) return explicit_total;
    constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
    if (archive_cap > kMaxSz / kDefaultGlobalArchiveFactor) return kMaxSz;
    return archive_cap * kDefaultGlobalArchiveFactor;
}

bool evict_lowest_archive_entry(std::shared_ptr<std::vector<ArchiveEntry>>& arc_ptr, size_t& session_chars,
                                size_t& total_chars) {
    if (!arc_ptr || arc_ptr->empty()) return false;
    auto copy = std::make_shared<std::vector<ArchiveEntry>>(*arc_ptr);
    const auto victim = std::min_element(
        copy->begin(), copy->end(), [](const ArchiveEntry& a, const ArchiveEntry& b) { return a.score < b.score; });
    const size_t drop = victim->chars;
    copy->erase(victim);
    arc_ptr = std::move(copy);
    session_chars -= std::min(session_chars, drop);
    total_chars -= std::min(total_chars, drop);
    return true;
}

struct SessionKey {
    uint64_t id = 0;
    uint64_t fp = 0;
    bool has_fp = false;
    bool valid = false;
};

SessionKey parse_session_key(std::string_view raw) {
    SessionKey k;
    if (raw.starts_with("session-")) {
        const std::string_view num = raw.substr(8);
        if (num.empty()) return k;
        const auto res = std::from_chars(num.data(), num.data() + num.size(), k.id);
        k.valid = (res.ec == std::errc{} && res.ptr == num.data() + num.size() && k.id > 0);
        return k;
    }
    if (raw.empty() || raw.size() > 16) return k;
    uint64_t v = 0;
    for (const char ch : raw) {
        uint64_t digit = 0;
        if (ch >= '0' && ch <= '9') {
            digit = static_cast<uint64_t>(ch - '0');
        } else if (ch >= 'a' && ch <= 'f') {
            digit = static_cast<uint64_t>(ch - 'a') + 10ULL;
        } else if (ch >= 'A' && ch <= 'F') {
            digit = static_cast<uint64_t>(ch - 'A') + 10ULL;
        } else {
            return k;
        }
        v = (v << 4) | digit;
    }
    k.fp = v;
    k.has_fp = true;
    k.valid = true;
    return k;
}

MutateResult apply_ledger_action(Ledger& ledger, const std::string& item_id, LedgerAction action) {
    MutateResult res;
    res.session_found = true;
    if (!ledger.find(item_id)) return res;
    res.item_found = true;
    if (action == LedgerAction::Pin) {
        res.ok = ledger.set_pinned(item_id, true);
    } else if (action == LedgerAction::Unpin) {
        res.ok = ledger.set_pinned(item_id, false);
    } else {
        res.ok = ledger.forget_by_id(item_id);
    }
    if (const LedgerItem* updated = ledger.find(item_id)) res.item = *updated;
    return res;
}

}  // namespace

SessionStore::SessionStore(size_t max_sessions, size_t step_cap, size_t archive_chars,
                           std::shared_ptr<PersistStore> persist, size_t total_archive_chars)
    : max_sessions_(std::max<size_t>(1, max_sessions)),
      step_cap_(step_cap),
      archive_cap_(archive_chars),
      total_archive_cap_(resolve_total_archive_cap(archive_chars, total_archive_chars)),
      persist_(std::move(persist)) {}

void SessionStore::evict_oldest() {
    if (sessions_.empty()) return;
    const Session& victim = sessions_.front();
    if (!victim.session_key.empty()) keyed_.erase(ScopedKey{victim.tenant_hash, victim.session_key});
    by_id_.erase(victim.id);
    sessions_.pop_front();
}

SessionStore::SessionList::iterator SessionStore::locate(const std::vector<Message>& msgs,
                                                         const std::vector<uint64_t>& hashes,
                                                         const SessionScope& scope) {
    if (!scope.session_key.empty()) {
        if (const auto it = keyed_.find(ScopedKey{scope.tenant_hash, scope.session_key}); it != keyed_.end()) {
            return it->second;
        }
    } else {
        auto best = sessions_.end();
        size_t best_overlap = 0;
        const size_t body = body_start(msgs);
        for (auto it = sessions_.begin(); it != sessions_.end(); ++it) {
            if (it->tenant_hash != scope.tenant_hash || !it->session_key.empty()) continue;
            const size_t cp = common_prefix(it->hashes, hashes);
            if (unscoped_prefix_matches(it->hashes, hashes, body, cp) && cp > best_overlap) {
                best_overlap = cp;
                best = it;
            }
        }
        if (best != sessions_.end()) return best;
    }

    if (sessions_.size() >= max_sessions_) evict_oldest();
    Session fresh;
    fresh.id = next_id_++;
    fresh.tenant_hash = scope.tenant_hash;
    fresh.session_key = scope.session_key;
    fresh.fingerprint = !scope.session_key.empty() ? keyed_session_fingerprint(scope.tenant_hash, scope.session_key)
                                                   : unscoped_session_fingerprint(scope.tenant_hash, msgs, hashes);
    if (persist_ && persist_->active() && fresh.fingerprint != 0) {
        (void)persist_->load(fresh.fingerprint, fresh.summaries, fresh.ledger, fresh.tenant_hash);
    }
    sessions_.push_back(std::move(fresh));
    auto created = std::prev(sessions_.end());
    by_id_[created->id] = created;
    if (!created->session_key.empty()) keyed_[ScopedKey{created->tenant_hash, created->session_key}] = created;
    return created;
}

void SessionStore::hydrate_if_ready(Session& s, const std::vector<Message>& msgs, const std::vector<uint64_t>& hashes) {
    if (s.fingerprint != 0 || !s.session_key.empty()) return;
    const uint64_t fp = unscoped_session_fingerprint(s.tenant_hash, msgs, hashes);
    if (fp == 0) return;
    s.fingerprint = fp;
    if (persist_ && persist_->active() && s.summaries.empty() && s.ledger.items().empty()) {
        (void)persist_->load(s.fingerprint, s.summaries, s.ledger, s.tenant_hash);
    }
}

void SessionStore::archive_dropped(Session& s, size_t keep) {
    auto arc = std::make_shared<std::vector<ArchiveEntry>>(*s.archive);
    size_t total_chars = 0;
    for (const auto& e : *arc) total_chars += e.chars;

    for (const auto& sec : s.sections) {
        if (!sec.closed || sec.first < keep) continue;
        const bool exists =
            std::any_of(arc->begin(), arc->end(), [&](const ArchiveEntry& e) { return e.key == sec.key; });
        if (exists) continue;
        ArchiveEntry entry;
        entry.key = sec.key;
        entry.msgs.assign(s.msgs.begin() + static_cast<ptrdiff_t>(sec.first),
                          s.msgs.begin() + static_cast<ptrdiff_t>(sec.last));
        // Clip oversized archived tool outputs so real resident memory stays ~1-5 MiB per session.
        for (auto& m : entry.msgs) {
            if (m.role == "tool" && m.content.size() > kArchiveToolClipChars) {
                m.content = clip_middle(m.content, kArchiveToolClipChars / 2, kArchiveToolClipChars / 2);
            }
        }
        if (const auto it = s.summaries.find(sec.key); it != s.summaries.end()) entry.summary = it->second.text;
        entry.chars = section_chars(entry.msgs);
        total_chars += entry.chars;
        arc->push_back(std::move(entry));
    }

    while (total_chars > archive_cap_ && !arc->empty()) {
        const auto victim = std::min_element(
            arc->begin(), arc->end(), [](const ArchiveEntry& a, const ArchiveEntry& b) { return a.score < b.score; });
        total_chars -= victim->chars;
        arc->erase(victim);
    }
    s.archive = std::move(arc);
    s.archive_chars = total_chars;
    enforce_total_archive_cap(s.id);
}

void SessionStore::enforce_total_archive_cap(uint64_t active_id) {
    size_t total = 0;
    for (const auto& s : sessions_) total += s.archive_chars;
    while (total > total_archive_cap_) {
        Session* victim = nullptr;
        for (auto& s : sessions_) {
            if (s.id != active_id && s.archive_chars > 0 && !s.archive->empty()) {
                victim = &s;
                break;
            }
        }
        if (!victim) {
            if (const auto it = by_id_.find(active_id); it != by_id_.end() && !it->second->archive->empty()) {
                victim = &(*it->second);
            }
        }
        if (!victim || !evict_lowest_archive_entry(victim->archive, victim->archive_chars, total)) break;
    }
}

void SessionStore::index_terms(Session& s) {
    bool dirty = false;
    for (const auto& sec : s.sections) {
        if (sec.closed && !s.terms->contains(sec.key)) {
            dirty = true;
            break;
        }
    }
    if (!dirty) return;
    auto idx = std::make_shared<TermIndex>(*s.terms);
    for (const auto& sec : s.sections) {
        if (sec.closed && !idx->contains(sec.key)) {
            (*idx)[sec.key] = sorted_terms(s.msgs, sec.first, sec.last);
        }
    }
    s.terms = std::move(idx);
}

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

void SessionStore::extend(Session& s, const std::vector<Message>& msgs, const std::vector<uint64_t>& hashes,
                          const TokenCounter& count) {
    const size_t keep = common_prefix(s.hashes, hashes);
    if (keep < s.msgs.size()) archive_dropped(s, keep);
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
}

Snapshot SessionStore::observe(const std::vector<Message>& msgs, const TokenCounter& count, const SessionScope& scope) {
    std::vector<uint64_t> hashes;
    hashes.reserve(msgs.size());
    for (const auto& m : msgs) hashes.push_back(hash_message(m));
    std::lock_guard lk(mu_);
    const auto it = locate(msgs, hashes, scope);
    sessions_.splice(sessions_.end(), sessions_, it);
    Session& s = *it;
    extend(s, msgs, hashes, count);
    s.seen = std::chrono::steady_clock::now();
    s.updated_epoch_s = session_epoch_now_s();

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
    snap.terms = s.terms;
    snap.archive = s.archive;
    return snap;
}

void SessionStore::set_frozen(uint64_t id, Frozen f) {
    std::lock_guard lk(mu_);
    const auto it = by_id_.find(id);
    if (it == by_id_.end()) return;
    Session& s = *it->second;
    f.prefix = prefix_hash(s.hashes, f.cut);
    s.frozen = std::move(f);
    s.recalled = Recalled{};
}

void SessionStore::set_recalled(uint64_t id, Recalled r) {
    std::lock_guard lk(mu_);
    const auto it = by_id_.find(id);
    if (it == by_id_.end()) return;
    Session& s = *it->second;
    auto arc = std::make_shared<std::vector<ArchiveEntry>>(*s.archive);
    for (auto& e : *arc) {
        if (std::find(r.keys.begin(), r.keys.end(), e.key) != r.keys.end()) e.score = 1.0;
    }
    s.archive = std::move(arc);
    s.recalled = std::move(r);
}

std::optional<SummaryWork> SessionStore::next_work() const {
    std::lock_guard lk(mu_);
    if (sessions_.empty()) return std::nullopt;
    const Session* last = &sessions_.back();
    const SectionSummary* before = nullptr;
    for (size_t idx = 0; idx < last->sections.size(); idx++) {
        const Section& sec = last->sections[idx];
        if (!sec.closed) continue;
        bool upgrade = false;
        if (const auto it = last->summaries.find(sec.key); it != last->summaries.end()) {
            if (it->second.model || last->upgrade_attempted.contains(sec.key)) {
                before = &it->second;
                continue;
            }
            upgrade = true;
        }
        SummaryWork w;
        if (before) w.previous = clip(before->text, 240);
        w.session = last->id;
        w.key = sec.key;
        w.section_id = static_cast<int>(idx) + 1;
        w.tokens = sec.tokens;
        w.is_upgrade = upgrade;
        w.msgs.assign(last->msgs.begin() + static_cast<ptrdiff_t>(sec.first),
                      last->msgs.begin() + static_cast<ptrdiff_t>(sec.last));
        w.ledger_listing = last->ledger.listing();
        return w;
    }
    return std::nullopt;
}

bool SessionStore::store_summary(uint64_t id, uint64_t key, SectionSummary sm, const std::string& raw_diff,
                                 size_t ledger_cap) {
    std::lock_guard lk(mu_);
    const auto sit = by_id_.find(id);
    if (sit == by_id_.end()) return false;
    Session& s = *sit->second;
    const auto at = std::find_if(s.sections.begin(), s.sections.end(),
                                 [&](const Section& sec) { return sec.key == key && sec.closed; });
    if (at == s.sections.end()) return false;
    const int section_id = static_cast<int>(at - s.sections.begin()) + 1;
    const std::string scope = sm.scope;
    if (!raw_diff.empty()) {
        std::string section_text;
        for (size_t i = at->first; i < at->last && i < s.msgs.size(); i++) section_text += transcript(s.msgs[i], 1500);
        const DiffResult diff = s.ledger.apply_json_diff(raw_diff, section_id, scope, section_text);
        if (!diff.section_summary.empty() && sm.text.empty()) sm.text = diff.section_summary;
    }
    if (ledger_cap > 0) s.ledger.enforce_budget(ledger_cap);
    if (sm.model) {
        s.upgrade_attempted.erase(key);
    } else {
        s.upgrade_attempted.insert(key);
    }
    s.summaries[key] = std::move(sm);
    s.updated_epoch_s = session_epoch_now_s();
    if (persist_ && persist_->active() && s.fingerprint != 0) {
        (void)persist_->save(s.fingerprint, s.summaries, s.ledger, s.updated_epoch_s, s.tenant_hash);
    }
    return true;
}

std::vector<LedgerSessionSnapshot> SessionStore::ledger_sessions() const {
    std::lock_guard lk(mu_);
    std::vector<LedgerSessionSnapshot> out;
    out.reserve(sessions_.size());
    for (const auto& s : sessions_) out.push_back({s.id, s.fingerprint, s.updated_epoch_s, s.ledger});
    std::sort(out.begin(), out.end(), [](const LedgerSessionSnapshot& a, const LedgerSessionSnapshot& b) {
        return a.updated_epoch_s > b.updated_epoch_s;
    });
    return out;
}

MutateResult SessionStore::mutate_ledger_item(std::string_view session_id, const std::string& item_id,
                                              LedgerAction action) {
    const SessionKey key = parse_session_key(session_id);
    if (!key.valid || item_id.empty()) return {};
    std::lock_guard lk(mu_);
    for (auto& s : sessions_) {
        const bool match = key.has_fp ? (s.fingerprint == key.fp) : (s.id == key.id);
        if (!match) continue;
        const MutateResult res = apply_ledger_action(s.ledger, item_id, action);
        if (res.ok) {
            s.frozen = Frozen{};
            s.recalled = Recalled{};
            s.updated_epoch_s = session_epoch_now_s();
            if (persist_ && persist_->active() && s.fingerprint != 0) {
                (void)persist_->save(s.fingerprint, s.summaries, s.ledger, s.updated_epoch_s, s.tenant_hash);
            }
        }
        return res;
    }
    if (key.has_fp && persist_ && persist_->active()) {
        std::unordered_map<uint64_t, SectionSummary> summaries;
        Ledger ledger;
        uint64_t stored_tenant = 0;
        if (!persist_->load(key.fp, summaries, ledger, std::nullopt, &stored_tenant)) return {};
        const MutateResult res = apply_ledger_action(ledger, item_id, action);
        if (res.ok) (void)persist_->save(key.fp, summaries, ledger, session_epoch_now_s(), stored_tenant);
        return res;
    }
    return {};
}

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
