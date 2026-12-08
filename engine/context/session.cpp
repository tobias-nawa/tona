// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/session.h"

#include <algorithm>
#include <charconv>

#include "base/host_mem.h"
#include "context/extractor.h"
#include "context/persist.h"

namespace tona::context {

namespace {

constexpr size_t kArchiveToolClipChars = 4096;

int64_t session_epoch_now_s() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch())
        .count();
}

uint64_t session_fingerprint(const std::vector<Message>& msgs, const std::vector<uint64_t>& hashes) {
    if (hashes.empty()) return 0;
    const size_t body = body_start(msgs);
    const size_t count = std::min(hashes.size(), body + 1);
    return prefix_hash(hashes, count);
}

size_t common_prefix(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) i++;
    return i;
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

}  // namespace

size_t archive_cap_for_ram(uint64_t host_ram_bytes) {
    constexpr size_t kMinCap = size_t{4} << 20;   // 4 MiB floor for small 8 GB laptops
    constexpr size_t kMaxCap = size_t{32} << 20;  // 32 MiB ceiling for 64 GB+ workstations
    if (host_ram_bytes == 0) return size_t{8} << 20;
    const uint64_t scaled = host_ram_bytes / 1024ULL;
    const size_t clamped = static_cast<size_t>(std::min<uint64_t>(scaled, kMaxCap));
    return std::clamp(clamped, kMinCap, kMaxCap);
}

size_t default_archive_cap() { return archive_cap_for_ram(tona::base::total_ram_bytes()); }

SessionStore::SessionStore(size_t max_sessions, size_t step_cap, size_t archive_chars,
                           std::shared_ptr<PersistStore> persist)
    : max_sessions_(std::max<size_t>(1, max_sessions)),
      step_cap_(step_cap),
      archive_cap_(archive_chars),
      persist_(std::move(persist)) {}

SessionStore::Session& SessionStore::locate(const std::vector<Message>& msgs, const std::vector<uint64_t>& hashes) {
    size_t best_idx = sessions_.size();
    size_t best_overlap = 0;
    const size_t body = body_start(msgs);
    for (size_t i = 0; i < sessions_.size(); i++) {
        const size_t cp = common_prefix(sessions_[i].hashes, hashes);
        const size_t need = std::max<size_t>(body + 1, std::min(sessions_[i].hashes.size(), hashes.size()) / 2);
        if (cp >= need && cp > best_overlap) {
            best_overlap = cp;
            best_idx = i;
        }
    }
    if (best_idx < sessions_.size()) return sessions_[best_idx];

    if (sessions_.size() >= max_sessions_) {
        const auto oldest = std::min_element(sessions_.begin(), sessions_.end(),
                                             [](const Session& a, const Session& b) { return a.seen < b.seen; });
        sessions_.erase(oldest);
    }
    Session fresh;
    fresh.id = next_id_++;
    fresh.fingerprint = session_fingerprint(msgs, hashes);
    if (persist_ && persist_->active() && fresh.fingerprint != 0) {
        (void)persist_->load(fresh.fingerprint, fresh.summaries, fresh.ledger);
    }
    sessions_.push_back(std::move(fresh));
    return sessions_.back();
}

void SessionStore::archive_dropped(Session& s, size_t keep) const {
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
    s.sections = split_sections(s.msgs, s.hashes, s.tokens, body_start(s.msgs), step_cap_);
    index_terms(s);
    extract_closed(s);
}

Snapshot SessionStore::observe(const std::vector<Message>& msgs, const TokenCounter& count) {
    std::vector<uint64_t> hashes;
    hashes.reserve(msgs.size());
    for (const auto& m : msgs) hashes.push_back(hash_message(m));
    std::lock_guard lk(mu_);
    Session& s = locate(msgs, hashes);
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
    const auto it = std::find_if(sessions_.begin(), sessions_.end(), [&](const Session& s) { return s.id == id; });
    if (it == sessions_.end()) return;
    f.prefix = prefix_hash(it->hashes, f.cut);
    it->frozen = std::move(f);
    it->recalled = Recalled{};
}

void SessionStore::set_recalled(uint64_t id, Recalled r) {
    std::lock_guard lk(mu_);
    const auto it = std::find_if(sessions_.begin(), sessions_.end(), [&](const Session& s) { return s.id == id; });
    if (it == sessions_.end()) return;
    auto arc = std::make_shared<std::vector<ArchiveEntry>>(*it->archive);
    for (auto& e : *arc) {
        if (std::find(r.keys.begin(), r.keys.end(), e.key) != r.keys.end()) e.score = 1.0;
    }
    it->archive = std::move(arc);
    it->recalled = std::move(r);
}

namespace {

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

std::optional<SummaryWork> SessionStore::next_work() const {
    std::lock_guard lk(mu_);
    const Session* last = nullptr;
    for (const auto& s : sessions_) {
        if (!last || s.seen > last->seen) last = &s;
    }
    if (!last) return std::nullopt;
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
    for (auto& s : sessions_) {
        if (s.id != id) continue;
        const auto at = std::find_if(s.sections.begin(), s.sections.end(),
                                     [&](const Section& sec) { return sec.key == key && sec.closed; });
        if (at == s.sections.end()) return false;
        const int section_id = static_cast<int>(at - s.sections.begin()) + 1;
        const std::string scope = sm.scope;
        if (!raw_diff.empty()) {
            std::string section_text;
            for (size_t i = at->first; i < at->last && i < s.msgs.size(); i++)
                section_text += transcript(s.msgs[i], 1500);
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
            (void)persist_->save(s.fingerprint, s.summaries, s.ledger, s.updated_epoch_s);
        }
        return true;
    }
    return false;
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
                (void)persist_->save(s.fingerprint, s.summaries, s.ledger, s.updated_epoch_s);
            }
        }
        return res;
    }
    if (key.has_fp && persist_ && persist_->active()) {
        std::unordered_map<uint64_t, SectionSummary> summaries;
        Ledger ledger;
        if (!persist_->load(key.fp, summaries, ledger)) return {};
        const MutateResult res = apply_ledger_action(ledger, item_id, action);
        if (res.ok) (void)persist_->save(key.fp, summaries, ledger, session_epoch_now_s());
        return res;
    }
    return {};
}

void SessionStore::clear() {
    std::lock_guard lk(mu_);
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

}  // namespace tona::context
