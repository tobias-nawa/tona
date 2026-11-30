#include "context/session.h"

#include <algorithm>

namespace tona::context {

namespace {

// Identity of a conversation: its system messages and its first other message
uint64_t head_key_of(const std::vector<Message>& msgs, const std::vector<uint64_t>& hashes) {
    const size_t b = body_start(msgs);
    uint64_t h = hash64("head");
    for (size_t i = 0; i <= b && i < hashes.size(); i++)
        h = hash64(std::string_view((const char*)&hashes[i], sizeof(uint64_t)), h);
    return h;
}

size_t common_prefix(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
    size_t i = 0;
    while (i < a.size() && i < b.size() && a[i] == b[i]) i++;
    return i;
}

size_t message_tokens(const Message& m, const TokenCounter& count) {
    size_t n = 6 + count(m.content);
    for (const auto& c : m.calls) n += count(c.name) + count(c.args.dump());
    return n;
}

uint64_t prefix_hash(const std::vector<uint64_t>& hashes, size_t n) {
    uint64_t h = hash64("prefix");
    for (size_t i = 0; i < n && i < hashes.size(); i++)
        h = hash64(std::string_view((const char*)&hashes[i], sizeof(uint64_t)), h);
    return h;
}

}  // namespace

SessionStore::Session& SessionStore::locate(const std::vector<Message>& msgs, const std::vector<uint64_t>& hashes) {
    const uint64_t key = head_key_of(msgs, hashes);
    Session* best = nullptr;
    size_t best_len = 0;
    for (auto& s : sessions_) {
        if (s.head_key != key) continue;
        const size_t len = common_prefix(s.hashes, hashes);
        if (len > best_len) best = &s, best_len = len;
    }
    // The same start (system messages and first message) is the same conversation: when the harness drops or rewrites
    // its history, the sections that fell out stay in the archive of the session
    if (best && best_len > body_start(msgs)) return *best;
    if (sessions_.size() >= max_) {
        const auto old = std::min_element(sessions_.begin(), sessions_.end(),
                                          [](const Session& a, const Session& b) { return a.seen < b.seen; });
        sessions_.erase(old);
    }
    sessions_.emplace_back();
    sessions_.back().id = next_id_++;
    sessions_.back().head_key = key;
    return sessions_.back();
}

void SessionStore::archive_dropped(Session& s, size_t keep) const {
    auto arc = std::make_shared<std::vector<ArchiveEntry>>(*s.archive);
    for (const auto& sec : s.sections) {
        if (!sec.closed || sec.first < keep) continue;
        ArchiveEntry e;
        e.key = sec.key;
        e.msgs.assign(s.msgs.begin() + (ptrdiff_t)sec.first, s.msgs.begin() + (ptrdiff_t)sec.last);
        if (const auto it = s.summaries.find(sec.key); it != s.summaries.end()) e.summary = it->second.text;
        for (const auto& m : e.msgs) e.chars += m.content.size();
        arc->push_back(std::move(e));
    }
    size_t total = 0;
    for (const auto& e : *arc) total += e.chars;
    while (total > archive_cap_ && !arc->empty()) {  // the lowest score first, the oldest among equals
        const auto victim = std::min_element(
            arc->begin(), arc->end(), [](const ArchiveEntry& a, const ArchiveEntry& b) { return a.score < b.score; });
        total -= victim->chars;
        arc->erase(victim);
    }
    s.archive = std::move(arc);
}

void SessionStore::index_terms(Session& s) const {
    std::shared_ptr<TermIndex> idx;
    for (const auto& sec : s.sections) {
        if (!sec.closed || s.terms->contains(sec.key)) continue;
        if (!idx) idx = std::make_shared<TermIndex>(*s.terms);
        std::string text;
        for (size_t i = sec.first; i < sec.last; i++) text += transcript(s.msgs[i], 20000);
        std::vector<std::string> t = terms(text);
        std::sort(t.begin(), t.end());
        t.erase(std::unique(t.begin(), t.end()), t.end());
        (*idx)[sec.key] = std::move(t);
    }
    if (idx) s.terms = std::move(idx);
}

void SessionStore::extend(Session& s, const std::vector<Message>& msgs, const std::vector<uint64_t>& hashes,
                          const TokenCounter& count) {
    const size_t keep = common_prefix(s.hashes, hashes);
    if (keep < s.msgs.size()) archive_dropped(s, keep);
    s.msgs.resize(keep), s.hashes.resize(keep), s.tokens.resize(keep);
    for (size_t i = keep; i < msgs.size(); i++) {
        s.msgs.push_back(msgs[i]);
        s.hashes.push_back(hashes[i]);
        s.tokens.push_back(message_tokens(msgs[i], count));
    }
    if (s.frozen.valid() && s.frozen.prefix != prefix_hash(s.hashes, s.frozen.cut))
        s.frozen = Frozen{}, s.recalled = Recalled{};
    s.sections = split_sections(s.msgs, s.hashes, s.tokens, body_start(s.msgs), step_cap_);
    index_terms(s);
}

Snapshot SessionStore::observe(const std::vector<Message>& msgs, const TokenCounter& count) {
    std::vector<uint64_t> hashes;
    hashes.reserve(msgs.size());
    for (const auto& m : msgs) hashes.push_back(hash_message(m));
    std::lock_guard lk(mu_);
    Session& s = locate(msgs, hashes);
    extend(s, msgs, hashes, count);
    s.seen = std::chrono::steady_clock::now();
    Snapshot snap;
    snap.id = s.id;
    snap.hashes = s.hashes, snap.tokens = s.tokens, snap.sections = s.sections, snap.summaries = s.summaries;
    snap.evergreen = s.evergreen, snap.digest = s.digest, snap.review = s.review, snap.frozen = s.frozen;
    snap.recalled = s.recalled, snap.terms = s.terms, snap.archive = s.archive;
    return snap;
}

void SessionStore::set_frozen(uint64_t id, Frozen f) {
    std::lock_guard lk(mu_);
    const auto it = std::find_if(sessions_.begin(), sessions_.end(), [&](const auto& s) { return s.id == id; });
    if (it == sessions_.end()) return;
    f.prefix = prefix_hash(it->hashes, f.cut);
    it->frozen = std::move(f);
    it->recalled = Recalled{};
}

void SessionStore::set_recalled(uint64_t id, Recalled r) {
    std::lock_guard lk(mu_);
    const auto it = std::find_if(sessions_.begin(), sessions_.end(), [&](const auto& s) { return s.id == id; });
    if (it == sessions_.end()) return;
    auto arc = std::make_shared<std::vector<ArchiveEntry>>(*it->archive);
    for (auto& e : *arc)
        if (std::find(r.keys.begin(), r.keys.end(), e.key) != r.keys.end()) e.score = 1;
    it->archive = std::move(arc);
    it->recalled = std::move(r);
}

std::optional<SummaryWork> SessionStore::next_work() const {
    std::lock_guard lk(mu_);
    const Session* last = nullptr;
    for (const auto& s : sessions_)
        if (!last || s.seen > last->seen) last = &s;
    if (!last) return std::nullopt;
    const SectionSummary* before = nullptr;
    for (const auto& sec : last->sections) {
        if (!sec.closed) continue;
        if (last->summaries.contains(sec.key)) {
            before = &last->summaries.at(sec.key);
            continue;
        }
        SummaryWork w;
        if (before) w.previous = before->text.substr(0, 240);
        w.session = last->id, w.key = sec.key, w.tokens = sec.tokens;
        w.msgs.assign(last->msgs.begin() + (ptrdiff_t)sec.first, last->msgs.begin() + (ptrdiff_t)sec.last);
        w.evergreen_listing = last->evergreen.listing();
        return w;
    }
    return std::nullopt;
}

bool SessionStore::store_summary(uint64_t id, uint64_t key, SectionSummary sm, const std::string& edits, size_t cap) {
    std::lock_guard lk(mu_);
    for (auto& s : sessions_) {
        if (s.id != id) continue;
        const bool known = std::any_of(s.sections.begin(), s.sections.end(),
                                       [&](const Section& sec) { return sec.key == key && sec.closed; });
        if (!known) return false;
        const std::string scope = sm.scope;
        s.summaries[key] = std::move(sm);
        // The number of the section: its place among the sections of the session
        const auto at =
            std::find_if(s.sections.begin(), s.sections.end(), [&](const Section& x) { return x.key == key; });
        s.evergreen.apply(edits, scope, (int)(at - s.sections.begin()) + 1);
        s.evergreen.enforce_cap(cap);
        return true;
    }
    return false;
}

std::optional<DigestWork> SessionStore::next_digest_work() const {
    std::lock_guard lk(mu_);
    const Session* last = nullptr;
    for (const auto& s : sessions_)
        if (!last || s.seen > last->seen) last = &s;
    if (!last) return std::nullopt;
    size_t closed = 0;
    for (const auto& sec : last->sections) {
        if (!sec.closed) continue;
        if (closed++ < last->digest_sections) continue;
        const auto it = last->summaries.find(sec.key);
        if (it == last->summaries.end()) return std::nullopt;  // folded in order: wait for this one
        return DigestWork{last->id, last->digest, it->second.text, closed};
    }
    return std::nullopt;
}

bool SessionStore::store_digest(uint64_t id, std::string digest, size_t sections) {
    std::lock_guard lk(mu_);
    for (auto& s : sessions_) {
        if (s.id != id) continue;
        s.digest = std::move(digest), s.digest_sections = sections;
        return true;
    }
    return false;
}

int SessionStore::store_review(uint64_t id, std::string overview, const std::string& edits) {
    std::lock_guard lk(mu_);
    for (auto& s : sessions_) {
        if (s.id != id) continue;
        s.review = std::move(overview);
        return s.evergreen.apply(edits, "", (int)s.sections.size());
    }
    return -1;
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
    for (const auto& s : sessions_)
        for (const auto& sec : s.sections)
            if (sec.closed && !s.summaries.contains(sec.key)) n++;
    return n;
}

}  // namespace tona::context
