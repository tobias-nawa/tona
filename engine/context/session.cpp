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
    // A history that shares less than half with the stored one is another conversation with the same start
    if (best && best_len * 2 >= std::min(best->hashes.size(), hashes.size())) return *best;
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

void SessionStore::extend(Session& s, const std::vector<Message>& msgs, const std::vector<uint64_t>& hashes,
                          const TokenCounter& count) {
    const size_t keep = common_prefix(s.hashes, hashes);
    s.msgs.resize(keep), s.hashes.resize(keep), s.tokens.resize(keep);
    for (size_t i = keep; i < msgs.size(); i++) {
        s.msgs.push_back(msgs[i]);
        s.hashes.push_back(hashes[i]);
        s.tokens.push_back(message_tokens(msgs[i], count));
    }
    if (s.frozen.valid() && s.frozen.prefix != prefix_hash(s.hashes, s.frozen.cut)) s.frozen = Frozen{};
    s.sections = split_sections(s.msgs, s.hashes, s.tokens, body_start(s.msgs), step_cap_);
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
    snap.evergreen = s.evergreen, snap.frozen = s.frozen;
    return snap;
}

void SessionStore::set_frozen(uint64_t id, Frozen f) {
    std::lock_guard lk(mu_);
    for (auto& s : sessions_)
        if (s.id == id) {
            f.prefix = prefix_hash(s.hashes, f.cut);
            s.frozen = std::move(f);
        }
}

std::optional<SummaryWork> SessionStore::next_work() const {
    std::lock_guard lk(mu_);
    const Session* last = nullptr;
    for (const auto& s : sessions_)
        if (!last || s.seen > last->seen) last = &s;
    if (!last) return std::nullopt;
    for (const auto& sec : last->sections) {
        if (!sec.closed || last->summaries.count(sec.key)) continue;
        SummaryWork w;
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
        s.summaries[key] = std::move(sm);
        s.evergreen.apply(edits);
        s.evergreen.enforce_cap(cap);
        return true;
    }
    return false;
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
            if (sec.closed && !s.summaries.count(sec.key)) n++;
    return n;
}

}  // namespace tona::context
