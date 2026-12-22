// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Dropped-section archive of Lookback v2 sessions: what leaves the live history (rewrites, client compaction) stays
// searchable for recall within RAM caps, and its terms stay indexed (#74, #1637).
#include <algorithm>
#include <unordered_set>

#include "context/extractor.h"
#include "context/session.h"

namespace tona::context {

namespace {

constexpr size_t kArchiveToolClipChars = 4096;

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

// Evicts lowest-score archive entries from a single victim session with one copy instead of O(K * M) copies.
bool evict_archive_from_victim(std::shared_ptr<std::vector<ArchiveEntry>>& arc_ptr, size_t& session_chars,
                               size_t& total_chars, size_t cap) {
    if (!arc_ptr || arc_ptr->empty() || total_chars <= cap) return false;
    auto copy = std::make_shared<std::vector<ArchiveEntry>>(*arc_ptr);
    bool removed_any = false;
    while (total_chars > cap && !copy->empty()) {
        const auto victim = std::min_element(
            copy->begin(), copy->end(), [](const ArchiveEntry& a, const ArchiveEntry& b) { return a.score < b.score; });
        const size_t drop = victim->chars;
        copy->erase(victim);
        session_chars -= std::min(session_chars, drop);
        total_chars -= std::min(total_chars, drop);
        removed_any = true;
    }
    if (removed_any) arc_ptr = std::move(copy);
    return removed_any;
}

std::unordered_set<uint64_t> collect_live_keys(const std::vector<Section>& sections,
                                               const std::shared_ptr<std::vector<ArchiveEntry>>& archive) {
    std::unordered_set<uint64_t> live;
    live.reserve(sections.size() + (archive ? archive->size() : 0));
    for (const auto& sec : sections) {
        if (sec.closed) live.insert(sec.key);
    }
    if (archive) {
        for (const auto& e : *archive) live.insert(e.key);
    }
    return live;
}

}  // namespace

void SessionStore::archive_dropped(Session& s, size_t keep) {
    auto arc = std::make_shared<std::vector<ArchiveEntry>>(*s.archive);
    size_t total_chars = 0;
    for (const auto& e : *arc) total_chars += e.chars;

    // The last open section goes to the archive too: its text is exactly what a client compaction removes first
    for (const auto& sec : s.sections) {
        if (sec.first < keep) continue;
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
        if (const auto it = s.summaries.find(sec.key); it != s.summaries.end()) {
            entry.summary = it->second.text;
            entry.model = it->second.model;
        }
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
        if (!victim || !evict_archive_from_victim(victim->archive, victim->archive_chars, total, total_archive_cap_)) {
            break;
        }
        prune_stale_terms(*victim);
    }
}

void SessionStore::prune_stale_terms(Session& s) {
    if (!s.terms || s.terms->empty()) return;
    const auto live = collect_live_keys(s.sections, s.archive);
    const bool has_stale =
        std::any_of(s.terms->begin(), s.terms->end(), [&](const auto& kv) { return !live.contains(kv.first); });
    if (!has_stale) return;
    auto idx = std::make_shared<TermIndex>();
    idx->reserve(live.size());
    for (const auto& [k, v] : *s.terms) {
        if (live.contains(k)) (*idx)[k] = v;
    }
    s.terms = std::move(idx);
}

void SessionStore::index_terms(Session& s) {
    const auto live = collect_live_keys(s.sections, s.archive);
    bool need_add = false;
    for (const auto& sec : s.sections) {
        if (sec.closed && !s.terms->contains(sec.key)) {
            need_add = true;
            break;
        }
    }
    const bool has_stale =
        std::any_of(s.terms->begin(), s.terms->end(), [&](const auto& kv) { return !live.contains(kv.first); });
    if (!need_add && !has_stale) return;
    auto idx = std::make_shared<TermIndex>();
    idx->reserve(live.size());
    for (const auto& [k, v] : *s.terms) {
        if (live.contains(k)) (*idx)[k] = v;
    }
    for (const auto& sec : s.sections) {
        if (sec.closed && !idx->contains(sec.key)) {
            (*idx)[sec.key] = sorted_terms(s.msgs, sec.first, sec.last);
        }
    }
    s.terms = std::move(idx);
}

// Sections that leave the live history keep their rules and decisions: extraction normally waits until a section
// closes, and the last open section never closes once the history is replaced.
void SessionStore::extract_open_dropped(Session& s, size_t keep) {
    for (size_t idx = 0; idx < s.sections.size(); idx++) {
        const Section& sec = s.sections[idx];
        if (sec.first < keep || s.extracted.contains(sec.key)) continue;
        const std::vector<Message> part(s.msgs.begin() + static_cast<ptrdiff_t>(sec.first),
                                        s.msgs.begin() + static_cast<ptrdiff_t>(sec.last));
        extract_section(part, static_cast<int>(idx) + 1, s.ledger);
        s.extracted.insert(sec.key);
    }
}

}  // namespace tona::context
