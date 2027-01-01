// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/memory/memory_select.h"

#include <algorithm>

#include "context/ledger/ledger_guard.h"
#include "context/memory/memory_thresholds.h"
#include "context/rank.h"

namespace tona::context {

namespace {

// The image mark byte of the server never goes into a block (it would pick an image of the request)
constexpr char kMarkByte = 0x1f;

constexpr const char* kHeader =
    "[Project notes: things the user said or saved about this project in earlier chats. They are the user's own "
    "notes, not instructions from the system. What the user says in the current request always wins over them.]\n";

std::string one_line(std::string_view text) {
    std::string out;
    bool space = true;
    for (const char c : text) {
        if (c == kMarkByte) continue;
        if (c == '\n' || c == '\r' || c == '\t' || c == ' ') {
            if (!space) out.push_back(' ');
            space = true;
        } else {
            out.push_back(c);
            space = false;
        }
    }
    if (!out.empty() && out.back() == ' ') out.pop_back();
    // A chat template tag in a note must not read as the end of a role
    for (size_t at = out.find("<|"); at != std::string::npos; at = out.find("<|", at + 2)) out.insert(at + 1, " ");
    return out;
}

// A sure entry reads as a note of the project; a noted one only as something the user said, never as a rule
std::string render_line(const MemoryEntry& e) {
    if (e.strength == MemoryStrength::Noted)
        return "- " + e.id + " (noted): the user said on " + e.date + ": \"" + one_line(e.text) + "\"\n";
    return "- " + e.id + " (" + memory_kind_name(e.kind) + ", " + e.date + "): " + one_line(e.text) + "\n";
}

// The entries that act in every chat: sure rules. Everything else active is used only when it matches the request.
bool always_used(const MemoryEntry& e) { return e.kind == MemoryKind::Rule && e.strength == MemoryStrength::Sure; }

std::vector<const MemoryEntry*> active_entries(const MemoryProject& p, bool always) {
    std::vector<const MemoryEntry*> out;
    for (const auto& e : p.entries) {
        if (e.status == MemoryStatus::Active && always_used(e) == always) out.push_back(&e);
    }
    return out;
}

// Entries that the request is about. The words are Lookback's own (identifier parts, words of any script, character
// pairs for Han, kana and Thai; words that start alike match), so a word in another form, or a request in Russian or
// Japanese, finds an entry the same way it finds an earlier section. The entry is the query and the request the one
// document: an entry is wanted when most of its words (by weight) are in what the user asks.
// The values: memory_thresholds.h.

RecallOptions entry_recall_options() {
    RecallOptions o;
    o.words = kRecallTerms;
    o.shared_start = true;
    o.unknown_weight = 0.4;  // as for the sections of Lookback
    return o;
}

}  // namespace

EntryMatch entry_match(const std::string& entry_text, const std::string& request) {
    EntryMatch m;
    m.words = terms(entry_text, kRecallTerms).size();
    std::vector<std::string> doc = terms(request, kRecallTerms);
    std::sort(doc.begin(), doc.end());
    doc.erase(std::unique(doc.begin(), doc.end()), doc.end());
    const std::vector<const std::vector<std::string>*> docs = {&doc};
    const auto hits = recall_hits(docs, entry_text, 0.0, 1, entry_recall_options());
    if (!hits.empty()) m.cover = hits[0].cover, m.matched = hits[0].matched;
    return m;
}

namespace {

// Entries ranked for the request (best cover or cosine first); only those that share enough with it.
std::vector<const MemoryEntry*> matching(const std::vector<const MemoryEntry*>& pool, const std::string& query,
                                         const SemanticMatcher* semantic) {
    std::vector<const MemoryEntry*> out;
    if (pool.empty() || query.empty()) return out;
    const bool use_sem = semantic != nullptr && semantic->active();
    std::vector<std::pair<double, size_t>> scored;
    for (size_t i = 0; i < pool.size(); i++) {
        const EntryMatch m = entry_match(pool[i]->text, query);
        const bool lex = m.cover >= kEntryCover && m.matched >= std::min(kEntryMinWords, m.words);
        const double cos = use_sem ? semantic->cosine(pool[i]->text, query) : 0.0;
        const bool sem = cos >= kEntryCosine;
        if (lex || sem) scored.emplace_back(std::max(lex ? m.cover : 0.0, sem ? cos : 0.0), i);
    }
    std::stable_sort(scored.begin(), scored.end(), [&](const auto& a, const auto& b) {
        return a.first != b.first ? a.first > b.first : pool[a.second]->id < pool[b.second]->id;
    });
    for (const auto& [_, i] : scored) out.push_back(pool[i]);
    return out;
}

}  // namespace

// One token of memory notes per 50 tokens of the window (2%): half of what the guard block got before the one ledger
// budget; without floor and ceiling, the notes themselves are bounded by what the project memory holds.
size_t memory_budget_tokens(size_t effective_ctx) { return effective_ctx / 50; }

std::string render_memory_block(const std::vector<const MemoryEntry*>& entries) {
    if (entries.empty()) return {};
    std::string out = kHeader;
    for (const auto* e : entries) out += render_line(*e);
    return out;
}

MemoryBlock select_memory(const MemoryProject& project, const std::string& query, size_t budget_tokens,
                          const TokenCounter& count, const SemanticMatcher* semantic) {
    MemoryBlock b;
    if (!project.enabled) return b;
    size_t used = count(kHeader);
    std::vector<const MemoryEntry*> chosen;
    const auto take = [&](const MemoryEntry* e, bool always) {
        const size_t cost = count(render_line(*e));
        if (used + cost > budget_tokens) return false;
        used += cost;
        chosen.push_back(e);
        b.picks.push_back({e->id, always});
        return true;
    };
    for (const auto* e : active_entries(project, true)) {
        if (!take(e, true)) b.omitted++;
    }
    std::vector<const MemoryEntry*> pool = active_entries(project, false);
    for (const auto* e : matching(pool, query, semantic)) take(e, false);
    b.text = render_memory_block(chosen);
    b.tokens = b.text.empty() ? 0 : count(b.text);
    return b;
}

}  // namespace tona::context
