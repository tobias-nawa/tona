// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/ledger/ledger_guard.h"

#include <algorithm>
#include <cctype>
#include <numeric>

#include "context/extractor.h"
#include "context/rank.h"
#include "context/section.h"

namespace tona::context {

namespace {

constexpr size_t kMinVerbatimChars = 8;
constexpr size_t kMaxAnchorsChecked = 3;
// Ledger share of the effective window: 20% summary budget * 55% for the head ledger (compact_head.cpp) + 4%
constexpr size_t kLedgerShareNum = 3;
constexpr size_t kLedgerShareDen = 20;

// The server marks image positions with this byte. Ledger text may carry a literal one; in the guard block it would
// pick an image of the request, so the block never holds it.
constexpr unsigned char kMarkByte = 0x1f;

std::string without_marks(std::string text) {
    std::erase(text, static_cast<char>(kMarkByte));
    return text;
}

bool guarded_kind(LedgerKind k) { return k != LedgerKind::FileState; }

// Lower number is added first
int priority(const LedgerItem& it) {
    if (it.pinned) return 0;
    switch (it.kind) {
        case LedgerKind::Rule:
            return 1;
        case LedgerKind::Decision:
            return 2;
        case LedgerKind::OpenTask:
            return 3;
        case LedgerKind::Goal:
            return 4;
        default:
            return 5;
    }
}

std::string strip_ellipsis(std::string_view t) {
    std::string s = trim(t);
    if (s.size() > 3 && s.ends_with("...")) s.resize(s.size() - 3);
    return s;
}

// The verbatim words stay together with the turn they came from
std::string render_line(const LedgerItem& it) {
    std::string line = "- " + it.id + " (" + ledger_kind_name(it.kind) + "): " + without_marks(it.text);
    if (it.section_id > 0 && it.section_id < 100000) line += " [turn " + std::to_string(it.section_id) + "]";
    return line + "\n";
}

constexpr const char* kHeader =
    "[Lookback ledger: active items from earlier in this session that are no longer in the visible history]\n";

// The words of an item for matching: its text and anchors, sorted and unique
std::vector<std::string> item_terms(const LedgerItem& item) {
    std::string text = item.text;
    for (const auto& a : item.anchors) text += " " + a;
    std::vector<std::string> t = terms(text, kRecallTerms);
    std::sort(t.begin(), t.end());
    t.erase(std::unique(t.begin(), t.end()), t.end());
    return t;
}

RecallOptions fit_options() {
    RecallOptions o;
    o.words = kRecallTerms;
    o.shared_start = true;
    return o;
}

}  // namespace

size_t ledger_budget_tokens(size_t effective_ctx) { return effective_ctx * kLedgerShareNum / kLedgerShareDen; }

size_t guard_budget_tokens(size_t effective_ctx, size_t head_ledger_tokens) {
    const size_t whole = ledger_budget_tokens(effective_ctx);
    return whole > head_ledger_tokens ? whole - head_ledger_tokens : 0;
}

std::string normalize_for_match(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    bool space = true;
    for (const char ch : text) {
        const auto c = static_cast<unsigned char>(ch);
        if (c == kMarkByte) continue;  // image marks never take part in matching
        if (std::isspace(c) != 0) {
            if (!space) out.push_back(' ');
            space = true;
            continue;
        }
        space = false;
        out.push_back(c < 0x80 ? static_cast<char>(std::tolower(c)) : ch);
    }
    if (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

std::string prompt_match_text(const std::vector<Message>& msgs) {
    std::string all;
    for (const auto& m : msgs) {
        all += m.content;
        all.push_back('\n');
        for (const auto& c : m.calls) {
            all += c.name;
            all += c.args.dump(-1, ' ', false, json::error_handler_t::replace);
            all.push_back('\n');
        }
    }
    return normalize_for_match(all);
}

bool item_in_prompt(const LedgerItem& item, const std::string& norm_prompt) {
    const std::string text = normalize_for_match(strip_ellipsis(item.text));
    if (!text.empty() && text.size() >= kMinVerbatimChars && norm_prompt.contains(text)) return true;
    const bool derived = item.kind == LedgerKind::Fact && !item.anchors.empty();
    if (!derived) return !text.empty() && norm_prompt.contains(text);
    const size_t n = std::min(item.anchors.size(), kMaxAnchorsChecked);
    for (size_t i = 0; i < n; i++) {
        const std::string a = normalize_for_match(item.anchors[i]);
        if (a.empty() || !norm_prompt.contains(a)) return false;
    }
    return true;
}

Ledger guard_ledger(const Snapshot& snap, const std::vector<Message>& msgs) {
    Ledger out = snap.ledger;
    for (size_t idx = 0; idx < snap.sections.size(); idx++) {
        const Section& sec = snap.sections[idx];
        if (snap.extracted.contains(sec.key) || sec.last > msgs.size()) continue;
        const std::vector<Message> part(msgs.begin() + static_cast<ptrdiff_t>(sec.first),
                                        msgs.begin() + static_cast<ptrdiff_t>(sec.last));
        extract_section(part, static_cast<int>(idx) + 1, out);
    }
    return out;
}

std::string ledger_guard_line(const LedgerItem& item) { return render_line(item); }

std::vector<std::string> shown_ids(std::string_view text) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t eol = text.find('\n', pos);
        if (eol == std::string_view::npos) eol = text.size();
        const std::string_view line = text.substr(pos, eol - pos);
        pos = eol + 1;
        if (!line.starts_with("- ")) continue;
        std::string_view rest = line.substr(2);
        const bool bracket = rest.starts_with('[');
        if (bracket) rest.remove_prefix(1);
        size_t end = 0;
        while (end < rest.size() && std::isalnum(static_cast<unsigned char>(rest[end])) != 0) end++;
        if (end == 0 || std::isupper(static_cast<unsigned char>(rest[0])) == 0) continue;
        if (!bracket && end < rest.size() && rest[end] != ' ') continue;
        if (bracket && (end >= rest.size() || rest[end] != ']')) continue;
        out.emplace_back(rest.substr(0, end));
    }
    return out;
}

std::vector<const LedgerItem*> fitting_items(const std::vector<const LedgerItem*>& items, std::string_view request,
                                             double min_cover, size_t min_terms) {
    std::vector<std::vector<std::string>> terms_of(items.size());
    std::vector<const std::vector<std::string>*> docs;
    for (size_t i = 0; i < items.size(); i++) {
        terms_of[i] = item_terms(*items[i]);
        docs.push_back(&terms_of[i]);
    }
    std::vector<const LedgerItem*> out;
    if (request.empty()) return out;
    for (const auto& h : recall_hits(docs, std::string(request), min_cover, min_terms, fit_options())) {
        out.push_back(items[h.cand]);
    }
    return out;
}

std::vector<const LedgerItem*> order_by_fit(std::vector<const LedgerItem*> items, std::string_view request,
                                            bool rules_first) {
    std::vector<std::vector<std::string>> terms_of(items.size());
    std::vector<const std::vector<std::string>*> docs;
    for (size_t i = 0; i < items.size(); i++) {
        terms_of[i] = item_terms(*items[i]);
        docs.push_back(&terms_of[i]);
    }
    const RecallOptions opts = fit_options();
    std::vector<double> cover(items.size(), 0.0);
    if (!request.empty()) {
        for (const auto& h : recall_hits(docs, std::string(request), 0.0, 1, opts)) cover[h.cand] = h.cover;
    }
    std::vector<size_t> idx(items.size());
    std::iota(idx.begin(), idx.end(), size_t{0});
    const auto group = [&](size_t i) {
        if (items[i]->pinned) return 0;
        if (rules_first && items[i]->kind == LedgerKind::Rule) return 1;
        return 2;
    };
    std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
        if (group(a) != group(b)) return group(a) < group(b);
        return group(a) == 2 && cover[a] > cover[b];
    });
    std::vector<const LedgerItem*> out;
    out.reserve(items.size());
    for (const size_t i : idx) out.push_back(items[i]);
    return out;
}

GuardResult guard_missing(const Ledger& ledger, const std::string& norm_prompt, size_t budget_tokens,
                          const TokenCounter& count, std::string_view request) {
    GuardResult r;
    std::vector<const LedgerItem*> missing;
    for (const auto& it : ledger.items()) {
        if (it.status != LedgerStatus::Active || !guarded_kind(it.kind)) continue;
        r.checked++;
        if (!item_in_prompt(it, norm_prompt)) missing.push_back(&it);
    }
    r.missing = missing.size();
    if (missing.empty()) return r;
    std::stable_sort(missing.begin(), missing.end(),
                     [](const LedgerItem* a, const LedgerItem* b) { return priority(*a) < priority(*b); });
    missing = order_by_fit(std::move(missing), request);
    std::string body;
    size_t used = count(kHeader);
    for (const LedgerItem* it : missing) {
        const std::string line = render_line(*it);
        const size_t cost = count(line);
        if (used + cost > budget_tokens) continue;
        used += cost;
        body += line;
        r.added++;
    }
    if (r.added > 0) r.block = std::string(kHeader) + body;
    return r;
}

GuardResult guard_head(const Ledger& ledger, std::vector<Message>& msgs, size_t head_last, size_t budget_tokens,
                       const TokenCounter& count) {
    const size_t body = body_start(msgs);
    if (body >= msgs.size()) return {};
    GuardResult r = guard_missing(ledger, prompt_match_text(msgs), budget_tokens, count);
    if (r.block.empty()) return r;
    head_last = std::clamp(head_last, body, msgs.size() - 1);
    if (msgs[head_last].role == "user" || msgs[head_last].role == "assistant") {
        msgs[head_last].content += "\n\n" + r.block;
    } else {
        msgs.insert(msgs.begin() + static_cast<ptrdiff_t>(head_last) + 1, Message{"user", r.block, "", {}});
    }
    return r;
}

GuardResult guard_instruction(const Ledger& ledger, std::vector<Message>& msgs, size_t index, size_t budget_tokens,
                              const TokenCounter& count, std::string_view stored) {
    if (index >= msgs.size()) return {};
    std::vector<Message> visible(msgs.begin(), msgs.begin() + static_cast<ptrdiff_t>(index));
    if (!stored.empty()) {
        for (Message& m : visible) {
            const size_t at = m.content.find(stored);
            if (at != std::string::npos) m.content.erase(at, stored.size());
        }
    }
    GuardResult r = guard_missing(ledger, prompt_match_text(visible), budget_tokens, count);
    if (r.block.empty()) return r;
    msgs[index].content = r.block + "\n" + msgs[index].content;
    return r;
}

}  // namespace tona::context
