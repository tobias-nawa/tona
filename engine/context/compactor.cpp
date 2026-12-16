// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/compactor.h"

#include <algorithm>
#include <numeric>

#include "context/extractor.h"
#include "context/summary.h"
#include "context/tool_digest.h"

namespace tona::context {

namespace {

constexpr const char* kAck = "Understood. I will continue from this active ledger and compacted context.";

std::string join_text(const std::vector<Message>& msgs, size_t first, size_t last, size_t chars) {
    std::string out;
    for (size_t i = first; i < last && i < msgs.size(); i++) out += transcript(msgs[i], chars);
    return out;
}

size_t tail_start(const Snapshot& snap, const std::vector<Message>& msgs, size_t budget, size_t floor) {
    size_t cut = snap.sections.back().first;
    size_t used = snap.sections.back().tokens;
    for (size_t i = snap.sections.size() - 1; i-- > 0;) {
        if (used + snap.sections[i].tokens > budget || snap.sections[i].first < floor) break;
        used += snap.sections[i].tokens;
        cut = snap.sections[i].first;
    }
    return align_tail_cut(msgs, cut, floor);
}

std::string relevance_query(const std::vector<Message>& msgs, size_t from) {
    std::string q;
    size_t n = 0;
    for (size_t i = msgs.size(); i-- > from && n < 6; n++) q.insert(0, transcript(msgs[i], 600));
    return clip(q, 4000);
}

// Builds an up-to-date ledger including any unextracted (e.g. open tail) sections so recent reversals immediately
// supersede older items and scrub stale lines from older summaries.
Ledger effective_ledger(const Snapshot& snap, const std::vector<Message>& msgs) {
    Ledger out = snap.ledger;
    for (size_t idx = 0; idx < snap.sections.size(); idx++) {
        const Section& sec = snap.sections[idx];
        if (snap.extracted.contains(sec.key)) continue;
        const std::vector<Message> part(msgs.begin() + static_cast<ptrdiff_t>(sec.first),
                                        msgs.begin() + static_cast<ptrdiff_t>(sec.last));
        extract_section(part, static_cast<int>(idx) + 1, out);
    }
    return out;
}

struct Entry {
    size_t section = 0;
    std::string text;
    size_t tokens = 0;
    bool digest = false;
};

Entry make_entry(const Snapshot& snap, const std::vector<Message>& msgs, size_t s,
                 const std::unordered_map<std::string, std::string>& sup_anchors, const TokenCounter& count) {
    const Section& sec = snap.sections[s];
    Entry e;
    e.section = s;
    const auto it = snap.summaries.find(sec.key);
    std::string body;
    if (it != snap.summaries.end() && !it->second.text.empty()) {
        body = it->second.text;
    } else {
        const std::vector<Message> part(msgs.begin() + static_cast<ptrdiff_t>(sec.first),
                                        msgs.begin() + static_cast<ptrdiff_t>(sec.last));
        body = digest(part);
        e.digest = true;
    }
    body = scrub_superseded(body, sup_anchors);
    e.text = "### Section " + std::to_string(s + 1) +
             (it != snap.summaries.end() && !it->second.scope.empty() ? " (" + it->second.scope + ")" : "") + "\n" +
             body + "\n";
    e.tokens = count(e.text);
    return e;
}

std::vector<size_t> select_entries(const Snapshot& snap, const std::vector<Message>& msgs,
                                   const std::vector<Entry>& entries, const Ledger& ledger, const CompactParams& p,
                                   size_t budget) {
    std::vector<size_t> chosen;
    if (!p.ranking) {
        size_t used = 0;
        for (size_t i = entries.size(); i-- > 0;) {
            if (used + entries[i].tokens <= budget) {
                used += entries[i].tokens;
                chosen.push_back(i);
            }
        }
    } else {
        const HistoryIndex index(msgs, snap.sections, ledger.superseded_sections());
        std::vector<Candidate> cands;
        cands.reserve(entries.size());
        for (const auto& e : entries) {
            const Section& sec = snap.sections[e.section];
            Candidate c;
            c.section = e.section;
            c.summary = e.text;
            c.tokens = e.tokens;
            c.items = anchors(clip_middle(join_text(msgs, sec.first, sec.last, 4000), 24000, 8000), 40);
            c.was_selected =
                std::find(snap.frozen.keys.begin(), snap.frozen.keys.end(), sec.key) != snap.frozen.keys.end();
            c.f = index.features(e.section);
            cands.push_back(std::move(c));
        }
        const auto ranked =
            rank_sections(msgs, snap.sections, cands, relevance_query(msgs, snap.sections.back().first), p.weights);
        chosen = select_by_value(ranked, cands, budget, p.weights);
    }
    std::sort(chosen.begin(), chosen.end());
    return chosen;
}

std::string context_text(const std::string& rendered_ledger, const std::vector<Entry>& entries,
                         const std::vector<size_t>& chosen, size_t left_out) {
    std::string out =
        "[Context compacted by Lookback v2. Only currently active rules, decisions, facts, and file states appear "
        "below; superseded items are excluded. Recent turns follow verbatim.]\n\n";
    if (!rendered_ledger.empty()) out += "## Active ledger\n" + rendered_ledger + "\n";
    if (!chosen.empty()) {
        out += "## Earlier sections (oldest first)\n";
        for (const size_t i : chosen) out += entries[i].text;
    }
    if (left_out > 0) out += "\n(" + std::to_string(left_out) + " older sections omitted.)\n";
    return out;
}

Frozen build_frozen(const Snapshot& snap, const std::vector<Message>& msgs, size_t cut, const std::string& text,
                    const std::vector<uint64_t>& keys) {
    Frozen f;
    f.cut = cut;
    f.prefix = prefix_hash(snap.hashes, cut);
    f.keys = keys;
    const size_t body = body_start(msgs);
    f.head.assign(msgs.begin(), msgs.begin() + static_cast<ptrdiff_t>(body));
    f.head.push_back({"user", text, "", {}});
    f.head_tokens = std::accumulate(snap.tokens.begin(), snap.tokens.begin() + static_cast<ptrdiff_t>(cut), size_t{0});
    return f;
}

std::vector<Message> assemble(const Frozen& f, const Recalled& rec, const std::vector<Message>& msgs) {
    std::vector<Message> out = f.head;
    const bool tail_user = f.cut < msgs.size() && msgs[f.cut].role == "user";
    if (!rec.text.empty()) {
        out.push_back({"assistant", kAck, "", {}});
        out.push_back({"user", rec.text, "", {}});
        if (tail_user) out.push_back({"assistant", "Noted. I will use the recalled context.", "", {}});
    } else if (tail_user) {
        out.push_back({"assistant", kAck, "", {}});
    }
    out.insert(out.end(), msgs.begin() + static_cast<ptrdiff_t>(f.cut), msgs.end());
    return out;
}

size_t head_cost(const Frozen& f, const Recalled& rec, const TokenCounter& count) {
    size_t n = 40 + rec.tokens;
    for (const auto& m : f.head) n += 6 + count(m.content);
    return n;
}

struct RecallCand {
    uint64_t key = 0;
    const std::vector<std::string>* terms = nullptr;
    const Message* first = nullptr;
    size_t n = 0;
    std::string summary;
};

std::vector<RecallCand> recall_candidates(const Snapshot& snap, const std::vector<Message>& msgs, size_t cut) {
    std::vector<RecallCand> out;
    const size_t body = body_start(msgs);
    const auto add = [&](uint64_t key, const Message* first, size_t n, std::string summary) {
        if (!snap.terms) return;
        const auto t = snap.terms->find(key);
        const auto& rk = snap.recalled.keys;
        if (t == snap.terms->end() || std::find(rk.begin(), rk.end(), key) != rk.end()) return;
        out.push_back({key, &t->second, first, n, std::move(summary)});
    };
    for (const auto& sec : snap.sections) {
        if (!sec.closed || sec.first < body || sec.last > cut) continue;
        const auto it = snap.summaries.find(sec.key);
        add(sec.key, &msgs[sec.first], sec.last - sec.first, it == snap.summaries.end() ? "" : it->second.text);
    }
    if (snap.archive) {
        for (const auto& e : *snap.archive) add(e.key, e.msgs.data(), e.msgs.size(), e.summary);
    }
    return out;
}

std::string current_request(const std::vector<Message>& msgs) {
    size_t from = msgs.size();
    while (from > 0 && !(msgs[from - 1].role == "user" && !msgs[from - 1].content.empty())) from--;
    std::string q;
    for (size_t i = from > 0 ? from - 1 : 0; i < msgs.size(); i++) q += transcript(msgs[i], 800);
    return clip(q, 3000);
}

std::string recall_text(const RecallCand& c, size_t cap_tokens,
                        const std::unordered_map<std::string, std::string>& sup_anchors, const TokenCounter& count) {
    std::string orig;
    for (size_t i = 0; i < c.n; i++) orig += transcript(c.first[i], 1500);
    orig = scrub_superseded(orig, sup_anchors);
    if (count(orig) <= cap_tokens) return "### Earlier section (verbatim)\n" + orig + "\n";
    if (!c.summary.empty()) return "### Earlier section (summary)\n" + scrub_superseded(c.summary, sup_anchors) + "\n";
    return "### Earlier section (clipped)\n" + clip_middle(orig, cap_tokens * 2, cap_tokens) + "\n";
}

Recalled update_recall(const Snapshot& snap, const std::vector<Message>& msgs, size_t cut,
                       const std::unordered_map<std::string, std::string>& sup_anchors, const CompactParams& p,
                       const TokenCounter& count) {
    Recalled rec = snap.recalled;
    const size_t budget = static_cast<size_t>(p.recall_frac * static_cast<double>(effective_ctx(p)));
    const auto cands = recall_candidates(snap, msgs, cut);
    std::vector<const std::vector<std::string>*> docs;
    docs.reserve(cands.size());
    for (const auto& c : cands) docs.push_back(c.terms);
    const auto hits = recall_hits(docs, current_request(msgs), p.recall_cover, 2);
    size_t added = 0;
    for (const auto& h : hits) {
        if (added >= p.recall_sections || rec.tokens >= budget) break;
        const std::string t =
            recall_text(cands[h.cand], std::max<size_t>(budget / p.recall_sections, 1), sup_anchors, count);
        const size_t n = count(t);
        if (rec.tokens + n > budget) continue;
        if (rec.text.empty()) rec.text = "[Recalled context: earlier work relevant to the current request]\n\n";
        rec.text += t;
        rec.tokens += n;
        rec.keys.push_back(cands[h.cand].key);
        added++;
    }
    return rec;
}

bool compact_fresh(Compacted& r, const Snapshot& snap, const std::vector<Message>& msgs, const CompactParams& p,
                   const TokenCounter& count, size_t cut) {
    const size_t body = body_start(msgs);
    Ledger ledger = effective_ledger(snap, msgs);
    const auto sup_anchors = ledger.superseded_anchors();

    std::vector<Entry> entries;
    for (size_t s = 0; s < snap.sections.size() && snap.sections[s].last <= cut; s++) {
        if (snap.sections[s].first >= body) entries.push_back(make_entry(snap, msgs, s, sup_anchors, count));
    }
    if (entries.empty()) return false;

    // Continuous budget formula: active ledger gets up to 55% of summary_budget (clamped to [220, 2200] tokens)
    // so tight 4K budgets keep every active rule/decision without starving ranked sections.
    const size_t eff_ctx = effective_ctx(p);
    const size_t summary_budget = static_cast<size_t>(p.summary_frac * static_cast<double>(eff_ctx));
    const size_t ledger_tokens_cap = std::clamp(summary_budget * 55 / 100, size_t{220}, size_t{2200});
    ledger.enforce_budget(ledger_tokens_cap * 4);
    const std::string rendered_ledger = ledger.render(ledger_tokens_cap * 4);
    const size_t ledger_tokens = count(rendered_ledger);
    const size_t section_budget = summary_budget > ledger_tokens ? summary_budget - ledger_tokens : 0;

    const auto chosen = select_entries(snap, msgs, entries, ledger, p, section_budget);
    std::vector<uint64_t> keys;
    keys.reserve(chosen.size());
    for (const size_t i : chosen) keys.push_back(snap.sections[entries[i].section].key);

    const std::string text = context_text(rendered_ledger, entries, chosen, entries.size() - chosen.size());
    r.frozen = build_frozen(snap, msgs, cut, text, keys);
    r.frozen.built_n_ctx = eff_ctx;
    r.msgs = assemble(r.frozen, Recalled{}, msgs);
    r.rewritten = true;
    r.fresh = true;
    r.sections_old = entries.size();
    r.sections_kept = chosen.size();
    r.digests =
        static_cast<size_t>(std::count_if(chosen.begin(), chosen.end(), [&](size_t i) { return entries[i].digest; }));
    return true;
}

Frozen system_head(const Snapshot& snap, const std::vector<Message>& msgs) {
    Frozen f;
    f.cut = body_start(msgs);
    f.prefix = prefix_hash(snap.hashes, f.cut);
    f.head.assign(msgs.begin(), msgs.begin() + static_cast<ptrdiff_t>(f.cut));
    f.head_tokens =
        std::accumulate(snap.tokens.begin(), snap.tokens.begin() + static_cast<ptrdiff_t>(f.cut), size_t{0});
    return f;
}

bool apply_head(Compacted& r, const Snapshot& snap, const std::vector<Message>& msgs, const CompactParams& p,
                const TokenCounter& count) {
    const bool frozen = snap.frozen.valid() && snap.frozen.cut <= msgs.size();
    const bool archived = (snap.archive && !snap.archive->empty()) || !snap.recalled.keys.empty();
    if (!frozen && !(p.recall && archived)) return false;
    const Frozen f = frozen ? snap.frozen : system_head(snap, msgs);
    const auto sup_anchors = snap.ledger.superseded_anchors();
    r.recalled = p.recall ? update_recall(snap, msgs, f.cut, sup_anchors, p, count) : snap.recalled;
    r.recall_changed = r.recalled.keys.size() != snap.recalled.keys.size();
    if (!frozen && r.recalled.keys.empty()) return false;
    r.msgs = assemble(f, r.recalled, msgs);
    r.rewritten = true;
    r.prompt_tokens = r.prompt_tokens - std::min(r.prompt_tokens, f.head_tokens) + head_cost(f, r.recalled, count);
    return true;
}

std::string tool_label_for(const std::vector<Message>& msgs, size_t tool_idx) {
    const std::string& call_id = msgs[tool_idx].call_id;
    for (size_t i = tool_idx; i-- > 0;) {
        if (msgs[i].role == "user") break;
        if (msgs[i].role != "assistant" || msgs[i].calls.empty()) continue;
        const ToolCall* match = nullptr;
        if (!call_id.empty()) {
            for (const auto& c : msgs[i].calls) {
                if (c.id == call_id) {
                    match = &c;
                    break;
                }
            }
        }
        if (!match && msgs[i].calls.size() == 1) match = &msgs[i].calls.front();
        if (!match) continue;
        const auto paths = call_paths(*match);
        if (!paths.empty()) return match->name + "(" + paths.front() + ")";
        return match->name.empty() ? "tool" : match->name;
    }
    return "tool";
}

// Stage-1 deterministic observation masking: replaces oversized old tool outputs with a 1-line placeholder while
// preserving recent tool outputs and all user/assistant turns verbatim (0 LLM calls).
size_t mask_old_tool_outputs(std::vector<Message>& msgs, size_t from_idx, size_t keep_recent, size_t min_chars) {
    std::vector<size_t> tool_indices;
    for (size_t i = from_idx; i < msgs.size(); i++) {
        if (msgs[i].role == "tool") tool_indices.push_back(i);
    }
    if (tool_indices.size() <= keep_recent) return 0;
    const size_t mask_end = tool_indices.size() - keep_recent;
    size_t masked = 0;
    for (size_t k = 0; k < mask_end; k++) {
        const size_t idx = tool_indices[k];
        const size_t orig_chars = msgs[idx].content.size();
        if (orig_chars <= min_chars) continue;
        const std::string label = tool_label_for(msgs, idx);
        msgs[idx].content = compress_tool_output(label, msgs[idx].content);
        masked++;
    }
    return masked;
}

size_t total_msg_tokens(const std::vector<Message>& msgs, const TokenCounter& count) {
    size_t sum = 0;
    for (const auto& m : msgs) sum += message_tokens(m, count);
    return sum;
}

void apply_tail_mask(Compacted& r, size_t cut, size_t orig_size, size_t overhead_tokens, const CompactParams& p,
                     const TokenCounter& count) {
    if (!p.mask_tools) return;
    const size_t tail_len = orig_size > cut ? orig_size - cut : 0;
    const size_t tail_from = r.msgs.size() > tail_len ? r.msgs.size() - tail_len : 0;
    const size_t masked = mask_old_tool_outputs(r.msgs, tail_from, p.mask_keep_recent_tools, p.mask_min_chars);
    if (masked > 0) {
        r.masked_tools = masked;
        r.prompt_tokens = overhead_tokens + total_msg_tokens(r.msgs, count);
    }
}

bool try_stage1_mask(Compacted& r, bool frozen, size_t overhead_tokens, const CompactParams& p,
                     const TokenCounter& count) {
    const double eff_ctx = static_cast<double>(effective_ctx(p));
    const double trigger_toks = p.trigger * eff_ctx;
    const double mask_toks = p.mask_trigger * eff_ctx;
    if (!p.mask_tools || frozen || static_cast<double>(r.prompt_tokens) <= mask_toks ||
        static_cast<double>(r.prompt_tokens) > trigger_toks) {
        return false;
    }
    const size_t masked = mask_old_tool_outputs(r.msgs, body_start(r.msgs), p.mask_keep_recent_tools, p.mask_min_chars);
    if (masked > 0) {
        r.masked_tools = masked;
        r.rewritten = true;
        r.prompt_tokens = overhead_tokens + total_msg_tokens(r.msgs, count);
    }
    return true;
}

double effort_reserve_fraction(std::string_view effort) {
    const std::string low = to_lower(trim(effort));
    if (low == "none" || low == "minimal" || low == "off") return 0.0;
    if (low == "low") return 0.0625;
    if (low == "medium") return 0.125;
    if (low == "xhigh" || low == "max") return 0.35;
    return 0.25;
}

bool frozen_head_shrunk(const Frozen& f, size_t eff_ctx, double summary_frac, const TokenCounter& count) {
    if (f.built_n_ctx > 0) return eff_ctx < f.built_n_ctx;
    const size_t summary_budget = static_cast<size_t>(summary_frac * static_cast<double>(eff_ctx));
    return summary_budget > 0 && !f.head.empty() && message_tokens(f.head.back(), count) > summary_budget;
}

bool can_advance_cut(size_t cut, size_t body, size_t msg_count, bool frozen, const Frozen& f, bool ctx_shrunk) {
    if (cut <= body || cut >= msg_count) return false;
    if (!frozen) return true;
    return cut > f.cut || (ctx_shrunk && cut == f.cut);
}

}  // namespace

size_t effective_ctx(const CompactParams& p) {
    if (p.n_ctx == 0 || p.reserved_output_tokens == 0) return p.n_ctx;
    const size_t reserve = std::min(p.reserved_output_tokens, p.n_ctx / 2);
    return p.n_ctx - reserve;
}

size_t reserved_output_budget(bool thinking, int think_budget, std::string_view effort, int max_tokens, size_t n_ctx) {
    if (n_ctx == 0) return 0;
    const size_t max_reserve = n_ctx / 2;
    const size_t base_headroom = n_ctx / 4;
    const size_t requested_max = max_tokens > 0 && max_tokens != kMaxTokensUnset ? static_cast<size_t>(max_tokens) : 0;
    const size_t excess_answer = requested_max > base_headroom ? requested_max - base_headroom : 0;
    if (!thinking) return std::min(excess_answer, max_reserve);

    size_t think_need = 0;
    if (think_budget >= 0) {
        think_need = static_cast<size_t>(think_budget);
    } else {
        think_need = static_cast<size_t>(effort_reserve_fraction(effort) * static_cast<double>(n_ctx));
    }
    if (requested_max > 0) think_need = std::min(think_need, requested_max);
    return std::min(think_need, max_reserve);
}

Compacted compact(const Snapshot& snap, const std::vector<Message>& msgs, size_t overhead_tokens,
                  const CompactParams& p, const TokenCounter& count) {
    Compacted r;
    r.msgs = msgs;
    r.prompt_tokens = overhead_tokens + std::accumulate(snap.tokens.begin(), snap.tokens.end(), size_t{0});
    const size_t all = r.prompt_tokens - overhead_tokens;
    const bool frozen = apply_head(r, snap, msgs, p, count) && snap.frozen.valid() && snap.frozen.cut <= msgs.size();

    if (try_stage1_mask(r, frozen, overhead_tokens, p, count)) return r;

    const size_t eff_ctx = effective_ctx(p);
    const double trigger_toks = p.trigger * static_cast<double>(eff_ctx);
    if (snap.sections.size() < 2 || static_cast<double>(r.prompt_tokens) <= trigger_toks) {
        if (frozen) apply_tail_mask(r, snap.frozen.cut, msgs.size(), overhead_tokens, p, count);
        return r;
    }

    const size_t body = body_start(msgs);
    const size_t cut = tail_start(snap, msgs, static_cast<size_t>(p.tail_frac * static_cast<double>(eff_ctx)),
                                  frozen ? snap.frozen.cut : body);
    const bool ctx_shrunk = frozen && frozen_head_shrunk(snap.frozen, eff_ctx, p.summary_frac, count);
    if (!can_advance_cut(cut, body, msgs.size(), frozen, snap.frozen, ctx_shrunk)) return r;
    const bool had_recall = !snap.recalled.keys.empty();
    if (!compact_fresh(r, snap, msgs, p, count, cut)) return r;
    r.recalled = Recalled{};
    r.recall_changed = had_recall;
    const size_t head_all =
        std::accumulate(snap.tokens.begin(), snap.tokens.begin() + static_cast<ptrdiff_t>(cut), size_t{0});
    r.prompt_tokens = overhead_tokens + all - head_all + head_cost(r.frozen, r.recalled, count);
    apply_tail_mask(r, cut, msgs.size(), overhead_tokens, p, count);
    return r;
}

}  // namespace tona::context
