// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Session lookup for Lookback v2: exact (tenant, key) match, prefix overlap for agents without a session ID, and the
// kept-run match that finds a session again after the agent replaced its history with a summary (#1637).
#include <algorithm>

#include "context/chat_tag.h"
#include "context/client_compact.h"
#include "context/session/persist.h"
#include "context/session/session.h"

namespace tona::context {

size_t common_prefix(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) i++;
    return i;
}

namespace {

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

// A run of messages the agent kept verbatim after summarizing: incoming[from, from + k) equals the END of `old`.
size_t kept_run_length(const std::vector<uint64_t>& old, const std::vector<uint64_t>& incoming, size_t from) {
    if (from >= incoming.size()) return 0;
    for (size_t j = 0; j < old.size(); j++) {
        if (old[j] != incoming[from]) continue;
        size_t k = 0;
        while (j + k < old.size() && from + k < incoming.size() && old[j + k] == incoming[from + k]) k++;
        if (j + k == old.size()) return k;
    }
    return 0;
}

// Enough to say "this is the same conversation": several messages, with content the model wrote or the tools returned
constexpr size_t kMinKeptMessages = 3;
constexpr size_t kMinKeptChars = 200;
constexpr size_t kSummaryMinChars = 1000;

bool kept_run_is_substantial(const std::vector<Message>& msgs, size_t from, size_t k) {
    if (k < kMinKeptMessages) return false;
    size_t chars = 0;
    bool produced = false;
    for (size_t i = from; i < from + k && i < msgs.size(); i++) {
        chars += msgs[i].content.size();
        produced = produced || msgs[i].role == "assistant" || msgs[i].role == "tool";
    }
    return produced && chars >= kMinKeptChars;
}

bool same_unscoped_chat(uint64_t existing_tag, uint64_t scope_tag) {
    return scope_tag == 0 || existing_tag == 0 || existing_tag == scope_tag;
}

bool summary_start(const std::vector<Message>& msgs, size_t body, const ClientCompaction& cc) {
    return cc.kind == CompactionKind::Resume ||
           (msgs[body].role == "user" && msgs[body].content.size() >= kSummaryMinChars);
}

}  // namespace

// pi sends no session ID and keeps about 20K tokens of recent messages next to its summary. Those messages are the end
// of the old history, so they identify the session. Same tenant only, unscoped sessions only, and only a run that
// reaches the end of exactly one old session: two sessions that merely share a starter prompt never match (#767).
SessionStore::SessionList::iterator SessionStore::locate_by_kept_run(const std::vector<Message>& msgs,
                                                                     const std::vector<uint64_t>& hashes,
                                                                     const SessionScope& scope) {
    const size_t body = body_start(msgs);
    if (hashes.size() < body + kMinKeptMessages + 1 || body >= msgs.size()) return sessions_.end();
    // The history must open with a summary: a marker-detected one, or any long user message. Without one, equal tails
    // are a rewound or edited conversation, not a compaction.
    const ClientCompaction cc = detect_client_compaction(msgs);
    if (!summary_start(msgs, body, cc)) return sessions_.end();
    const size_t from = cc.kind == CompactionKind::Resume ? cc.index + cc.span : body + 1;
    auto best = sessions_.end();
    size_t best_len = 0;
    bool tie = false;
    for (auto it = sessions_.begin(); it != sessions_.end(); ++it) {
        if (it->tenant_hash != scope.tenant_hash || !it->session_key.empty()) continue;
        if (!same_unscoped_chat(it->chat_tag, scope.chat_tag)) continue;  // another chat
        const size_t k = kept_run_length(it->hashes, hashes, from);
        if (!kept_run_is_substantial(msgs, from, k)) continue;
        if (k > best_len) {
            best = it;
            best_len = k;
            tie = false;
        } else if (k == best_len) {
            tie = true;
        }
    }
    return tie ? sessions_.end() : best;
}

// The oldest session goes, except that a trivial one (a title or helper request: no assistant turn, empty ledger) goes
// first, so a burst of side requests of any agent never pushes out a real session.
void SessionStore::evict_oldest() {
    if (sessions_.empty()) return;
    auto victim = sessions_.begin();
    for (auto it = sessions_.begin(); it != sessions_.end(); ++it) {
        if (it->ledger.items().empty() && it->msgs.size() <= body_start(it->msgs) + 1) {
            victim = it;
            break;
        }
    }
    erase_session(victim);
}

void SessionStore::erase_session(SessionList::iterator it) {
    if (!it->session_key.empty()) keyed_.erase(ScopedKey{it->tenant_hash, it->session_key});
    by_id_.erase(it->id);
    sessions_.erase(it);
}

// Agents without a session ID: the longest prefix overlap, else the kept messages next to a summary
SessionStore::SessionList::iterator SessionStore::locate_unscoped(const std::vector<Message>& msgs,
                                                                  const std::vector<uint64_t>& hashes,
                                                                  const SessionScope& scope) {
    auto best = sessions_.end();
    size_t best_overlap = 0;
    const size_t body = body_start(msgs);
    for (auto it = sessions_.begin(); it != sessions_.end(); ++it) {
        if (it->tenant_hash != scope.tenant_hash || !it->session_key.empty()) continue;
        if (scope.chat_tag != 0 && it->chat_tag != 0 && it->chat_tag != scope.chat_tag) continue;  // another chat
        const size_t cp = common_prefix(it->hashes, hashes);
        if (unscoped_prefix_matches(it->hashes, hashes, body, cp) && cp > best_overlap) {
            best_overlap = cp;
            best = it;
        }
    }
    return best != sessions_.end() ? best : locate_by_kept_run(msgs, hashes, scope);
}

SessionStore::SessionList::iterator SessionStore::locate(const std::vector<Message>& msgs,
                                                         const std::vector<uint64_t>& hashes,
                                                         const SessionScope& scope) {
    if (!scope.session_key.empty()) {
        if (const auto it = keyed_.find(ScopedKey{scope.tenant_hash, scope.session_key}); it != keyed_.end()) {
            return it->second;
        }
    } else if (const auto found = locate_unscoped(msgs, hashes, scope); found != sessions_.end()) {
        return found;
    }

    if (sessions_.size() >= max_sessions_) evict_oldest();
    Session fresh;
    fresh.id = next_id_++;
    fresh.tenant_hash = scope.tenant_hash;
    fresh.session_key = scope.session_key;
    fresh.chat_tag = scope.chat_tag;
    // A chat without a session key but with a tag keeps its own file, so that two local chats with the same beginning
    // never share one and deleting one leaves the other
    if (!scope.session_key.empty()) {
        fresh.fingerprint = keyed_session_fingerprint(scope.tenant_hash, scope.session_key);
    } else if (scope.chat_tag != 0) {
        fresh.fingerprint = keyed_session_fingerprint(scope.tenant_hash, "chat:" + chat_tag_hex(scope.chat_tag));
    } else {
        fresh.fingerprint = unscoped_session_fingerprint(scope.tenant_hash, msgs, hashes);
    }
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

}  // namespace tona::context
