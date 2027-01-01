// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/memory/project_memory.h"

#include <algorithm>

#include "base/project_key.h"
#include "context/client_compact.h"
#include "context/memory/memory_gate.h"
#include "context/memory/memory_marker.h"
#include "context/memory/memory_thresholds.h"

namespace tona::context {

namespace {

// The text without its first character (a gate candidate starts with a capital the sentence may not have)
std::string after_first_char(const std::string& s) {
    size_t i = 1;
    while (i < s.size() && (static_cast<unsigned char>(s[i]) & 0xC0) == 0x80) i++;
    return s.substr(std::min(i, s.size()));
}

}  // namespace

namespace {

// Conversations kept in RAM, and projects announced since the start. Protective: at 256 each and a few hundred bytes
// per record the tables stay under 1 MB; the oldest one is dropped past this.
constexpr size_t kMaxConversations = 256;
constexpr size_t kMaxSeenProjects = 256;
// User messages of one request that are looked at for sentences to keep, newest first: a long agent run holds tens of
// user turns, and what is older was seen by an earlier request. The hashes of the scanned messages are cleared at 4096
// (64 per request over 64 requests), so a conversation that long looks again at most once.
constexpr size_t kScanMessages = 64;
constexpr size_t kMaxScanned = kScanMessages * 64;
// Bytes of the first and the newest user message that make up the query for matching notes: the size of a message that
// still counts as typed (kMaxOwnChars) plus a third for scripts with two bytes per character
constexpr size_t kQueryBytes = kMaxOwnChars + kMaxOwnChars / 3;

std::string hex(uint64_t v) {
    static constexpr char kDigits[] = "0123456789abcdef";
    std::string out(16, '0');
    for (int i = 15; i >= 0; i--, v >>= 4) out[static_cast<size_t>(i)] = kDigits[v & 0xF];
    return out;
}

const Message* first_user(const std::vector<Message>& msgs) {
    const auto it = std::find_if(msgs.begin(), msgs.end(), [](const Message& m) { return m.role == "user"; });
    return it == msgs.end() ? nullptr : &*it;
}

const Message* last_user(const std::vector<Message>& msgs) {
    const auto it = std::find_if(msgs.rbegin(), msgs.rend(), [](const Message& m) { return m.role == "user"; });
    return it == msgs.rend() ? nullptr : &*it;
}

}  // namespace

ProjectMemory::ProjectMemory(const std::filesystem::path& dir) : store_(dir), nomem_(dir) {}

bool ProjectMemory::no_memory(std::vector<Message>& msgs, const MemoryScope& scope) {
    const uint64_t id = conversation_id(msgs, scope);  // before the marker leaves the first message
    const bool marker = take_no_memory_marker(msgs);
    if (marker) {
        markers_++;
        // A project that is off writes nothing; one that is on (including by default) persists the opt-out over
        // restarts
        nomem_.add(id, store_.effective_enabled(scope.tenant, scope.key));
    }
    return marker || nomem_.contains(id);
}

uint64_t ProjectMemory::conversation_id(const std::vector<Message>& msgs, const MemoryScope& scope) const {
    uint64_t h = hash64(scope.key, hash64(hex(scope.tenant)));
    if (!scope.session.empty()) return hash64(scope.session, h);
    // Without a session key the first user message names the conversation
    const Message* m = first_user(msgs);
    return m ? hash64(m->content, h) : h;
}

ProjectMemory::Conversation& ProjectMemory::conversation_locked(uint64_t id) {
    if (conversations_.size() >= kMaxConversations && !conversations_.contains(id)) {
        auto oldest = std::min_element(conversations_.begin(), conversations_.end(),
                                       [](const auto& a, const auto& b) { return a.second.used < b.second.used; });
        conversations_.erase(oldest);
    }
    Conversation& c = conversations_[id];
    c.used = ++tick_;
    return c;
}

void ProjectMemory::announce(const MemoryScope& scope) {
    if (scope.key.empty()) return;
    const std::lock_guard<std::mutex> lock(mu_);
    if (seen_.size() >= kMaxSeenProjects && !seen_.contains({scope.tenant, scope.key})) {
        auto oldest = std::min_element(seen_.begin(), seen_.end(),
                                       [](const auto& a, const auto& b) { return a.second.second < b.second.second; });
        seen_.erase(oldest);
    }
    seen_[{scope.tenant, scope.key}] = {{scope.name, scope.path}, ++tick_};
}

ProjectLabel ProjectMemory::label_of(uint64_t tenant, const std::string& key) const {
    if (const auto p = store_.get(tenant, key)) return {p->name, p->path};
    const std::lock_guard<std::mutex> lock(mu_);
    const auto it = seen_.find({tenant, key});
    return it == seen_.end() ? ProjectLabel{} : it->second.first;
}

std::vector<ProjectView> ProjectMemory::projects(uint64_t tenant) const {
    std::vector<ProjectView> out;
    std::unordered_set<std::string> have;
    for (const MemoryProject& p : store_.list(tenant)) {
        ProjectView v{p.key, p.name, p.path, p.enabled, 0, 0};
        for (const auto& e : p.entries) {
            v.sure += e.status == MemoryStatus::Active && e.strength == MemoryStrength::Sure;
            v.noted += e.status == MemoryStatus::Active && e.strength == MemoryStrength::Noted;
        }
        have.insert(p.key);
        out.push_back(std::move(v));
    }
    const std::lock_guard<std::mutex> lock(mu_);
    for (const auto& [id, val] : seen_) {
        if (id.first == tenant && !have.contains(id.second))
            out.push_back({id.second, val.first.name, val.first.path, store_.default_enabled(tenant), 0, 0});
    }
    std::sort(out.begin(), out.end(), [](const ProjectView& a, const ProjectView& b) { return a.key < b.key; });
    return out;
}

namespace {

// The agent's own summary of an earlier chat is no sentence of the user
std::unordered_set<const Message*> summary_messages(const std::vector<Message>& msgs) {
    std::unordered_set<const Message*> summaries;
    for (size_t i = 0; i < msgs.size(); i++) {
        if (const size_t span = client_summary_span(msgs, i); span > 0) {
            for (size_t k = 0; k < span && i + k < msgs.size(); k++) summaries.insert(&msgs[i + k]);
        }
    }
    return summaries;
}

}  // namespace

// "Remember ..." and "forget ..." act at once; every other sentence of the user waits for the judge
void ProjectMemory::queue_for_judge(const std::string& content, const std::vector<GateCandidate>& found,
                                    const MemoryScope& scope, uint64_t conversation, bool opening) {
    const JudgeMessage whole = judge_message(content);
    for (const std::string& sentence : judge_sentences(content)) {
        const bool handled = std::any_of(found.begin(), found.end(), [&](const GateCandidate& g) {
            return (g.explicit_request || g.forget) && sentence.contains(after_first_char(g.text));
        });
        if (!handled)
            queue_.push(
                {scope.tenant, scope.key, hex(conversation), sentence, whole.context, opening, whole.asks, scope.chat});
    }
}

void ProjectMemory::store_candidate(const MemoryScope& scope, const GateCandidate& g, uint64_t conversation,
                                    bool opening, bool attached) {
    NewEntry e;
    e.kind = g.kind;
    e.text = g.text;
    e.session = hex(conversation);
    e.opening = opening;
    e.attached = attached;
    e.chat = scope.chat;
    e.kept = g.explicit_request;
    e.strength = g.start_active ? MemoryStrength::Sure : MemoryStrength::Noted;
    if (store_.add(scope.tenant, scope.key, e) != StoreResult::Ok) return;
    (e.strength == MemoryStrength::Sure ? added_sure_ : added_noted_)++;
}

void ProjectMemory::observe_corrections(const std::string& content, const std::vector<GateCandidate>& found,
                                        const MemoryScope& scope, uint64_t conversation, bool opening, bool attached) {
    const auto sem = store_.semantic();
    CorrectionTracker::SimilarityFn sim;
    if (sem && sem->active()) {
        sim = [sem](std::string_view a, std::string_view b) { return sem->cosine(a, b); };
    }
    const std::string sess = hex(conversation);
    for (const std::string& proposed : corrections_.observe(scope.tenant, scope.key, content, sess, scope.chat, sim)) {
        const bool handled = std::any_of(found.begin(), found.end(), [&](const GateCandidate& g) {
            return (g.explicit_request || g.forget) && proposed.contains(after_first_char(g.text));
        });
        if (handled) continue;
        NewEntry e;
        e.kind = MemoryKind::Rule;
        e.text = proposed;
        e.session = sess;
        e.opening = opening;
        e.attached = attached;
        e.chat = scope.chat;
        e.strength = MemoryStrength::Noted;
        if (store_.add(scope.tenant, scope.key, e) == StoreResult::Ok) {
            added_noted_++;
            corrections_proposed_++;
        }
    }
}

void ProjectMemory::scan(const std::vector<Message>& msgs, const MemoryScope& scope, uint64_t conversation) {
    std::vector<std::pair<uint64_t, const Message*>> fresh;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        Conversation& c = conversation_locked(conversation);
        if (c.scanned.size() > kMaxScanned) c.scanned.clear();
        size_t seen_users = 0;
        for (size_t i = msgs.size(); i-- > 0 && seen_users < kScanMessages;) {
            if (msgs[i].role != "user") continue;
            seen_users++;
            const uint64_t h = hash64(msgs[i].content);
            if (c.scanned.insert(h).second) fresh.emplace_back(h, &msgs[i]);
        }
    }
    const auto summaries = summary_messages(msgs);
    std::reverse(fresh.begin(), fresh.end());  // oldest first: a later sentence may replace an earlier one
    const Message* const opening_message = first_user(msgs);
    for (const auto& [h, m] : fresh) {
        if (summaries.contains(m)) continue;
        const bool opening = m == opening_message;
        const bool asks = judge_message(m->content).asks;
        const std::vector<GateCandidate> found = gate_user_message(m->content);
        if (judge_enabled_) queue_for_judge(m->content, found, scope, conversation, opening);
        for (const GateCandidate& g : found) {
            if (judge_enabled_ && !g.explicit_request && !g.forget) continue;
            if (g.forget)
                forget(scope, g, conversation, h);
            else
                store_candidate(scope, g, conversation, opening, asks);
        }
        observe_corrections(m->content, found, scope, conversation, opening, asks);
    }
}

// "Forget that": erases the one entry that is meant, once per message (an old chat read again does nothing more).
void ProjectMemory::forget(const MemoryScope& scope, const GateCandidate& g, uint64_t conversation, uint64_t message) {
    const std::string token = "forget:" + hex(conversation) + ":" + hex(message);
    if (store_.refuses(scope.tenant, scope.key, token)) return;
    const std::string id = store_.forget_best(scope.tenant, scope.key, g.text, hex(conversation));
    (void)store_.note_done(scope.tenant, scope.key, token);
    if (!id.empty()) forgotten_++;
}

void ProjectMemory::remove_marker(std::vector<Message>& msgs, const MemoryScope& scope) {
    if (scope.key.empty() || !base::valid_project_key(scope.key)) return;
    (void)no_memory(msgs, scope);
}

MemoryPass ProjectMemory::begin(std::vector<Message>& msgs, const MemoryScope& scope) {
    MemoryPass pass;
    // A request without a project key is left exactly as it is, marker included
    if (scope.key.empty() || !base::valid_project_key(scope.key)) return pass;
    pass.marker = no_memory(msgs, scope);
    if (pass.marker || !store_.active()) return pass;
    announce(scope);
    auto project = store_.get(scope.tenant, scope.key);
    // A project without a setting of its own follows the default (on unless turned off with `tona memory off --all`)
    if (!project && store_.default_enabled(scope.tenant) &&
        store_.set_enabled(scope.tenant, scope.key, true, label_of(scope.tenant, scope.key)) == StoreResult::Ok)
        project = store_.get(scope.tenant, scope.key);
    if (!project || !project->enabled) return pass;
    pass.active = true;
    pass.conversation = conversation_id(msgs, scope);
    scan(msgs, scope, pass.conversation);
    const std::lock_guard<std::mutex> lock(mu_);
    pass.reserved_tokens = conversation_locked(pass.conversation).tokens;
    return pass;
}

std::string ProjectMemory::query_of(const std::vector<Message>& msgs) const {
    std::string q;
    const Message* a = first_user(msgs);
    const Message* b = last_user(msgs);
    if (a) q += user_words_for_query(a->content, kQueryBytes);
    if (b && b != a) q += " " + user_words_for_query(b->content, kQueryBytes);
    return q;
}

// The notes go to the end of the first system message, which no later request changes; without one, a system message
// of their own at the front.
void ProjectMemory::put_block(std::vector<Message>& msgs, const std::string& block) const {
    if (block.empty()) return;
    if (!msgs.empty() && msgs.front().role == "system") {
        msgs.front().content += "\n\n" + block;
    } else {
        msgs.insert(msgs.begin(), Message{"system", block, "", {}});
    }
}

void ProjectMemory::finish(const MemoryPass& pass, std::vector<Message>& msgs, const MemoryScope& scope, bool event,
                           size_t effective_ctx, const TokenCounter& count) {
    if (!pass.active) return;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        const auto it = conversations_.find(pass.conversation);
        if (it != conversations_.end() && it->second.chosen && !event) return put_block(msgs, it->second.block);
    }
    const auto project = store_.get(scope.tenant, scope.key);
    if (!project || !project->enabled) return;
    const auto sem = store_.semantic();
    const MemoryBlock b =
        select_memory(*project, query_of(msgs), memory_budget_tokens(effective_ctx), count, sem.get());
    omitted_ += static_cast<int64_t>(b.omitted);
    {
        const std::lock_guard<std::mutex> lock(mu_);
        Conversation& c = conversation_locked(pass.conversation);
        c.block = b.text;
        c.tokens = b.tokens;
        c.chosen = true;
    }
    blocks_++;
    if (event) block_events_++;
    put_block(msgs, b.text);
}

void ProjectMemory::peek(std::vector<Message>& msgs, const MemoryScope& scope, size_t effective_ctx,
                         const TokenCounter& count) {
    if (scope.key.empty() || !base::valid_project_key(scope.key)) return;
    if (no_memory(msgs, scope) || !store_.active()) return;
    const auto project = store_.get(scope.tenant, scope.key);
    if (!project || !project->enabled) return;
    const uint64_t id = conversation_id(msgs, scope);
    {
        const std::lock_guard<std::mutex> lock(mu_);
        const auto it = conversations_.find(id);
        if (it != conversations_.end() && it->second.chosen) return put_block(msgs, it->second.block);
    }
    const auto sem = store_.semantic();
    put_block(msgs,
              select_memory(*project, query_of(msgs), memory_budget_tokens(effective_ctx), count, sem.get()).text);
}

MemoryBlock ProjectMemory::preview(uint64_t tenant, const std::string& key, const std::string& text,
                                   size_t effective_ctx, const TokenCounter& count) const {
    const auto project = store_.get(tenant, key);
    if (!project) return {};
    const auto sem = store_.semantic();
    return select_memory(*project, user_words_for_query(text, kQueryBytes), memory_budget_tokens(effective_ctx), count,
                         sem.get());
}

json ProjectMemory::status() const {
    const auto sem = store_.semantic();
    return {{"enabled", store_.active()},
            {"blocks", blocks_.load()},
            {"block_events", block_events_.load()},
            {"markers_removed", markers_.load()},
            {"entries_added_sure", added_sure_.load()},
            {"entries_added_noted", added_noted_.load()},
            {"entries_forgotten", forgotten_.load()},
            {"judge_waiting", queue_.size()},
            {"entries_added_by_judge", judged_added_.load()},
            {"corrections_proposed", corrections_proposed_.load()},
            {"semantic_embeddings", sem && sem->active()},
            {"rules_not_fitting", omitted_.load()}};
}

}  // namespace tona::context
