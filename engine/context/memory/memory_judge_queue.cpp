// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/memory/memory_judge_queue.h"

#include "base/env.h"

namespace tona::context {

JudgeThresholds judge_thresholds_from_env() {
    JudgeThresholds t;
    t.noted = tona::env::number("TONA_MEMORY_JUDGE_NOTED", t.noted);
    return t;
}

JudgeVerdict verdict_of(const JudgeAnswer& a, const JudgeThresholds& t) {
    JudgeVerdict v;
    if (!a.ok) return v;
    const JudgeClass kinds[] = {JudgeClass::Rule, JudgeClass::Decision, JudgeClass::Fact, JudgeClass::DeadEnd};
    JudgeClass best = JudgeClass::None;
    double best_p = 0;
    for (const JudgeClass k : kinds) {
        if (a.p[static_cast<size_t>(k)] > best_p) best = k, best_p = a.p[static_cast<size_t>(k)];
    }
    // A sentence that is mostly "only for now" or "none" is not stored, whatever the kinds share among themselves
    const double lasting = a.p[0] + a.p[1] + a.p[2] + a.p[3];
    if (best == JudgeClass::None || lasting < t.noted) return v;
    v.store = true;
    v.kind = best == JudgeClass::Rule       ? MemoryKind::Rule
             : best == JudgeClass::Decision ? MemoryKind::Decision
             : best == JudgeClass::Fact     ? MemoryKind::Fact
                                            : MemoryKind::DeadEnd;
    return v;
}

void JudgeQueue::push(JudgeItem item) {
    const std::lock_guard<std::mutex> lock(mu_);
    if (items_.size() >= cap_) items_.pop_front();
    items_.push_back(std::move(item));
}

void JudgeQueue::erase_chat(std::optional<uint64_t> tenant, const std::string& chat) {
    const std::lock_guard<std::mutex> lock(mu_);
    std::erase_if(items_, [&](const JudgeItem& i) {
        return (!tenant || i.tenant == *tenant) && (chat.empty() ? !i.chat.empty() : i.chat == chat);
    });
}

size_t JudgeQueue::size() const {
    const std::lock_guard<std::mutex> lock(mu_);
    return items_.size();
}

bool JudgeQueue::pop(JudgeItem& out) {
    const std::lock_guard<std::mutex> lock(mu_);
    if (items_.empty()) return false;
    out = std::move(items_.front());
    items_.pop_front();
    return true;
}

void JudgeQueue::push_front(JudgeItem item) {
    const std::lock_guard<std::mutex> lock(mu_);
    items_.push_front(std::move(item));
}

// The stored text is the user's sentence itself; the judge only chose whether, and what kind
bool JudgeQueue::apply(const JudgeAnswer& a, const JudgeThresholds& t, const JudgeItem& item, MemoryStore& store) {
    const JudgeVerdict v = verdict_of(a, t);
    if (!v.store) return false;
    NewEntry e;
    e.kind = v.kind;
    e.text = item.sentence;
    e.strength = MemoryStrength::Noted;
    e.opening = item.opening;
    e.attached = item.attached;
    e.session = item.session;
    e.chat = item.chat;
    return store.add(item.tenant, item.key, e) == StoreResult::Ok;
}

}  // namespace tona::context
