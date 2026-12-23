// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Deleting what the project memory took from a chat (#1644).
#include <algorithm>
#include <set>

#include "context/memory/memory_store.h"

namespace tona::context {

namespace {

// `chat` was a second source of the entry: it stops being one. Returns true when the entry changed
bool leave_source(MemoryEntry& e, const std::string& chat) {
    if (chat.empty() || e.chat == chat) return false;
    const auto it = std::find(e.also.begin(), e.also.end(), chat);
    if (it == e.also.end()) return false;
    e.also.erase(it);
    return true;
}

// The first source `chat` is deleted: another chat that said it takes over. False when there is none
bool next_source(MemoryEntry& e, const std::string& chat) {
    if (chat.empty() || e.chat != chat || e.also.empty()) return false;
    e.chat = e.also.front();
    e.also.erase(e.also.begin());
    return true;
}

}  // namespace

ChatForgot MemoryStore::forget_chat(uint64_t tenant, const std::string& chat) {
    ChatForgot out;
    if (!active()) return out;
    for (const MemoryProject& listed : list(tenant)) {
        const std::lock_guard<std::mutex> lock(mu_);
        const MemoryProject* cur = load_locked(tenant, listed.key);
        if (!cur) continue;
        MemoryProject work = *cur;
        const auto from_chat = [&](const MemoryEntry& e) { return chat.empty() ? !e.chat.empty() : e.chat == chat; };
        std::set<std::string> gone;
        bool changed = false;
        for (auto& e : work.entries) {
            changed |= leave_source(e, chat);
            if (!from_chat(e)) continue;
            if (next_source(e, chat)) {  // the next chat that said it is the source now: the entry stays
                changed = true;
                continue;
            }
            if (e.kept) {
                out.kept += e.status == MemoryStatus::Active;
            } else {
                gone.insert(e.id);
            }
        }
        if (gone.empty()) {
            if (changed) (void)save_locked(tenant, work);
            continue;
        }
        // an older statement that a removed entry replaced goes with it, unless the user asked for that one
        std::vector<MemoryEntry> left;
        for (auto& e : work.entries) {
            const bool older = gone.contains(e.superseded_by) && !e.kept;
            if (gone.contains(e.id) || older) {
                out.removed++;
            } else {
                left.push_back(std::move(e));
            }
        }
        work.entries = std::move(left);
        (void)save_locked(tenant, work);
    }
    return out;
}

}  // namespace tona::context
