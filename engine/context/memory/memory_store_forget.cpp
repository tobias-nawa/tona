// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Deleting what the project memory took from a chat (#1644).
#include <set>

#include "context/memory/memory_store.h"

namespace tona::context {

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
        for (const auto& e : work.entries) {
            if (!from_chat(e)) continue;
            if (e.kept) {
                out.kept += e.status == MemoryStatus::Active;
            } else {
                gone.insert(e.id);
            }
        }
        if (gone.empty()) continue;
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
