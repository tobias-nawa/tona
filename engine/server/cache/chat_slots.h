// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Whose conversation each slot of a model holds (cache/chat_tags.h), for deleting a chat (#1644).
#pragma once

#include "core/backend_types.h"
#include "server/cache/chat_tags.h"

namespace tona::server {

struct ForgetCounts {
    size_t stash = 0, slots = 0, files = 0, failed = 0;
    uint64_t bytes = 0;  // of the files
};

struct ChatSlot {
    ChatMark mark;
    bool warm = false;  // the request was a warm-up: what it writes holds no chat text
};

struct ChatSlots {
    ChatSlot slot[backend::SMAX];
    ChatMark incoming[backend::SMAX];
    bool incoming_warm[backend::SMAX] = {};
    const ChatMark* writing_for = nullptr;  // the stash entry that is being written to the SSD
    ChatMark next;                          // the request that takes a slot next (set before Generator::select_slot)
    bool next_warm = false;

    // A request takes slot s: it is held until the old content is gone (stashed or replaced), see commit
    void adopt(int s) { incoming[s] = next, incoming_warm[s] = next_warm; }
    // The old content of slot s is stashed or kept: content that goes on keeps its chats, new content has only the
    // chats of the request. What is written before this call (the stash of the old conversation) carries the old chats.
    void commit(int s, bool goes_on) {
        ChatSlot& c = slot[s];
        if (!goes_on) c.mark.tags.clear();
        merge_tags(c.mark.tags, incoming[s].tags);
        c.mark.nostore = incoming[s].nostore, c.warm = incoming_warm[s];
    }
    // The mark of what is written for slot s now
    ChatMark write_mark(int s) const {
        if (writing_for) return *writing_for;
        return {slot[s].warm ? Tags{} : slot[s].mark.tags, slot[s].mark.nostore};
    }
    // `tag` (or every chat) leaves `tags`; true if that left a marked set empty, so the thing holds no chat any more
    static bool release(Tags& tags, uint64_t tag, bool all) {
        if (tags.empty()) return false;
        if (all) return tags.clear(), true;
        const auto it = std::find(tags.begin(), tags.end(), tag);
        if (it == tags.end()) return false;
        tags.erase(it);
        return tags.empty();
    }
};

}  // namespace tona::server
