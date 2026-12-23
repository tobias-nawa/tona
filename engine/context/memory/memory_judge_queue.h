// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Sentences that wait for the judge (#1642). The scan of a request only collects the user's own sentences; the loaded
// model judges them in idle time, one forward pass each, and what it finds lasting becomes an entry. A request of the
// user interrupts it: a sentence the judge could not answer stays in the queue.
#pragma once

#include <cstdint>
#include <deque>
#include <mutex>
#include <string>

#include "context/memory/memory_judge.h"
#include "context/memory/memory_store.h"

namespace tona::context {

struct JudgeItem {
    uint64_t tenant = 0;
    std::string key;
    std::string session;  // hash of the chat, as the entries carry it
    std::string sentence;
    std::string message;    // the user's whole message when the sentence is one of several, else empty
    bool opening = false;   // from the first message of the chat (see NewEntry::opening)
    bool attached = false;  // the message asks something (see NewEntry::attached)
    std::string chat;       // tag of the chat (hex), may be empty
};

// What the answer of the judge makes of a sentence: nothing, or a noted entry of this kind
struct JudgeVerdict {
    bool store = false;
    MemoryKind kind = MemoryKind::Fact;
};

// Highest of rule, decision, fact and dead end wins if it is above the thresholds and above "only now" and "none".
JudgeVerdict verdict_of(const JudgeAnswer& a, const JudgeThresholds& t);

class JudgeQueue {
public:
    explicit JudgeQueue(size_t cap = 64) : cap_(cap) {}
    void push(JudgeItem item);  // drops the oldest when full
    size_t size() const;
    // Drops the waiting sentences of the tenant that came from the chat (`chat` empty: from any chat with a tag)
    void erase_chat(std::optional<uint64_t> tenant, const std::string& chat);

    // Judges queued sentences until `max_items` are done, the queue is empty, `stop()` is true or the judge cannot
    // answer. Returns how many entries were added.
    template <typename Stop>
    size_t run(MemoryJudge& judge, const JudgeThresholds& t, MemoryStore& store, size_t max_items, Stop stop) {
        size_t added = 0;
        for (size_t n = 0; n < max_items && !stop(); n++) {
            JudgeItem item;
            if (!pop(item)) break;
            const JudgeAnswer a = judge.judge(item.sentence, item.message);
            if (!a.ok) {
                push_front(std::move(item));  // busy or no model: try again later
                break;
            }
            added += apply(a, t, item, store) ? 1 : 0;
        }
        return added;
    }

private:
    bool pop(JudgeItem& out);
    void push_front(JudgeItem item);
    static bool apply(const JudgeAnswer& a, const JudgeThresholds& t, const JudgeItem& item, MemoryStore& store);

    size_t cap_;
    mutable std::mutex mu_;
    std::deque<JudgeItem> items_;
};

}  // namespace tona::context
