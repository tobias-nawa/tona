// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/section.h"

namespace tona::context {

size_t body_start(const std::vector<Message>& msgs) {
    size_t i = 0;
    while (i < msgs.size() && msgs[i].role == "system") i++;
    return i;
}

namespace {

bool starts_section(const std::vector<Message>& msgs, size_t i, size_t acc, size_t step_cap) {
    const Message& m = msgs[i];
    const Message& prev = msgs[i - 1];
    // Never separate a tool result from the assistant call that emitted it
    if (m.role == "tool") return false;
    if (prev.role == "assistant" && !prev.calls.empty()) return false;
    if (m.role == "user") return prev.role != "user";
    return m.role == "assistant" && prev.role == "tool" && acc >= step_cap;
}

uint64_t section_key(const std::vector<uint64_t>& hashes, size_t first, size_t last) {
    uint64_t h = hash64("section");
    for (size_t i = first; i < last; i++) {
        h = hash64(std::string_view(reinterpret_cast<const char*>(&hashes[i]), sizeof(uint64_t)), h);
    }
    return h;
}

}  // namespace

std::vector<Section> split_sections(const std::vector<Message>& msgs, const std::vector<uint64_t>& hashes,
                                    const std::vector<size_t>& tokens, size_t from, size_t step_cap) {
    std::vector<Section> out;
    if (from >= msgs.size()) return out;
    Section cur;
    cur.first = from;
    size_t acc = 0;
    auto close = [&](size_t end) {
        cur.last = end;
        cur.tokens = acc;
        cur.key = section_key(hashes, cur.first, cur.last);
        cur.closed = true;
        out.push_back(cur);
        cur = Section{};
        cur.first = end;
        acc = 0;
    };
    for (size_t i = from; i < msgs.size(); i++) {
        if (i > cur.first && starts_section(msgs, i, acc, step_cap)) close(i);
        acc += tokens[i];
    }
    cur.last = msgs.size();
    cur.tokens = acc;
    cur.key = section_key(hashes, cur.first, cur.last);
    out.push_back(cur);
    return out;
}

size_t align_tail_cut(const std::vector<Message>& msgs, size_t cut, size_t floor) {
    if (cut <= floor || cut >= msgs.size()) return cut;
    // Back up past any orphaned tool result so the calling assistant message stays in the tail
    while (cut > floor && msgs[cut].role == "tool") cut--;
    // If we landed right after an assistant message that has pending tool calls, step back to include it
    if (cut > floor && msgs[cut - 1].role == "assistant" && !msgs[cut - 1].calls.empty() && cut < msgs.size() &&
        msgs[cut].role == "tool") {
        cut--;
    }
    return cut;
}

}  // namespace tona::context
