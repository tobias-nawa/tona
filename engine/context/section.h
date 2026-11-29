// Sections: a user turn and the agent steps that followed it. The split depends only on the messages before a
// boundary, so a section keeps its identity (key) while the history grows.
#pragma once

#include <cstdint>
#include <vector>

#include "context/text.h"

namespace tona::context {

struct Section {
    size_t first = 0, last = 0;  // messages [first, last)
    size_t tokens = 0;
    uint64_t key = 0;     // hash of the message hashes: same messages, same key
    bool closed = false;  // a later boundary follows; the last section is open
};

// Boundaries: before a user message that follows a non-user message, and, inside a long agent loop, before the
// assistant message that follows a tool result once the section holds step_cap tokens (a tool call and its results
// always stay in one section). Messages before `from` (the system messages) belong to no section.
std::vector<Section> split_sections(const std::vector<Message>& msgs, const std::vector<uint64_t>& hashes,
                                    const std::vector<size_t>& tokens, size_t from, size_t step_cap);

// Index of the first message that is not a system message
size_t body_start(const std::vector<Message>& msgs);

}  // namespace tona::context
