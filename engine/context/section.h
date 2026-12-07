// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Sections: a user turn and the agent steps that followed it. Boundaries never split an assistant tool-call message
// from its following tool-result messages, and depend only on earlier messages so section keys stay stable.
#pragma once

#include <cstdint>
#include <vector>

#include "context/text.h"

namespace tona::context {

struct Section {
    size_t first = 0;  // inclusive message index
    size_t last = 0;   // exclusive message index
    size_t tokens = 0;
    uint64_t key = 0;
    bool closed = false;
};

// Index of the first message that is not a system message
size_t body_start(const std::vector<Message>& msgs);

// Splits messages [from, msgs.size()) into stable sections. Tool-call/result pairs always stay in one section.
std::vector<Section> split_sections(const std::vector<Message>& msgs, const std::vector<uint64_t>& hashes,
                                    const std::vector<size_t>& tokens, size_t from, size_t step_cap);

// Ensures a tail cut index never lands inside an assistant tool-call / tool-result sequence.
size_t align_tail_cut(const std::vector<Message>& msgs, size_t cut, size_t floor);

}  // namespace tona::context
