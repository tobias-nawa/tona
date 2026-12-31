// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Where the messages of a tokenized prompt start, from what the chat format says about its tokens: the seams of the
// prompt cache (last message) and of the warm-up follow from it for every family.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tona::server {

struct MessageSeams {
    std::vector<int32_t> openers;  // token ids that open a message
    bool answer_opener = false;    // the prompt ends with a generation prompt that starts with an opener
    size_t closing = 2;            // tokens that close a message before the next opener

    bool is_opener(int32_t t) const { return std::find(openers.begin(), openers.end(), t) != openers.end(); }

    // Start of the last message before the answer, searching from `from`; 0: none
    size_t last_message_start(const std::vector<int32_t>& prompt, size_t from) const {
        size_t skip = answer_opener ? 1 : 0;
        for (size_t i = prompt.size(); i-- > from;)
            if (is_opener(prompt[i]) && skip-- == 0) return i;
        return 0;
    }

    // Where the head of a warm-up ends: a follow-up request has the same messages and goes on after the last one, so
    // the head stops before what the follow-up changes (the closing of the last message and the answer opener, when
    // there is one), minus the margin of the fork checkpoint (the last words of the head can be merged differently with
    // what follows). 0: no such place.
    size_t warm_cut(const std::vector<int32_t>& prompt, size_t margin) const {
        if (openers.empty()) return 0;
        size_t end = prompt.size();
        if (answer_opener) {
            size_t at = prompt.size();
            for (size_t i = prompt.size(); i-- > 0 && at == prompt.size();)
                if (is_opener(prompt[i])) at = i;
            if (at == prompt.size()) return 0;
            end = at > closing ? at - closing : 0;
        }
        return end > margin ? end - margin : 0;
    }
};

}  // namespace tona::server
