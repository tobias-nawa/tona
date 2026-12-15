// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Encode a rendered chat: scaffold with special tokens, foreign content without (server/chat.h, ChatPiece)
#pragma once

#include "gguf/tokenizer.h"
#include "models/chat/chat.h"

namespace tona::server {

inline std::vector<int32_t> encode_chat(const Tokenizer& tok, const std::vector<ChatPiece>& pieces) {
    std::vector<int32_t> ids;
    for (size_t i = 0; i < pieces.size();) {
        const bool content = pieces[i].content;
        const Tokenizer::Special sp = content ? Tokenizer::Special::none : Tokenizer::Special::all;
        std::string merged;
        const std::string* src = &pieces[i].text;
        if (i + 1 < pieces.size() && pieces[i + 1].content == content) {
            merged = pieces[i].text;
            while (i + 1 < pieces.size() && pieces[i + 1].content == content) merged += pieces[++i].text;
            src = &merged;
        }
        const auto t = tok.encode(*src, sp);
        ids.insert(ids.end(), t.begin(), t.end());
        ++i;
    }
    return ids;
}

}  // namespace tona::server
