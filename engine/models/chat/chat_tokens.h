// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Encode a rendered chat: scaffold with special tokens, foreign content without (server/chat.h, ChatPiece)
#pragma once

#include <span>

#include "gguf/tokenizer.h"
#include "models/chat/chat.h"

namespace tona::server {

// One string with the foreign pieces marked, so that a word of BPE may run across the edge of scaffold and content
// ("<function=" + "read_file" is the word "=read", as in the whole text); a vocabulary with overlapping special tokens
// goes piece by piece.
inline std::vector<int32_t> encode_chat(const Tokenizer& tok, const ChatPiece* first, const ChatPiece* last) {
    const std::span<const ChatPiece> pieces(first, last);
    if (tok.can_encode_marked()) {
        std::string text;
        std::vector<Tokenizer::ByteRange> content;
        for (const ChatPiece& p : pieces) {
            if (p.content && !p.text.empty()) {
                if (!content.empty() && content.back().second == text.size())
                    content.back().second += p.text.size();
                else
                    content.emplace_back(text.size(), text.size() + p.text.size());
            }
            text += p.text;
        }
        return tok.encode_marked(text, content);
    }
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

inline std::vector<int32_t> encode_chat(const Tokenizer& tok, const std::vector<ChatPiece>& pieces) {
    return encode_chat(tok, pieces.data(), pieces.data() + pieces.size());
}

}  // namespace tona::server
