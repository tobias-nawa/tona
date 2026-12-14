// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Builder of the pieces of a rendered chat (server/chat.h, ChatPiece): scaffold text and foreign values are added one
// after the other; the pieces split at the special tokens of the format. Foreign content is encoded without special
// tokens, so a piece boundary is only needed at these; everything between two of them is one piece, which keeps the
// token ids equal to those of the whole text (a word never crosses a special token, but it does cross a boundary
// between scaffold and content).
#pragma once

#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

#include "models/chat/chat.h"

namespace tona::server {

class Segments {
public:
    Segments(std::initializer_list<std::string_view> specials) : specials_(specials) {}

    void scaffold(const std::string& x) { add(x, false, false); }
    void value(const std::string& x) { add(x, true, false); }
    void content(const std::string& x) { add(x, true, true); }

    std::vector<ChatPiece> pieces() const {
        std::vector<ChatPiece> out;
        ChatPiece cur{std::string(), false, -1, false};
        auto flush = [&] {
            if (!cur.text.empty()) out.push_back(cur);
            cur = {std::string(), false, -1, false};
        };
        for (const Segment& s : segs_) {
            if (s.value) {
                if (cur.content && cur.allow_images != s.allow_images) flush();
                cur.text += s.text;
                cur.content = true;
                cur.allow_images = s.allow_images;
                continue;
            }
            std::string_view rest = s.text;
            while (!rest.empty()) {
                size_t at = std::string_view::npos, len = 0;
                for (std::string_view sp : specials_)
                    if (const size_t p = rest.find(sp); p < at) at = p, len = sp.size();
                cur.text += rest.substr(0, at == std::string_view::npos ? rest.size() : at);
                if (at == std::string_view::npos) break;
                flush();
                out.push_back({std::string(rest.substr(at, len)), false, -1, false});
                rest.remove_prefix(at + len);
            }
        }
        flush();
        return out;
    }

private:
    struct Segment {
        std::string text;
        bool value;         // foreign: encoded without special tokens
        bool allow_images;  // came from Message::content: eligible for image mark splitting
    };
    void add(const std::string& x, bool value, bool allow_images) {
        if (!x.empty()) segs_.push_back({x, value, allow_images});
    }
    std::vector<std::string_view> specials_;
    std::vector<Segment> segs_;
};

}  // namespace tona::server
