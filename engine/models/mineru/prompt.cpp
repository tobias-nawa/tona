// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/mineru/prompt.h"

#include <algorithm>
#include <stdexcept>

namespace tona::mineru {

namespace {

int32_t need(const Tokenizer& tok, const char* text) {
    const int32_t id = tok.find(text);
    if (id < 0) throw std::runtime_error(std::string("MinerU text model: the vocabulary has no token ") + text);
    return id;
}

void append_text(const Tokenizer& tok, const std::string& text, std::vector<int32_t>& ids) {
    const auto part = tok.encode(text, Tokenizer::Special::none);
    ids.insert(ids.end(), part.begin(), part.end());
}

}  // namespace

SpecialTokens find_special_tokens(const Tokenizer& tok) {
    SpecialTokens sp;
    sp.im_start = need(tok, "<|im_start|>");
    sp.im_end = need(tok, "<|im_end|>");
    sp.vision_start = need(tok, "<|vision_start|>");
    sp.vision_end = need(tok, "<|vision_end|>");
    sp.image_pad = need(tok, "<|image_pad|>");
    sp.stop = {sp.im_end};
    const int32_t eot = tok.find("<|endoftext|>");
    if (eot >= 0) sp.stop.push_back(eot);
    return sp;
}

std::vector<Pos3> rope_positions(const std::vector<int32_t>& ids, int32_t image_pad, int merged_h, int merged_w,
                                 int& next_pos) {
    std::vector<Pos3> pos(ids.size());
    int cur = 0;
    size_t i = 0;
    while (i < ids.size()) {
        if (ids[i] != image_pad) {
            pos[i++] = {cur, cur, cur};
            ++cur;
            continue;
        }
        const int start = cur;
        int k = 0;
        for (; i < ids.size() && ids[i] == image_pad; ++i, ++k) {
            pos[i] = {start, start + k / merged_w, start + k % merged_w};
        }
        cur = start + std::max(merged_h, merged_w);
    }
    next_pos = cur;
    return pos;
}

Prompt build_prompt(const Tokenizer& tok, const SpecialTokens& sp, const std::string& system, const std::string& user,
                    int merged_h, int merged_w) {
    Prompt p;
    auto& ids = p.ids;
    ids.push_back(sp.im_start);
    // chat_template.jinja writes this default when the first message is not a system message
    append_text(tok, "system\n" + (system.empty() ? std::string("You are a helpful assistant.") : system), ids);
    ids.push_back(sp.im_end);
    append_text(tok, "\n", ids);
    ids.push_back(sp.im_start);
    append_text(tok, "user\n", ids);
    if (merged_h > 0 && merged_w > 0) {
        ids.push_back(sp.vision_start);
        p.image_first = static_cast<int>(ids.size());
        p.image_tokens = merged_h * merged_w;
        ids.insert(ids.end(), static_cast<size_t>(p.image_tokens), sp.image_pad);
        ids.push_back(sp.vision_end);
    }
    append_text(tok, user, ids);
    ids.push_back(sp.im_end);
    append_text(tok, "\n", ids);
    ids.push_back(sp.im_start);
    append_text(tok, "assistant\n", ids);
    p.pos = rope_positions(ids, sp.image_pad, std::max(merged_h, 1), std::max(merged_w, 1), p.next_pos);
    return p;
}

}  // namespace tona::mineru
