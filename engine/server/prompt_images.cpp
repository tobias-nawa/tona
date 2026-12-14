// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/prompt_images.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace tona::server {

namespace {

struct PromptBudget {
    size_t max_spans = kMaxRequestImages;
    size_t max_tokens = kMaxPromptTokens;
};

void check_token_budget(size_t current, size_t add, size_t max_tokens) {
    if (add > max_tokens || current > max_tokens - add)
        throw std::invalid_argument("prompt exceeds maximum token limit (" + std::to_string(max_tokens) + ")");
}

void append_image_piece(const ChatPiece& p, const Request& q, const VisionSetup* vision, PromptBudget lim,
                        PromptIds& out) {
    if (out.spans.size() >= lim.max_spans)
        throw std::invalid_argument("too many image spans in prompt (limit " + std::to_string(lim.max_spans) + ")");
    if (size_t(p.image) >= q.images.size()) throw std::invalid_argument("image index out of range");
    if (!vision || !vision->dims || vision->start_id < 0)
        throw std::invalid_argument("this model cannot read images: it has no vision tower loaded");
    const ImagePart& part = q.images[size_t(p.image)];
    vision::Budget b = vision->budget;
    if (part.max_tokens > 0) b.max_tokens = std::min(part.max_tokens, vision->hard_max_tokens);
    b.min_tokens = std::min(b.min_tokens, b.max_tokens);
    const vision::Plan plan = vision::plan_image(part.img->w, part.img->h, *vision->dims, b);
    check_token_budget(out.ids.size(), size_t(plan.tokens()) + 2, lim.max_tokens);
    vision::ImageSpan sp;
    sp.image = p.image, sp.plan = plan, sp.hash = part.img->hash;
    vision::append_image(out.ids, out.spans, sp, {vision->start_id, vision->end_id});
}

}  // namespace

PromptIds encode_prompt(const Tokenizer& tok, const std::vector<ChatPiece>& pieces, const Request& q,
                        const VisionSetup* vision, size_t max_tokens) {
    const PromptBudget lim{std::min(q.images.size(), kMaxRequestImages), max_tokens};
    PromptIds out;
    for (const ChatPiece& p : pieces) {
        if (p.image < 0) {
            const auto t = tok.encode(p.text, p.content ? Tokenizer::Special::none : Tokenizer::Special::all);
            check_token_budget(out.ids.size(), t.size(), lim.max_tokens);
            out.ids.insert(out.ids.end(), t.begin(), t.end());
            continue;
        }
        append_image_piece(p, q, vision, lim, out);
    }
    return out;
}

}  // namespace tona::server
