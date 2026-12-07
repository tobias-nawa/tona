// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/prompt_images.h"

#include <algorithm>
#include <stdexcept>

namespace tona::server {

PromptIds encode_prompt(const Tokenizer& tok, const std::vector<ChatPiece>& pieces, const Request& q,
                        const VisionSetup* vision) {
    PromptIds out;
    for (const ChatPiece& p : pieces) {
        if (p.image < 0) {
            const auto t = tok.encode(p.text, p.content ? Tokenizer::Special::none : Tokenizer::Special::all);
            out.ids.insert(out.ids.end(), t.begin(), t.end());
            continue;
        }
        if (!vision || !vision->dims || vision->start_id < 0)
            throw std::invalid_argument("this model cannot read images: it has no vision tower loaded");
        const ImagePart& part = q.images.at(size_t(p.image));
        vision::Budget b = vision->budget;
        if (part.max_tokens > 0) b.max_tokens = std::min(part.max_tokens, vision->hard_max_tokens);
        b.min_tokens = std::min(b.min_tokens, b.max_tokens);
        const vision::Plan plan = vision::plan_image(part.img->w, part.img->h, *vision->dims, b);
        vision::ImageSpan sp;
        sp.image = p.image, sp.plan = plan, sp.hash = part.img->hash;
        vision::append_image(out.ids, out.spans, sp, {vision->start_id, vision->end_id});
    }
    return out;
}

}  // namespace tona::server
