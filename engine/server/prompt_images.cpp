// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/prompt_images.h"

#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <string>

#include "models/chat/chat_tokens.h"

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
    if (!vision || !vision->dims) throw std::invalid_argument("This model cannot read images.");
    const ImagePart& part = q.images[size_t(p.image)];
    vision::Budget b = vision->budget;
    if (part.max_tokens > 0) b.max_tokens = std::min(part.max_tokens, vision->hard_max_tokens);
    b.min_tokens = std::min(b.min_tokens, b.max_tokens);
    const vision::Plan plan = vision::plan_image(part.img->w, part.img->h, *vision->dims, b);
    const size_t delims = size_t(vision->start_id >= 0 ? 1 : 0) + size_t(vision->end_id >= 0 ? 1 : 0);
    check_token_budget(out.ids.size(), size_t(plan.tokens()) + delims, lim.max_tokens);
    vision::ImageSpan sp;
    sp.image = p.image, sp.plan = plan, sp.hash = part.img->hash;
    vision::append_image(out.ids, out.spans, sp, {vision->start_id, vision->end_id});
}

}  // namespace

std::string find_mmproj_path(const std::string& model_path) {
    std::vector<std::string> found;
    std::error_code ec;
    for (const auto& f : std::filesystem::directory_iterator(std::filesystem::path(model_path).parent_path(), ec)) {
        const std::string name = f.path().filename().string();
        if ((name.starts_with("mmproj") || name.ends_with("-mmproj.gguf")) && name.ends_with(".gguf"))
            found.push_back(f.path().string());
    }
    std::sort(found.begin(), found.end());
    return found.empty() ? std::string{} : found.front();
}

vision::Delimiters resolve_vision_delimiters(const Tokenizer& tok, vision::ProjectorKind kind) {
    switch (kind) {
        case vision::ProjectorKind::Qwen3VlMerger: {
            const int32_t start = tok.find("<|vision_start|>"), end = tok.find("<|vision_end|>");
            if (start < 0 || end < 0)
                throw std::runtime_error("the model has no <|vision_start|> and <|vision_end|> tokens");
            return {start, end};
        }
        case vision::ProjectorKind::Inkling2v:
            return {-1, -1};
        case vision::ProjectorKind::Pixtral: {
            const int32_t end = tok.find("[IMG_END]");
            if (end < 0) throw std::runtime_error("the model has no [IMG_END] token");
            return {-1, end};
        }
        case vision::ProjectorKind::NemotronOmni: {
            const int32_t start = tok.find("<img>"), end = tok.find("</img>");
            if (start < 0 || end < 0) throw std::runtime_error("the model has no <img> and </img> tokens");
            return {start, end};
        }
    }
    throw std::runtime_error("unsupported vision projector");
}

PromptIds encode_prompt(const Tokenizer& tok, const std::vector<ChatPiece>& pieces, const Request& q,
                        const VisionSetup* vision, size_t max_tokens) {
    const PromptBudget lim{std::min(q.images.size(), kMaxRequestImages), max_tokens};
    PromptIds out;
    for (size_t i = 0; i < pieces.size();) {
        if (pieces[i].image >= 0) {
            append_image_piece(pieces[i], q, vision, lim, out);
            ++i;
            continue;
        }
        size_t end = i;
        while (end < pieces.size() && pieces[end].image < 0) ++end;
        const auto t = encode_chat(tok, pieces.data() + i, pieces.data() + end);
        check_token_budget(out.ids.size(), t.size(), lim.max_tokens);
        out.ids.insert(out.ids.end(), t.begin(), t.end());
        i = end;
    }
    return out;
}

}  // namespace tona::server
