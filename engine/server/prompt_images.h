// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Prompt token ids of a request with images: scaffold and text as encode_chat, an image piece as optional start
// delimiter, its rows (virtual ids, vision/image_tokens.h), and optional end delimiter.
#pragma once

#include <string>
#include <vector>

#include "gguf/tokenizer.h"
#include "media/image/image_tokens.h"
#include "models/chat/chat.h"
#include "server/api.h"

namespace tona::server {

// What the server knows about the vision tower of the loaded model; nullptr tower dims: the model has none
struct VisionSetup {
    const vision::TowerDims* dims = nullptr;
    vision::Budget budget;       // default per image
    int hard_max_tokens = 4096;  // what a request's detail may raise it to; the server sets it to the default budget
    int32_t start_id = -1, end_id = -1;
};

struct PromptIds {
    std::vector<int32_t> ids;
    std::vector<vision::ImageSpan> spans;
};

// Hard cap on encoded prompt tokens per request (~16 MiB of int32_t ids) to prevent memory amplification before
// route-level max_ctx checks and on /v1/messages/count_tokens.
inline constexpr size_t kMaxPromptTokens = 4'194'304;

// Auto-discovers a companion mmproj*.gguf or *-mmproj.gguf in the same directory as model_path (empty if none).
std::string find_mmproj_path(const std::string& model_path);

// Resolves image start/end delimiter token ids for a projector kind. Throws std::runtime_error if required tokens are
// missing from the model tokenizer.
vision::Delimiters resolve_vision_delimiters(const Tokenizer& tok, vision::ProjectorKind kind);

// Throws std::invalid_argument when pieces name an image without a loaded tower, when image spans exceed
// min(q.images.size(), kMaxRequestImages), or when encoded tokens exceed max_tokens (HTTP 400).
PromptIds encode_prompt(const Tokenizer& tok, const std::vector<ChatPiece>& pieces, const Request& q,
                        const VisionSetup* vision, size_t max_tokens = kMaxPromptTokens);

}  // namespace tona::server
