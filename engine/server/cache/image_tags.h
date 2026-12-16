// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Image identity of cached prompt states. The virtual row ids of an image are a 30-bit prefix of a SHA-256, so a client
// can grind an image whose ids equal another image's. Every cache that matches a prompt by token ids (the running
// slots, the RAM stash, the SSD checkpoints) therefore also compares the full digests kept in ImageTag.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/backend_types.h"
#include "media/image/image_tokens.h"

namespace tona::server {

using ImageTags = std::vector<backend::ImageTag>;

// Tags of a prompt's image spans, in prompt order
ImageTags image_tags_of(const std::vector<vision::ImageSpan>& spans);

// The tags of a state that holds the first `n_tokens` tokens: those whose rows start before that
ImageTags image_tags_upto(const ImageTags& tags, size_t n_tokens);

// True if a state holding `have` may serve the first `len` tokens of a prompt with images `want` (the token ids are
// already equal): every prompt image that starts inside the prefix must be in the state with the same digest
bool image_prefix_ok(const ImageTags& have, const ImageTags& want, size_t len);

// 64-bit digest of the tags for file names; 0 for no images
uint64_t image_tags_hash(const ImageTags& tags);

}  // namespace tona::server
