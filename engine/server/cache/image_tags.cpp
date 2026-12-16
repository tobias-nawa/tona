// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/cache/image_tags.h"

#include <algorithm>

#include "gguf/hasher.h"

namespace tona::server {

ImageTags image_tags_of(const std::vector<vision::ImageSpan>& spans) {
    ImageTags out;
    out.reserve(spans.size());
    for (const vision::ImageSpan& sp : spans)
        out.push_back({sp.begin, static_cast<uint32_t>(sp.rows), sp.plan.px_w, sp.plan.px_h, sp.hash});
    return out;
}

ImageTags image_tags_upto(const ImageTags& tags, size_t n_tokens) {
    ImageTags out;
    for (const backend::ImageTag& t : tags)
        if (t.begin < n_tokens) out.push_back(t);
    return out;
}

bool image_prefix_ok(const ImageTags& have, const ImageTags& want, size_t len) {
    for (const backend::ImageTag& w : want) {
        if (w.begin >= len) break;  // spans are in prompt order
        if (std::find(have.begin(), have.end(), w) == have.end()) return false;
    }
    return true;
}

uint64_t image_tags_hash(const ImageTags& tags) {
    if (tags.empty()) return 0;
    Hasher h;
    for (const backend::ImageTag& t : tags) {
        h.value(t.begin), h.value(t.rows), h.value(t.px_w), h.value(t.px_h);
        h.bytes(t.hash.data(), t.hash.size());
    }
    return h.digest();
}

}  // namespace tona::server
