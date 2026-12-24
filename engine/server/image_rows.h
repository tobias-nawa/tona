// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Rows of the images of one request for the prefill: finds the image behind a virtual id and encodes it on first use
// (an image whose rows lie in a cached prefix is never encoded). The last few images stay encoded between requests,
// so a conversation that keeps a screenshot in its history pays for it once.
#pragma once

#include <functional>
#include <list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/image_rows.h"
#include "media/image/image_encoder.h"
#include "media/image/image_tokens.h"
#include "server/api.h"

namespace tona::server {

class ImageRowCache {
public:
    explicit ImageRowCache(std::shared_ptr<vision::ImageEncoder> enc, int width, size_t keep = 8)
        : enc_(std::move(enc)), width_(width), keep_(keep) {}

    // The rows of the job's images as a backend lookup, with the M-RoPE positions of its n_tokens prompt tokens; valid
    // until the next begin()
    const backend::ImageRows* begin(const std::vector<vision::ImageSpan>& spans, const std::vector<ImagePart>& images,
                                    size_t n_tokens);
    void end() { rows_.lookup = nullptr; }
    // Where the encoder gets device memory for one encode: `lend(bytes)` returns it (null: none) and `give_back()` ends
    // the loan. Called on the engine thread between passes only (Backend::lend_scratch).
    void set_lender(size_t bytes, std::function<void*(size_t)> lend, std::function<void()> give_back) {
        lend_bytes_ = bytes;
        lend_ = std::move(lend);
        give_back_ = std::move(give_back);
    }
    int encoded() const { return encoded_; }  // images encoded since start

private:
    using Rows = std::shared_ptr<const std::vector<float>>;
    Rows rows_of(const vision::ImageSpan& sp, const std::vector<ImagePart>& images);
    const float* lookup(int32_t id) const;

    std::shared_ptr<vision::ImageEncoder> enc_;
    int width_;
    size_t keep_;
    int encoded_ = 0;
    size_t lend_bytes_ = 0;
    std::function<void*(size_t)> lend_;
    std::function<void()> give_back_;
    backend::ImageRows rows_;
    std::vector<Rows> cur_;                                   // rows of the spans of the running job
    std::unordered_map<int32_t, std::pair<int, int>> where_;  // virtual id -> (span, row)
    std::list<std::pair<std::string, Rows>> lru_;
};

}  // namespace tona::server
