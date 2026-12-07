// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/image_rows.h"

#include <stdexcept>

namespace tona::server {

namespace {

std::string key_of(const vision::ImageSpan& sp) {
    return std::string(reinterpret_cast<const char*>(sp.hash.data()), sp.hash.size()) + std::to_string(sp.plan.px_w) +
           "x" + std::to_string(sp.plan.px_h);
}

}  // namespace

const backend::ImageRows* ImageRowCache::begin(const std::vector<vision::ImageSpan>& spans,
                                               const std::vector<ImagePart>& images, size_t n_tokens) {
    where_.clear();
    cur_.clear();
    for (size_t i = 0; i < spans.size(); i++) {
        cur_.push_back(rows_of(spans[i], images));  // all up front: the prefill reads the rows from several threads
        for (int k = 0; k < spans[i].rows; k++)
            where_[vision::virtual_id(spans[i].hash, spans[i].plan, k)] = {int(i), k};
    }
    rows_.width = width_;
    rows_.rope.clear();
    for (const vision::Pos3& p : vision::mrope_positions(n_tokens, spans)) rows_.rope.push_back({p.t, p.h, p.w});
    rows_.lookup = [this](int32_t id) { return lookup(id); };
    return &rows_;
}

ImageRowCache::Rows ImageRowCache::rows_of(const vision::ImageSpan& sp, const std::vector<ImagePart>& images) {
    const std::string key = key_of(sp);
    for (auto it = lru_.begin(); it != lru_.end(); ++it)
        if (it->first == key) {
            lru_.splice(lru_.begin(), lru_, it);
            return it->second;
        }
    const vision::Image& src = *images.at(size_t(sp.image)).img;
    const vision::Image small = vision::resize_bicubic(src, sp.plan.px_w, sp.plan.px_h);
    Rows r = std::make_shared<const std::vector<float>>(enc_->encode(small, sp.plan));
    if (r->size() != size_t(sp.rows) * size_t(width_)) throw std::runtime_error("encoder returned a wrong row count");
    encoded_++;
    lru_.emplace_front(key, r);
    if (lru_.size() > keep_) lru_.pop_back();
    return r;
}

const float* ImageRowCache::lookup(int32_t id) const {
    const auto it = where_.find(id);
    if (it == where_.end()) return nullptr;
    return cur_[size_t(it->second.first)]->data() + size_t(it->second.second) * size_t(width_);
}

}  // namespace tona::server
