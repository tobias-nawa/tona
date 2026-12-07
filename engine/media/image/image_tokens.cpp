// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/image/image_tokens.h"

#include <algorithm>

namespace tona::vision {

int32_t virtual_id(const Digest& hash, const Plan& plan, int k) {
    Sha256 s;
    s.update(hash.data(), hash.size());
    const int32_t v[3] = {plan.px_w, plan.px_h, k};
    s.update(v, sizeof v);
    const Digest d = s.finish();
    const uint32_t x = uint32_t(d[0]) | uint32_t(d[1]) << 8 | uint32_t(d[2]) << 16 | uint32_t(d[3]) << 24;
    return kVirtualBase | int32_t(x & 0x3fffffffu);
}

void append_image(std::vector<int32_t>& ids, std::vector<ImageSpan>& spans, const ImageSpan& image,
                  const Delimiters& d) {
    ids.push_back(d.start);
    ImageSpan sp = image;  // image, plan and hash are given; begin and rows follow from the prompt
    sp.begin = ids.size(), sp.rows = image.plan.tokens();
    for (int k = 0; k < sp.rows; k++) ids.push_back(virtual_id(image.hash, image.plan, k));
    ids.push_back(d.end);
    spans.push_back(sp);
}

std::vector<Pos3> mrope_positions(size_t n_tokens, const std::vector<ImageSpan>& spans) {
    std::vector<Pos3> out(n_tokens);
    int next = 0;
    size_t i = 0;
    for (const ImageSpan& sp : spans) {
        for (; i < std::min(sp.begin, n_tokens); i++, next++) out[i] = {next, next, next};
        const int mw = sp.plan.grid_w / 2, mh = sp.plan.grid_h / 2;
        for (int k = 0; k < sp.rows && i < n_tokens; k++, i++) out[i] = {next, next + k / mw, next + k % mw};
        next += std::max(mw, mh);
    }
    for (; i < n_tokens; i++, next++) out[i] = {next, next, next};
    return out;
}

}  // namespace tona::vision
