// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/image/image_tokens.h"

#include <algorithm>

namespace tona::vision {

namespace {

constexpr uint32_t kVirtualMask = 0x3fffffffu;

Poly virtual_poly(const Digest& hash, const Plan& plan) {
    Sha256 s;
    s.update(hash.data(), hash.size());
    const int32_t dims[2] = {plan.px_w, plan.px_h};
    s.update(dims, sizeof dims);
    const Digest d = s.finish();
    auto word = [&](int at) {
        return uint32_t(d[at]) | uint32_t(d[at + 1]) << 8 | uint32_t(d[at + 2]) << 16 | uint32_t(d[at + 3]) << 24;
    };
    // An odd linear and an even quadratic coefficient make k -> a + b*k + c*k^2 a permutation mod 2^30, so rows of one
    // image never share an id, and every further row reveals more digest bits: three rows pin about 88 bits.
    return {word(0), word(4) | 1u, word(8) & ~1u};
}

}  // namespace

int32_t virtual_id(const Poly& p, int k) {
    const uint32_t u = static_cast<uint32_t>(k);
    return kVirtualBase | int32_t((p.a + p.b * u + p.c * u * u) & kVirtualMask);
}

int32_t virtual_id(const Digest& hash, const Plan& plan, int k) { return virtual_id(virtual_poly(hash, plan), k); }

void append_image(std::vector<int32_t>& ids, std::vector<ImageSpan>& spans, const ImageSpan& image,
                  const Delimiters& d) {
    ids.push_back(d.start);
    ImageSpan sp = image;  // image, plan and hash are given; begin and rows follow from the prompt
    sp.begin = ids.size(), sp.rows = image.plan.tokens();
    const Poly poly = virtual_poly(image.hash, image.plan);
    for (int k = 0; k < sp.rows; k++) ids.push_back(virtual_id(poly, k));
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
