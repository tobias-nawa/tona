// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Image blocks of both APIs -> decoded images of the request (vision/image_decode.h). Base64 data URIs only: the server
// never opens a connection or a file because of a request.
#include <stdexcept>

#include "server/api.h"
#include "server/api_internal.h"

namespace tona::server {

namespace {

// OpenAI detail: low = a small budget, high = the largest the server allows, auto = the server default
int detail_budget(const std::string& d) {
    if (d == "low") return 256;
    if (d == "high") return 2048;
    return 0;
}

std::vector<uint8_t> bytes_of(const json& b, int& budget) {
    static constexpr size_t kMaxImageBytes = size_t(20) << 20;
    const std::string type = b.value("type", "");
    if (type == "image_url") {
        const json& u = b.at("image_url");
        if (u.is_string()) return vision::data_uri_bytes(u.get<std::string>(), kMaxImageBytes);
        budget = detail_budget(u.value("detail", "auto"));
        return vision::data_uri_bytes(u.at("url").get<std::string>(), kMaxImageBytes);
    }
    const json& src = b.at("source");
    const std::string st = src.value("type", "");
    if (st == "base64") {
        const std::string data = src.at("data").get<std::string>();
        if (data.size() / 4 * 3 > kMaxImageBytes + 3)
            throw std::invalid_argument("image is larger than the 20 MB limit");
        auto raw = vision::base64_decode(data);
        if (raw.size() > kMaxImageBytes) throw std::invalid_argument("image is larger than the 20 MB limit");
        return raw;
    }
    if (st == "url")
        throw std::invalid_argument(
            "image URLs are not fetched by this server; send the image as a base64 source "
            "({\"type\": \"base64\", \"media_type\": \"image/png\", \"data\": ...})");
    throw std::invalid_argument("unsupported image source type '" + st + "'; send base64");
}

}  // namespace

std::string image_mark(size_t i) { return "\x1f" + std::to_string(i) + "\x1f"; }

std::string add_image(ImageSink& sink, const json& block) {
    if (sink.out->size() >= sink.max_images)
        throw std::invalid_argument("too many images in one request (limit " + std::to_string(sink.max_images) + ")");
    int budget = 0;
    const auto bytes = bytes_of(block, budget);
    auto img = std::make_shared<const vision::Image>(vision::decode_image(bytes.data(), bytes.size(), sink.limits));
    int64_t pixels = int64_t(img->w) * img->h;
    for (const ImagePart& p : *sink.out) pixels += int64_t(p.img->w) * p.img->h;
    if (pixels > sink.max_total_pixels) throw std::invalid_argument("the images of this request have too many pixels");
    sink.out->push_back({std::move(img), budget});
    return image_mark(sink.out->size() - 1);
}

}  // namespace tona::server
