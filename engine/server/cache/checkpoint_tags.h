// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The image records at the end of a checkpoint file: disk form of backend::ImageTag, read and write
#pragma once

#include <algorithm>
#include <istream>
#include <iterator>
#include <vector>

#include "server/cache/new_file.h"
#include "server/checkpoint_file.h"

namespace tona::server {

inline DiskImageTag to_disk(const backend::ImageTag& t) {
    DiskImageTag d{t.begin, t.rows, t.px_w, t.px_h, 0, {}};
    std::copy(t.hash.begin(), t.hash.end(), d.hash);
    return d;
}

inline backend::ImageTag from_disk(const DiskImageTag& d) {
    backend::ImageTag t{d.begin, d.rows, d.px_w, d.px_h, {}};
    std::copy(std::begin(d.hash), std::end(d.hash), t.hash.begin());
    return t;
}

inline bool read_image_tags(std::istream& in, uint64_t n, std::vector<backend::ImageTag>& out) {
    std::vector<DiskImageTag> recs(static_cast<size_t>(n));
    if (!in.read(reinterpret_cast<char*>(recs.data()),
                 static_cast<std::streamsize>(recs.size() * sizeof(DiskImageTag))))
        return false;
    out.clear();
    for (const DiskImageTag& d : recs) out.push_back(from_disk(d));
    return true;
}

inline void put_image_tags(NewFile& out, const std::vector<backend::ImageTag>& tags) {
    for (const backend::ImageTag& t : tags) {
        const DiskImageTag d = to_disk(t);
        out.put(&d, sizeof d);
    }
}

}  // namespace tona::server
