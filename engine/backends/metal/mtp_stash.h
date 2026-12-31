// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The MTP head's part of a stash (HostSnap::dring): its K and V rows, and the pool rows where it has an indexer, up to
// the save point; the entries it had computed there; and the target's hidden state it held. Without it a conversation
// switched back to computes about pos / 8 head passes again with an unknown hidden state and drafts worse for the rest
// of the conversation. The part is optional: an empty dring (an older file, a server that dropped it under a short
// budget) leaves the head to catch up as before.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "core/backend_types.h"
#include "core/spec/mtp_stash.h"

namespace tona::metal {

// One block of device bytes the head part carries (K rows, V rows, pool rows), read or written in place
struct MtpPlane {
    uint8_t* data;
    size_t bytes;
    size_t width;     // bytes of one row
    int64_t per = 1;  // positions per row (a pool row covers a block)
};

struct MtpMark {
    int64_t valid = 0;       // entries computed before this position
    int64_t hlast_pos = -1;  // position of the target's hidden state in `hlast` (-1: none)
    std::vector<float> hlast;
};

namespace mtp_stash_detail {
constexpr uint32_t kMagic = 0x5453504d;  // "MPST"
struct Head {
    uint32_t magic, floats;
    int64_t pos, valid, hlast_pos;
    uint64_t planes;
};
}  // namespace mtp_stash_detail

inline size_t mtp_stash_bytes(size_t hlast_floats, const std::vector<MtpPlane>& planes) {
    size_t b = sizeof(mtp_stash_detail::Head) + hlast_floats * sizeof(float);
    for (const MtpPlane& p : planes) b += p.bytes;
    return b;
}

// `m` as it was at the save point at `pos`; the planes hold the rows up to pos
inline void mtp_stash_write(backend::Bytes& out, int64_t pos, const MtpMark& m, size_t hlast_floats,
                            const std::vector<MtpPlane>& planes) {
    using mtp_stash_detail::Head;
    out.resize(mtp_stash_bytes(hlast_floats, planes));
    const bool h = m.hlast_pos >= 0 && m.hlast.size() == hlast_floats;
    const Head hd{mtp_stash_detail::kMagic, (uint32_t)hlast_floats, pos,
                  std::min(m.valid, pos),   h ? m.hlast_pos : -1,   planes.size()};
    uint8_t* p = out.data();
    std::memcpy(p, &hd, sizeof hd), p += sizeof hd;
    if (h)
        std::memcpy(p, m.hlast.data(), hlast_floats * sizeof(float));
    else
        std::memset(p, 0, hlast_floats * sizeof(float));
    p += hlast_floats * sizeof(float);
    // Rows the head has not computed hold what a rewound pass left: zero, so equal histories give equal bytes
    for (const MtpPlane& pl : planes) {
        std::memcpy(p, pl.data, pl.bytes);
        backend::zero_unwritten_rows(p, 0, pl.bytes / pl.width, pl.width, hd.valid / pl.per);
        p += pl.bytes;
    }
}

// The head part back into the planes; false (nothing written) when `in` is empty or of another layout
inline bool mtp_stash_read(const backend::Bytes& in, int64_t pos, size_t hlast_floats,
                           const std::vector<MtpPlane>& planes, MtpMark& m) {
    using mtp_stash_detail::Head;
    if (in.size() != mtp_stash_bytes(hlast_floats, planes)) return false;
    Head hd;
    std::memcpy(&hd, in.data(), sizeof hd);
    if (hd.magic != mtp_stash_detail::kMagic || hd.floats != hlast_floats || hd.pos != pos ||
        hd.planes != planes.size() || hd.valid < 0 || hd.valid > pos || hd.hlast_pos >= pos)
        return false;
    const uint8_t* p = in.data() + sizeof hd;
    m.valid = hd.valid, m.hlast_pos = hd.hlast_pos < 0 ? -1 : hd.hlast_pos;
    m.hlast.clear();
    if (m.hlast_pos >= 0) m.hlast.assign((const float*)p, (const float*)p + hlast_floats);
    p += hlast_floats * sizeof(float);
    for (const MtpPlane& pl : planes) std::memcpy(pl.data, p, pl.bytes), p += pl.bytes;
    return true;
}

}  // namespace tona::metal
