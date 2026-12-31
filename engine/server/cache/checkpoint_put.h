// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The bytes of a checkpoint file written from a KV that is read in pieces (issue #1644): the two ends around the KV
// rows, and the whole of it for one call. A job over several calls (cache/pieces_job.h) is the same with the planes in
// steps.
#pragma once

#include <functional>
#include <string>
#include <vector>

#include "server/cache/checkpoint_tags.h"
#include "server/cache/kv_pieces.h"
#include "server/checkpoint_file.h"

namespace tona::server {

// Header, tokens, logits and state; then (after the KV rows) pool, drafter ring and image tags. `n_kv` is the sum of
// the plane bytes.
inline void put_checkpoint_head(NewFile& out, uint64_t fingerprint, const std::vector<float>& logits,
                                const backend::HostSnap& h, size_t n_kv) {
    const DiskHead hd{DISK_MAGIC, DISK_VERSION,  fingerprint,    h.tokens.size(),    h.pos,
                      h.commit,   h.parity,      h.rope_delta,   logits.size(),      h.state.size(),
                      n_kv,       h.pool.size(), h.dring.size(), h.image_tags.size()};
    out.put(&hd, sizeof hd);
    out.put(h.tokens.data(), h.tokens.size() * sizeof(int32_t));
    out.put(logits.data(), logits.size() * sizeof(float));
    out.put(h.state.data(), h.state.size());
}

inline bool put_checkpoint_tail(NewFile& out, const backend::HostSnap& h) {
    out.put(h.pool.data(), h.pool.size());
    out.put(h.dring.data(), h.dring.size());
    put_image_tags(out, h.image_tags);
    return out.ok();
}

// The checkpoint of `head` (everything but head.kv) with its KV read in pieces: the bytes of write_checkpoint, in the
// same order. false if the write or a read failed or `cancel` returned true between two pieces; the caller removes the
// file then.
inline bool write_checkpoint_pieces(const std::string& path, uint64_t fingerprint, const std::vector<float>& logits,
                                    const backend::HostSnap& h, const KvPieces& kv,
                                    const std::function<bool()>& cancel = {}) {
    size_t n_kv = 0;
    for (const KvPlane& p : kv.planes) n_kv += p.row_bytes * p.rows;
    NewFile out(path);  // 0600: the content is a function of the prompt text
    put_checkpoint_head(out, fingerprint, logits, h, n_kv);
    try {
        if (!put_planes(out, kv, cancel)) return false;
    } catch (const std::exception&) {
        return false;  // a failed read: the caller removes the half file
    }
    return put_checkpoint_tail(out, h);
}

}  // namespace tona::server
