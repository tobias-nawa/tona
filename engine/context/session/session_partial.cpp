// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Finished chunks of a section summary that the idle job has not completed yet.
#include "context/session/session.h"

namespace tona::context {

std::vector<std::string> SessionStore::partial_chunks(uint64_t id, uint64_t key, size_t n_chunks) const {
    std::lock_guard lk(mu_);
    const auto sit = by_id_.find(id);
    if (sit == by_id_.end()) return {};
    const auto it = sit->second->partial.find(key);
    if (it == sit->second->partial.end() || it->second.n_chunks != n_chunks) return {};
    return it->second.raws;
}

void SessionStore::add_partial_chunk(uint64_t id, uint64_t key, size_t n_chunks, std::string raw) {
    std::lock_guard lk(mu_);
    const auto sit = by_id_.find(id);
    if (sit == by_id_.end()) return;
    PartialChunks& p = sit->second->partial[key];
    if (p.n_chunks != n_chunks) p = PartialChunks{n_chunks, {}};
    if (p.raws.size() < n_chunks) p.raws.push_back(std::move(raw));
}

}  // namespace tona::context
