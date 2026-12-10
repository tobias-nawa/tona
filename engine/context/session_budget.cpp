// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>

#include "base/host_mem.h"
#include "context/session.h"

namespace tona::context {

namespace {

// SplitMix64 finalizer (Steele et al., OOPSLA 2014) for full 64-bit avalanche on session fingerprints.
uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

uint64_t hash_u64(uint64_t val, uint64_t seed) {
    return hash64(std::string_view(reinterpret_cast<const char*>(&val), sizeof(val)), seed);
}

}  // namespace

size_t archive_cap_for_ram(uint64_t host_ram_bytes) {
    constexpr size_t kMinCap = size_t{4} << 20;   // 4 MiB floor for small 8 GB laptops
    constexpr size_t kMaxCap = size_t{32} << 20;  // 32 MiB ceiling for 64 GB+ workstations
    if (host_ram_bytes == 0) return size_t{8} << 20;
    const uint64_t scaled = host_ram_bytes / 1024ULL;
    const size_t clamped = static_cast<size_t>(std::min<uint64_t>(scaled, kMaxCap));
    return std::clamp(clamped, kMinCap, kMaxCap);
}

size_t default_archive_cap() { return archive_cap_for_ram(tona::base::total_ram_bytes()); }

size_t total_archive_cap_for_ram(uint64_t host_ram_bytes) {
    // 4x per-session budget bounds aggregate archive RAM across all 16-32 live sessions (32 MiB on 8 GB, 128 MiB max).
    constexpr size_t kSessionsFactor = 4;
    return archive_cap_for_ram(host_ram_bytes) * kSessionsFactor;
}

size_t default_total_archive_cap() { return total_archive_cap_for_ram(tona::base::total_ram_bytes()); }

size_t max_sessions_for_ram(uint64_t host_ram_bytes) {
    constexpr size_t kMinSessions = 16;  // 16 live sessions on 8-32 GB machines
    constexpr size_t kMaxSessions = 32;  // 32 live sessions on 64+ GB workstations
    if (host_ram_bytes == 0) return kMinSessions;
    const uint64_t ram_gb = host_ram_bytes / (1ULL << 30);
    const size_t scaled = static_cast<size_t>(std::min<uint64_t>(ram_gb / 2ULL, kMaxSessions));
    return std::clamp(scaled, kMinSessions, kMaxSessions);
}

size_t default_max_sessions() { return max_sessions_for_ram(tona::base::total_ram_bytes()); }

uint64_t keyed_session_fingerprint(uint64_t tenant_hash, std::string_view session_key) {
    if (session_key.empty()) return 0;
    uint64_t h = hash64("tona-keyed-session-v1");
    h = hash_u64(tenant_hash, h);
    h = hash64("\x1f", h);
    h = hash64(session_key, h);
    const uint64_t fp = mix64(h);
    return fp != 0 ? fp : 1;
}

uint64_t unscoped_session_fingerprint(uint64_t tenant_hash, const std::vector<Message>& msgs,
                                      const std::vector<uint64_t>& hashes) {
    if (hashes.empty()) return 0;
    const size_t body = body_start(msgs);
    // Require >= 3 body messages (e.g., user1 + assistant1 + user2/tool1) before assigning a disk fingerprint so a
    // 1-message starter prompt ("Hi") never resurrects another session's persisted ledger (#767).
    if (hashes.size() < body + 3) return 0;

    uint64_t h = hash64("tona-unscoped-session-v1");
    h = hash_u64(tenant_hash, h);
    const uint64_t ph = prefix_hash(hashes, body + 3);
    h = hash_u64(ph, h);
    const uint64_t fp = mix64(h);
    return fp != 0 ? fp : 1;
}

}  // namespace tona::context
