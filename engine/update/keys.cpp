#include "update/keys.h"

namespace tona::update {

std::vector<TrustedKey> release_keys() {
    std::vector<TrustedKey> keys;
    for (const std::string_view line : {kMainPublicKey, kSparePublicKey}) {
        if (line.empty()) continue;
        // Skipping is safe (fewer keys trust less); test_update_minisig fails in CI if a non-empty constant does not
        // parse
        if (auto key = parse_public_key(line)) keys.push_back(*key);
    }
#ifdef TONA_E2E_PUBLIC_KEY
    // Only a build made for the end-to-end test (tools/e2e_cpu.py) trusts its throw-away key; CMake refuses this
    // option together with TONA_RELEASE, and test_update_keys fails if an ordinary build trusts it
    if (auto key = parse_public_key(TONA_E2E_PUBLIC_KEY)) keys.push_back(*key);
#endif
    return keys;
}

}  // namespace tona::update
