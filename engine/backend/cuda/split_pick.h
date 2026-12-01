// The host-only part of the split calibration (attn_calib.h): which candidate wins, and the formula that stands in when
// nothing could be timed. No CUDA, so the host unit test covers it.
#pragma once
#include <algorithm>

namespace tona::cuda {

// The smallest score wins; the default keeps a tie within 1 % (a start must not flip the count for noise)
inline int pick_split(const int* counts, const double* scores, int n, int fallback) {
    int best = 0;
    for (int i = 1; i < n; ++i)
        if (scores[i] < scores[best]) best = i;
    for (int i = 0; i < n; ++i)
        if (counts[i] == fallback && scores[i] <= scores[best] * 1.01) return fallback;
    return counts[best];
}

// Without timing: 2 blocks per SM over the KV heads, a power of two from 32 to 128 (256 above 128 SMs)
inline int split_formula(int sm_count, int n_kv) {
    const int want = std::max(1, 2 * sm_count / std::max(1, n_kv));
    const int top = sm_count > 128 ? 256 : 128;
    int p = 32;
    while (p * 2 <= want && p < top) p *= 2;
    return p;
}

}  // namespace tona::cuda
